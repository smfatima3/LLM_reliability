"""Single-device causal language model experiment. No remote code or fallback model."""
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

if __package__:
    from .metric import ReliabilityMonitor
else:
    from metric import ReliabilityMonitor


@dataclass
class ExperimentConfig:
    model_name: str = "Qwen/Qwen3-0.6B"
    dataset_name: str = "imdb"
    dataset_config: str | None = None
    max_steps: int = 600
    eval_every_n_steps: int = 20
    batch_size: int = 1
    learning_rate: float = 5e-5
    warmup_steps: int = 30
    max_seq_length: int = 128
    gradient_accumulation_steps: int = 1
    fault_injection_step: int | None = 300
    lr_spike_factor: float = 15.
    lr_spike_duration: int = 20
    device: str = "auto"
    output_dir: str = "case_study_results"
    seed: int = 193

    def __post_init__(self):
        dims = (self.batch_size, self.max_steps, self.eval_every_n_steps,
                self.gradient_accumulation_steps, self.lr_spike_duration)
        if min(dims) <= 0 or self.max_seq_length < 2 or self.warmup_steps < 0:
            raise ValueError("invalid training dimensions")
        if not all(math.isfinite(x) and x > 0 for x in (self.learning_rate, self.lr_spike_factor)):
            raise ValueError("learning rate and multiplier must be finite and positive")
        if self.fault_injection_step is not None and not 1 <= self.fault_injection_step <= self.max_steps:
            raise ValueError("fault must fall within training, or be disabled")

    @property
    def output_path(self):
        return Path(self.output_dir)

    def lr_at(self, step):
        lr = self.learning_rate * min(1., step / max(1, self.warmup_steps))
        start = self.fault_injection_step
        if start is not None and start <= step < start + self.lr_spike_duration:
            lr *= self.lr_spike_factor
        return lr


def text_of(example):
    if "text" in example:
        return example["text"]
    if "instruction" in example and "output" in example:
        return example["instruction"] + "\n" + example["output"]
    raise ValueError("expected text or instruction/output columns")


def load_inputs(cfg):
    """Stream a bounded subset, reserving a fixed validation batch before training."""
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("tokenizer needs a padding or EOS token")
    dataset = load_dataset(cfg.dataset_name, cfg.dataset_config, split="train", streaming=True)
    n = cfg.batch_size
    limit = min(4000, n * (1 + cfg.max_steps * cfg.gradient_accumulation_steps))
    texts = [text_of(x) for x in dataset.shuffle(seed=cfg.seed, buffer_size=500).take(limit)]
    if len(texts) < 2 * n:
        raise ValueError("need at least two batches for held-out evaluation")
    batches = []
    for i in range(0, len(texts) - n + 1, n):
        batch = tokenizer(texts[i:i+n], padding=True, truncation=True,
                          max_length=cfg.max_seq_length, return_tensors="pt")
        batches.append({k: batch[k] for k in ("input_ids", "attention_mask")})
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, trust_remote_code=False,
                                                use_safetensors=True, use_cache=False)
    return model, batches[1:], batches[0]


class CaseStudyTrainer:
    def __init__(self, config, inputs=None):
        import torch

        self.config = config
        if config.output_path.exists() and any(config.output_path.iterdir()):
            raise ValueError("choose an empty output directory")
        torch.manual_seed(config.seed)
        self.device = config.device
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.batches, self.validation = inputs or load_inputs(config)
        if not self.batches:
            raise ValueError("empty training data")
        self.model.to(self.device)
        self.monitor = ReliabilityMonitor()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.learning_rate)
        self.results = dict(config={**asdict(config), "output_dir": str(config.output_dir)},
                            device=self.device, model_class=type(self.model).__name__,
                            metrics=[], injection_step=None, failure_step=None,
                            completed_steps=0, failure_reason=None)

    def _loss(self, batch):
        inputs = {k: v.to(self.device) for k, v in batch.items()}
        labels = inputs["input_ids"].masked_fill(inputs["attention_mask"] == 0, -100)
        return self.model(**inputs, labels=labels).loss

    def train(self):
        import torch

        cfg, result = self.config, self.results
        if result["completed_steps"] or result["failure_step"] is not None:
            raise RuntimeError("use a fresh trainer for each run")
        self.model.train()
        accum = cfg.gradient_accumulation_steps
        for step in range(1, cfg.max_steps + 1):
            lr = cfg.lr_at(step)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.optimizer.zero_grad(set_to_none=True)
            train_loss = 0.
            for i in range(accum):
                batch = self.batches[((step - 1) * accum + i) % len(self.batches)]
                loss = self._loss(batch) / accum
                train_loss += loss.item()
                if not math.isfinite(train_loss):
                    break
                loss.backward()
            if not math.isfinite(train_loss) or train_loss > 100:
                result.update(failure_step=step, failure_reason="non-finite or excessive training loss")
                break
            norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.))
            if not math.isfinite(norm):
                result.update(failure_step=step, failure_reason="non-finite gradient")
                break
            if step == cfg.fault_injection_step:
                result["injection_step"] = step
            self.optimizer.step()
            result["completed_steps"] = step
            if step % cfg.eval_every_n_steps == 0 or step == cfg.max_steps:
                self.model.eval()
                with torch.no_grad():
                    val = self._loss(self.validation).item()
                self.model.train()
                if not math.isfinite(val):
                    result.update(failure_step=step, failure_reason="non-finite validation loss")
                    break
                # One worker and no external hardware feed. No invented worker variance.
                metrics = self.monitor.update(step, step, [norm], val)
                result["metrics"].append(dict(**metrics, train_loss=train_loss, learning_rate=lr))
        return result

    def save_results(self):
        out, result = self.config.output_path, self.results
        out.mkdir(parents=True, exist_ok=True)
        samples = result["metrics"]
        flags = [r["step"] for i, r in enumerate(samples)
                 if r["alert"] and (i == 0 or not samples[i-1]["alert"])]
        fault, failure = result["injection_step"], result["failure_step"]
        warning = next((t for t in flags if failure is not None and t < failure and
                        (fault is None or t >= fault)), None)
        summary = {k: v for k, v in result.items() if k not in ("metrics", "config")}
        summary.update(first_alert=flags[0] if flags else None, warning_step=warning,
                       pre_fault_alerts=sum(t < fault for t in flags) if fault is not None else 0,
                       lead_steps=failure - warning if warning is not None else None)
        for name, data in (("results", result), ("summary", summary)):
            with (out / f"{name}.json").open("x", encoding="utf8") as f:
                json.dump(data, f, indent=2, allow_nan=False)
        if samples:
            with (out / "metrics.csv").open("x", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(samples[0]))
                writer.writeheader()
                writer.writerows(samples)
        return summary


if __name__ == "__main__":
    if __package__:
        from .run_qwen_case_study import main
    else:
        from run_qwen_case_study import main
    main()
