"""Offline Hugging Face example using random weights, synthetic tokens and a CPU."""
from tempfile import TemporaryDirectory

import torch
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments
from rmetric import ReliabilityCallback


def main():
    torch.manual_seed(42)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_positions=16, n_embd=16,
                                     n_layer=1, n_head=2, bos_token_id=1, eos_token_id=2))
    tokens = torch.randint(3, 32, (12, 16))
    data = [{"input_ids": row, "labels": row.clone()} for row in tokens]
    with TemporaryDirectory() as output:
        args = TrainingArguments(
            output_dir=output, use_cpu=True, max_steps=8, per_device_train_batch_size=2,
            eval_strategy="steps", eval_steps=2, logging_steps=2, save_strategy="no",
            report_to=[], disable_tqdm=True,
        )
        trainer = Trainer(model=model, args=args, train_dataset=data[:8], eval_dataset=data[8:])
        # Low threshold and no warmup only to exercise notifications in eight steps.
        monitor = ReliabilityCallback(threshold=0.1, warmup=0,
                                      on_alert=lambda row: print("Alert at step", row["step"]))
        trainer.add_callback(monitor)
        trainer.train()
        print("Last evaluation", monitor.last_sample)


if __name__ == "__main__":
    main()
