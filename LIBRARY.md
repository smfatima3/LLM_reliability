# R-Metric for Python

R-Metric warns about instability during language model training. It can run inside a Hugging Face Trainer or a custom training loop. The monitor observes measurements and emits warnings. It never pauses training, adjusts the optimizer, writes a checkpoint or sends data to a service.

[Paper](https://aclanthology.org/2025.emnlp-industry.193/) · [Demo](https://smfatima3.github.io/LLM_reliability/#replay) · [Source and tests](https://github.com/smfatima3/LLM_reliability) · [Release](https://github.com/smfatima3/LLM_reliability/releases/tag/v0.1.0)

## Install

Use Python 3.10 or newer. Choose the command for your environment. The wheel is hosted on GitHub Releases.

```sh
# Hugging Face Trainer with PyTorch
python -m pip install "rmetric-llm[trainer] @ https://github.com/smfatima3/LLM_reliability/releases/download/v0.1.0/rmetric_llm-0.1.0-py3-none-any.whl"

# Core monitor only, including for an existing PyTorch installation
python -m pip install https://github.com/smfatima3/LLM_reliability/releases/download/v0.1.0/rmetric_llm-0.1.0-py3-none-any.whl
```

From a checkout, use `python -m pip install -e ".[trainer]"`, `python -m pip install -e ".[torch]"` or `python -m pip install -e .`. The core has no third-party dependencies. The Trainer extra targets Transformers 4.51 through 4.x with Accelerate and PyTorch. The import name is `rmetric`.

## Hugging Face Trainer

Start with a configured `Trainer`. Supply an `eval_dataset` with labels and enable evaluation in `TrainingArguments`, for example with `eval_strategy="steps", eval_steps=50`. Each evaluation is an opportunity to warn. Choose the interval with the time you need to respond in mind.

```python
from rmetric import ReliabilityCallback

monitor = ReliabilityCallback(threshold=0.57)
trainer.add_callback(monitor)
trainer.train()
print(monitor.last_sample)
```

The callback reads `eval_loss` once per optimizer step on the global main process. For multiple validation sets, set `loss_key="eval_dev_loss"` to select the matching metric. Evaluations without that key are skipped with a warning. Training loss never substitutes for validation loss. With no evaluation there is no score.

By default, the callback scores validation loss drift. A matching logged `grad_norm` can appear in the output as a diagnostic. One norm cannot measure the spread across workers. Hardware errors and worker measurements require an external source.

### Add worker measurements and alerts

If you already collect local gradient norms, keep them indexed by optimizer step. Pass a function that returns the measurements for that step or `None` when unavailable. It runs on rank zero only. Do not call distributed collectives there.

```python
from rmetric import ReliabilityCallback

norms_by_step = {}  # Populate from your telemetry collector before evaluation.
monitor = ReliabilityCallback(
    worker_norms_fn=norms_by_step.get,
    log_path="runs/job-01/rmetric.jsonl",
    on_alert=lambda row: print("Check training at step", row["step"], row["reason"]),
)
trainer.add_callback(monitor)
```

Call `monitor.log_hardware_event()` once when your telemetry reports a device error or timeout during training. Record events on the reporting process. Each event contributes to the last hour’s rate. The library uses a monotonic clock. It does not poll your devices.

## PyTorch and other training loops

Create one `TrainingMonitor` per run. At each validation point pass the optimizer step and a scalar held-out loss. This works with ordinary Python numbers and needs no framework imports.

```python
from rmetric import TrainingMonitor

monitor = TrainingMonitor()
# Inside your loop, after each validation
sample = monitor.observe(step, validation_loss, worker_norms=norms)
if sample["new_alert"]:
    print("Check the run at step", sample["step"])
```

Omit `worker_norms` when only validation loss is available. To measure the L2 norm in a PyTorch loop, call `from rmetric.pytorch import gradient_norm` and then `gradient_norm(model)` after backward and AMP unscaling, before clipping or clearing gradients. The helper reads gradients on a single device without modifying them.

For worker variance, pass at least two independent norms from the same optimizer step **before** gradient synchronization. Standard DDP can already have synchronized gradients by the time backward returns. Use existing local telemetry or instrumentation before reduction. See the [PyTorch DDP reference](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) and [Trainer callback events](https://huggingface.co/docs/transformers/main_classes/callback).

## Interpret the output

`observe` returns a dictionary. Both integrations also expose `last_sample` and accept `threshold`, `warmup`, `on_alert` and `log_path`. Defaults are 0.57 and 30 optimizer steps. No file is written unless you choose a path.

| Field | Meaning |
| --- | --- |
| `step`, `seconds` | Optimizer step and seconds since the monitor started |
| `validation_loss`, `grad_norm`, `norm_count` | Held-out loss, largest supplied norm and number of norm values |
| `lambda`, `sigma_sq`, `delta_l` | Hardware event rate, worker variance and absolute validation loss drift |
| `lambda_norm`, `sigma_sq_norm`, `delta_l_norm` | The three normalized contributions before weighting |
| `r_metric`, `threshold` | Score and configured threshold |
| `alert`, `new_alert`, `reason` | Active warning, start of a warning episode, and its cause |

The score uses the paper’s weights 0.10, 0.45 and 0.70. Live monitoring gives missing or zero-valued signals zero contribution and keeps the remaining weights unchanged. With fewer than two worker norms, `sigma_sq` is null. Without hardware events or worker variance, only validation drift contributes, so the score is bounded by 0.70. Calibrate against healthy and faulty runs with the same available signals. The paper’s measurements describe its full evaluation setup.

A threshold warning requires `step > warmup` and `r_metric > threshold`. A nonfinite loss or norm triggers a separate immediate warning with a null score, even during warmup. The monitor excludes invalid measurements from future history. A warning is logged and `on_alert` receives a snapshot when a warning starts or its cause changes. No repeat notification is sent until it clears or changes. Keep handlers fast. The optional JSONL file appends one scalar record per observation. Use a distinct path per run. A new Trainer run or resume starts fresh monitoring history.

For direct reproduction of the repository’s method, `ReliabilityMonitor.update(step, seconds, worker_norms, validation_loss)` keeps the original inclusive percentile ranking even for zero ties. Use `ReliabilityMonitor.log_hardware_event(seconds)` for timestamped inputs. This API accepts complete observations on the caller’s clock.

## Offline examples and tests

From the checkout with the relevant extra installed, run the following commands. The examples use CPU tensors and synthetic data. They do not download datasets or model weights.

```sh
python -m examples.pytorch_cpu
python -m examples.trainer_cpu
python -m unittest discover -v
```

The [PyTorch example](https://github.com/smfatima3/LLM_reliability/blob/v0.1.0/examples/pytorch_cpu.py) measures two worker replicas before averaging their gradients. The [Trainer example](https://github.com/smfatima3/LLM_reliability/blob/v0.1.0/examples/trainer_cpu.py) initializes a tiny random GPT-2 and deliberately lowers the alert threshold to demonstrate notifications in eight steps.

Maryam Fatima · EMNLP 2025 Industry Track · Code licensed under [Apache 2.0](https://github.com/smfatima3/LLM_reliability/blob/main/LICENSE).
