# R-Metric · Early warnings for LLM training

**R-Metric can warn you before a training run fails.** It monitors hardware errors, differences in gradient norms across workers and shifts in validation loss. An early alert gives you time to check a worker’s logs, inspect recent updates or save a checkpoint while training is still running.

**Maryam Fatima · EMNLP 2025 Industry Track**

[Paper (PDF)](https://aclanthology.org/2025.emnlp-industry.193.pdf) · [Project page](https://smfatima3.github.io/LLM_reliability/) · [Library guide](LIBRARY.md) · [Interactive demo](https://smfatima3.github.io/LLM_reliability/#replay) · [Download data](#download-data) · [BibTeX](docs/citation.bib)

## Test the package on math training

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/smfatima3/LLM_reliability/blob/main/notebooks/rmetric_math.ipynb) · [Notebook with outputs](notebooks/rmetric_math.ipynb) · [CPU traces and results](data/math-cpu)

Run the notebook on CPU to compare matched training runs with and without a learning rate increase. It measures warning time against a separate training loss guard and counts false alarms on healthy runs. An optional CUDA section uses a math instructor model to generate checked examples for Qwen2.5-3B adapter training. Both model downloads are off by default.

## Monitor your own run

Install [R-Metric 0.1.0](https://github.com/smfatima3/LLM_reliability/releases/tag/v0.1.0) from GitHub with Python 3.10 or newer.

```sh
python -m pip install "rmetric-llm[trainer] @ https://github.com/smfatima3/LLM_reliability/releases/download/v0.1.0/rmetric_llm-0.1.0-py3-none-any.whl"
```

### Hugging Face Trainer

Use an existing `Trainer` with a labeled `eval_dataset` and scheduled evaluations, for example `eval_strategy="steps", eval_steps=50`. The callback reads `eval_loss` and logs a warning when an alert starts. You retain control of training.

```python
from rmetric import ReliabilityCallback

trainer.add_callback(ReliabilityCallback(threshold=0.57))
trainer.train()
```

### PyTorch or a custom loop

If you already have PyTorch, install just the [core wheel](https://github.com/smfatima3/LLM_reliability/releases/download/v0.1.0/rmetric_llm-0.1.0-py3-none-any.whl). It has no third-party dependencies.

```sh
python -m pip install https://github.com/smfatima3/LLM_reliability/releases/download/v0.1.0/rmetric_llm-0.1.0-py3-none-any.whl
```

```python
from rmetric import TrainingMonitor

monitor = TrainingMonitor(log_path="runs/job-01/rmetric.jsonl")
# At each validation step in your training loop
sample = monitor.observe(step, validation_loss)
if sample["new_alert"]:
    print("Inspect training at step", step, sample["reason"])
```

Both integrations start with validation loss drift. Supply per-worker gradient norms collected before synchronization and report hardware events to use all three signals. Missing or zero-valued signals contribute zero in live monitoring. Check false alarms on healthy runs before choosing a threshold for your setup.

See the [library guide](LIBRARY.md) for the full API, optional signals and notification hooks. Try the offline [Trainer](examples/trainer_cpu.py) and [two-worker PyTorch](examples/pytorch_cpu.py) examples with synthetic data.

## How early was the warning?

In the paper’s controlled experiments on NVIDIA T4 and L4 GPUs, R-Metric raised an alert **250–260 training steps before failure**. That interval between the alert and the failure is the *lead time*.

| Experiment | Results reported in the paper |
| --- | --- |
| [720 simulated runs](https://aclanthology.org/2025.emnlp-industry.193.pdf#page=5) | F1 score of **0.973** |
| [Four-model GPU case study](https://aclanthology.org/2025.emnlp-industry.193.pdf#page=7) | **260 steps** of warning for Llama 3.2-1B, GPT-2 Large and Qwen3-0.6B, **250 steps** for LFM2-700M |
| [Fault injection on GPUs](https://aclanthology.org/2025.emnlp-industry.193.pdf#page=7) | **100%** of injected faults detected in the study, with **1.8%** additional training time |

[Try the interactive demo](https://smfatima3.github.io/LLM_reliability/#replay). In the simulated learning rate spike, the score crosses the threshold when the fault begins at step 2,500. Training stops at step 3,000. Raise the threshold to see how the warning changes, then switch to the healthy control to explore false alarms.

## Reproduce the reference score

The reference API preserves the paper’s inclusive percentile ranking, including ties at zero. Supply complete observations and timestamps. This example shows a worker’s gradient norm rising sharply as validation loss increases.

```python
from rmetric import ReliabilityMonitor

monitor = ReliabilityMonitor()
samples = [
    # Step, elapsed seconds, gradient norms from three workers, validation loss
    (10, 10.0, [3.0, 3.2, 3.1], 2.50),
    (20, 20.0, [2.9, 3.1, 3.0], 2.48),
    (30, 30.0, [2.8, 2.9, 2.9], 2.47),
    (40, 40.0, [2.8, 2.9, 5.4], 2.81),
]

for step, seconds, norms, loss in samples:
    sample = monitor.update(step, seconds, norms, loss)
    if sample["alert"]:
        print(f"Warning at step {step}, R = {sample['r_metric']:.3f}")
```

This example prints `Warning at step 40, R = 0.723`.

For a live run, create one monitor per training job. At each evaluation, pass one gradient norm per worker from the same training step and the current validation loss. Record hardware errors with `monitor.log_hardware_event(seconds=...)` as they happen. Use the same increasing clock for all timestamps.

By default, `alert` is true when `step > 30` and `R > 0.57`. Check the underlying measurements when it fires. Measure false alarms on healthy runs before automating an intervention.

## How the score works

| Signal | Raw definition | Weight |
| --- | --- | ---: |
| λ | Events per hour within the previous hour, including both boundaries | 0.10 |
| σ² | Population variance of the worker gradient norms | 0.45 |
| ΔL | Absolute deviation from the previous ten validation losses’ mean | 0.70 |

Following [Sections 3.2–3.3 of the paper](https://aclanthology.org/2025.emnlp-industry.193.pdf#page=4), each signal is ranked against up to 100 previous observations using ≤, exponentially smoothed with α = 0.3, then transformed by `sigmoid(4 × (s − 0.5))`. R is the sum of the three weighted normalized signals. **R may exceed 1.** Treat it as a score, never a calibrated probability.

See [hyperparameters.json](rmetric/hyperparameters.json) for the defaults and [the method notes](REPRODUCIBILITY.md#reference-implementation-choices) for how the monitor handles startup and ties.

## Download data

The repository provides historical examples and new simulations for exploring how the monitor behaves. The [reproducibility notes](REPRODUCIBILITY.md) document the source and scope of each dataset.

| Download | Contents | Appropriate use |
| --- | --- | --- |
| [Historical archive](https://smfatima3.github.io/LLM_reliability/archive.zip) | 8 simulation logs, 1,221 measurements across 42 case-study and scaling traces, plus a separate CPU example | Inspect earlier experiments, validate recorded scores and replay labeled examples |
| CPU ablation rerun · [JSONL](https://smfatima3.github.io/LLM_reliability/cpu-rerun.jsonl) · [ZIP](https://smfatima3.github.io/LLM_reliability/cpu-rerun.zip) | 720 runs in one file or 720 individual logs with the pinned scripts and manifest | Inspect four scoring modes in the July 2025 simulator |
| [Synthetic benchmark v1](https://smfatima3.github.io/LLM_reliability/synthetic-v1.zip) | 720 newly generated event logs, per-run CSV and evaluation JSON | Test scoring, alert timing, baseline comparisons and calibration locally |

Read the [archive and benchmark guide](data/README.md) or the [CPU rerun guide](data/cpu-rerun) for file formats and reproduction commands. The [checksum list](data/SHA256SUMS) covers the packaged data.

## Run the demo and tests

From the repository root, generate 18 synthetic runs and inspect their warnings. Use a new output folder each time.

```sh
python run_experiments.py --output runs/demo
python -m main_scripts.evaluation runs/demo --csv runs/demo.csv
```

In `runs/demo.csv`, look for `Llama-3-8B_LR_SPIKE_000`. The `warning_step`, `failure_step` and `lead_steps` columns show 2,500, 3,000 and 500. The evaluator counts the first upward crossing at or after fault onset and strictly before failure. It reports earlier alerts separately in `pre_fault_alerts`.

```sh
python -m unittest discover -v
python -m main_scripts.release
```

The tests skip the optional tiny-model check when its dependencies are absent. The release verifier checks file hashes and validates the archive, CPU rerun and synthetic benchmark. To explore the page offline, open [docs/index.html](docs/index.html) or serve it with `python -m http.server 8000 --bind 127.0.0.1 --directory docs`.

<details>
<summary>Evaluate other traces and run the full synthetic benchmark</summary>

```sh
python -m main_scripts.evaluation JSONL
python -m main_scripts.evaluation data/archive/simulations
python -m main_scripts.evaluation runs/demo --threshold 0.80
python -m main_scripts.benchmark runs/full
```

See [historical outcomes](data/archive/outcomes.csv), [synthetic benchmark results](REPRODUCIBILITY.md#synthetic-benchmark) and the [per-run CSV](data/synthetic/runs.csv).

</details>

## Optional training and learned baselines

Install these packages in a separate environment only for the optional examples.

```sh
python -m pip install -r main_scripts/requirements.txt
python -m unittest -v main_scripts.test_case_study
python run_experiments.py --probability 0 --seed 4 --repetitions 2 --output runs/controls
python -m main_scripts.baseline_comparison runs/demo --train-controls runs/controls
```

The offline test initializes a tiny Qwen3 architecture with random weights on CPU and synthetic tokens. The comparison fits Isolation Forest, an LSTM and VAR(3) on separate controls. It also reports deterministic baselines. Run the 18-run demo first. Details and optional pretrained training commands are in [main_scripts](main_scripts/README.md).

## Citation and licenses

Maryam Fatima. 2025. [A Proactive Reliability Metric for Detecting Failures in Language Model Training](https://aclanthology.org/2025.emnlp-industry.193/). Proceedings of EMNLP 2025, Industry Track, pages 2897–2913.

The project code is licensed under [Apache 2.0](LICENSE). The project’s released data in `JSONL/`, `results/`, `data/` and the data downloads and trace values in `docs/` are licensed under [CC BY 4.0](LICENSE-DATA.txt). Please credit Maryam Fatima, identify the data version, link to the license and describe modifications. The paper and external models and corpora retain their own terms.
