# R-Metric CPU ablation rerun

Maryam Fatima · 12 December 2026 · [Merged JSONL](https://smfatima3.github.io/LLM_reliability/cpu-rerun.jsonl) · [Individual logs and source](https://smfatima3.github.io/LLM_reliability/cpu-rerun.zip) · [Manifest](https://github.com/smfatima3/LLM_reliability/blob/main/data/cpu-rerun/manifest.csv)

These are **new simulations** from the [July 2025 runner](https://github.com/smfatima3/LLM_reliability/blob/233ba7f22867b178d9387166693487a6ea9d4dd8/run_ablation_studies.py) and its [matching simulator](https://github.com/smfatima3/LLM_reliability/blob/233ba7f22867b178d9387166693487a6ea9d4dd8/simulator.py). The CPU simulated training dynamics. The model names are configuration labels. No model weights, tokens or GPU measurements were used.

## What the 720 runs cover

The runner loops over four modes, three model labels (Llama-3-8B, Mistral-7B and GPT-4-MoE), five scenarios and twelve repetitions. There are 180 runs per mode. [Section 4.1 of the paper](https://aclanthology.org/2025.emnlp-industry.193.pdf#page=4) describes three models, six faults and forty repetitions. The original raw study logs and seeds remain unavailable. This rerun cannot establish the paper’s F1 or GPU warning times.

| Scenario | Completed | Simulated failures | Simulator behavior |
| --- | ---: | ---: | --- |
| `EXPERT_FAILURE` | 144 | 0 | Configuration only |
| `ROUTER_IMBALANCE` | 144 | 0 | Configuration only |
| `GRADIENT_EXPLOSION` | 0 | 144 | Instability starts at step 2,500 |
| `LR_SPIKE` | 0 | 144 | Same instability mechanism |
| `NONE` | 144 | 0 | Control |
| **Total** | **432** | **288** | **28,800 metric samples** |

All 720 simulator calls finished. The failure events describe simulated crashes at steps 2,500–2,514. Successful runs end at 5,000. The simulator samples every 100 steps, including a sample at 2,500 for every run.

`FULL_METRIC` uses 0.50 times min–max normalized gradient variance plus 0.78 times min–max normalized loss change. The historical code keeps the first validation loss as its reference. `SIGMA_ONLY` and `DELTA_L_ONLY` isolate the corresponding signals. `LAMBDA_ONLY` is a placeholder that always emits zero. The simulator has no hardware signal, and the two MoE scenarios do not change its state. Avoid using them to measure fault detection.

## Reading the files

`cpu-rerun.jsonl` has **one object per run**, ordered by run number. Each object includes `run_id`, `source_file`, `source_commit`, `batch_seed` and an ordered `events` array. The ZIP contains the same events as one event per line under `logs_<MODE>/`. The per-run files preserve the Windows line endings emitted by the simulator. `manifest.csv` gives each file’s SHA-256, configuration, sample count, outcome and terminal step.

```python
import json
from collections import Counter
from pathlib import Path

with Path("cpu-rerun.jsonl").open(encoding="utf8") as stream:
    runs = [json.loads(line) for line in stream]
print(Counter(run["events"][-1]["event"] for run in runs))
print(runs[0]["events"][0]["config"])
```

A run contains one `EXPERIMENT_START` with configuration, `METRICS` events with `step` and `r_metric`, then one terminal event. There are no raw component series or explicit `FAULT_INJECTED` records. Even controls carry the configured trigger step. Use the reader above or the dedicated verifier below. The reference evaluator expects a different event schema.

## Reproduce on CPU

The two files under `source/` are unmodified Git blobs from `233ba7f22867b178d9387166693487a6ea9d4dd8`. We selected **193** as a new Python random seed, set once before calling `main()`. The runs share one pseudorandom sequence. Replaying a single configuration in isolation with seed 193 will generally give different values.

From the [repository](https://github.com/smfatima3/LLM_reliability) root, verify the release with the Python standard library. To repeat the simulation, use a new directory and install NumPy in an isolated environment. The release used CPython 3.13.3 and NumPy 2.3.0 on Windows.

```sh
python -m main_scripts.cpu_rerun
python -m pip install numpy==2.3.0
python -m main_scripts.cpu_rerun --rerun runs/cpu-193
```

The verifier checks the pinned scripts, configuration grid, event order, measurement cadence, score bounds, outcomes and agreement between the logs, manifest and merged file. The rerun command also compares every regenerated event with this release. Two independent executions on the release machine produced byte-identical logs. Other platforms can differ in floating-point results or line endings.

Credit Maryam Fatima and identify this CPU rerun when reusing the data. The logs and manifest use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The code uses [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Both licenses are included in the ZIP.
