# R-Metric · Early warnings for LLM training

**Maryam Fatima · EMNLP 2025 Industry Track**

[Paper (PDF)](https://aclanthology.org/2025.emnlp-industry.193.pdf) · [ACL Anthology](https://aclanthology.org/2025.emnlp-industry.193/) · [Interactive project page](https://smfatima3.github.io/LLM_reliability/) · [Data card](data/README.md) · [BibTeX](docs/citation.bib)

R-Metric combines hardware events, gradient variance across workers and validation loss drift into a training-time score. This repository lets you monitor a stream of measurements, replay saved alerts and test how the alert threshold changes the number of missed failures and false alarms.

**Release scope.** This repository includes a reference implementation, selected historical records, a [720-run CPU rerun](data/cpu-rerun) of an earlier ablation experiment and a separate synthetic benchmark. The paper’s original simulation logs and complete GPU study remain unavailable. Neither new dataset establishes the paper’s reported accuracy.

## Try it in two minutes

From the repository root, run these commands with Python 3.10 or newer. The simulator, log replay and archive verifier use only the standard library.

```sh
python -m unittest discover -v
python -m main_scripts.release
python run_experiments.py --output runs/demo
python -m main_scripts.evaluation runs/demo --csv runs/demo.csv
```

The first command runs the tests and skips the tiny-model check if optional packages are absent. The verifier checks file hashes, replays eight historical simulations, validates all 720 CPU ablation logs and recomputes scores and results for the separate 720-run synthetic benchmark. The demo creates 18 new JSONL files. Use a fresh output folder for each run to keep experiments separate.

**Explore the interactive page.** Open [docs/index.html](docs/index.html) locally or serve it with `python -m http.server 8000 --bind 127.0.0.1 --directory docs`, then visit [localhost:8000](http://127.0.0.1:8000/). Select a trace, move the threshold or use the arrow keys on the chart. On the default synthetic trace a warning at step 2,500 precedes failure at step 3,000. An earlier alert is shown separately. Try the healthy control or the archived router fault to see a false alarm or a same-step failure.

## Choose the right data

| Download | Contents | Appropriate use |
| --- | --- | --- |
| [Historical archive](https://smfatima3.github.io/LLM_reliability/archive.zip) | 8 simulation logs, 1,221 measurements across 42 case-study and scaling traces, plus a separate CPU example | Inspect earlier experiments, validate recorded scores and replay labeled examples |
| CPU ablation rerun · [JSONL](https://smfatima3.github.io/LLM_reliability/cpu-rerun.jsonl) · [ZIP](https://smfatima3.github.io/LLM_reliability/cpu-rerun.zip) | 720 runs in one file or 720 individual logs with the pinned scripts and manifest | Inspect four scoring modes in the July 2025 simulator |
| [Synthetic benchmark v1](https://smfatima3.github.io/LLM_reliability/synthetic-v1.zip) | 720 newly generated event logs, per-run CSV and evaluation JSON | Test scoring, alert timing, baseline comparisons and calibration locally |

**CPU rerun.** With a new batch seed of 193, the recovered runner produced 432 simulated completions and 288 simulated failures across 28,800 measurements. Its 720 runs cover 4 modes × 3 model labels × 5 scenarios × 12 repetitions. [Section 4.1](https://aclanthology.org/2025.emnlp-industry.193.pdf#page=4) describes 3 models × 6 faults × 40 repetitions. Use `python -m main_scripts.cpu_rerun` to check the files. See the [CPU data card](data/cpu-rerun) for the JSONL schema, rerun command and simulator limitations.

The archive also includes [two earlier Qwen traces, 640 method records and a threshold sweep](data/archive/diagnostics). These diagnostics have no independent terminal failure labels. Six rows of the historical sweep match Table 6 in the paper. The 0.986 row at threshold 0.55 in the earlier export appears at 0.57 in the publication. See the [comparison notes](REPRODUCIBILITY.md#earlier-exports).

Each ZIP includes a data card and CC BY 4.0 terms. The [source manifest](data/archive/sources.csv) records the original file hashes for the newly curated archive. The [checksum list](data/SHA256SUMS) covers packaged data. The 42 telemetry traces lack a documented terminal failure. They carry **no inferred lead times**. See the [archive and benchmark data card](data/README.md) for signal definitions, selection criteria and known limitations.

## Monitor your own run

```python
from main_scripts.metric import ReliabilityMonitor

monitor = ReliabilityMonitor()
monitor.log_hardware_event(seconds=12.0)
sample = monitor.update(
    step=100, seconds=30.0,
    worker_norms=[2.7, 2.9, 3.0, 3.1],
    validation_loss=2.46,
)
print(sample["r_metric"], sample["alert"])
```

Use one monitor per run. Supply timestamps on a single increasing clock, one gradient norm per worker at the same step, and held-out loss. Call `update` after each evaluation. The returned `alert` is the current threshold state. The offline evaluator counts transitions into that state.

| Signal | Raw definition | Weight |
| --- | --- | ---: |
| λ | Events per hour within the previous hour, including both boundaries | 0.10 |
| σ² | Population variance of the worker gradient norms | 0.45 |
| ΔL | Absolute deviation from the previous ten validation losses’ mean | 0.70 |

Following [Sections 3.2–3.3 of the paper](https://aclanthology.org/2025.emnlp-industry.193.pdf#page=4), each signal is ranked against up to 100 previous observations using ≤, exponentially smoothed with α = 0.3, then transformed by `sigmoid(4 × (s − 0.5))`. R is the sum of the three weighted normalized signals. **R may exceed 1.** Treat it as a score, never a calibrated probability.

Implementation choices are explicit in [hyperparameters.json](main_scripts/hyperparameters.json) and [the method notes](REPRODUCIBILITY.md). Empty histories use rank and drift zero. The EMA starts at zero. Default alerts require `step > 30` and `R > 0.57`. Tied values, including an unchanging zero signal, can rank high. Measure false alarms on representative controls before using the score to trigger any action.

## Evaluate alerts

```sh
python -m main_scripts.evaluation JSONL
python -m main_scripts.evaluation data/archive/simulations
python -m main_scripts.evaluation runs/demo --threshold 0.80
python -m main_scripts.benchmark runs/full
```

The evaluator uses each log’s own threshold unless overridden. It separates pre-injection crossings, requires a new crossing at or after fault onset and before failure, and measures lead in optimizer steps from the terminal event. Success with any alert counts as a false positive. A failed run with only pre-fault or same-step alerts is a miss. Missing denominators and lead times are null. [Historical outcomes](data/archive/outcomes.csv) show every decision.

The full benchmark regenerates 3 model labels × 6 fault scenarios × 40 repetitions. These are stylized curves with random controls, not model training. The paper reports simulation F1 of 0.973 in [Section 5.1](https://aclanthology.org/2025.emnlp-industry.193.pdf#page=5). In this new synthetic test the default score frequently raises an alarm before any fault.

| Synthetic test split only | Warned / failures | False alarms / completed | F1 |
| --- | ---: | ---: | ---: |
| Default threshold 0.57 | 97 / 131 | 229 / 229 | 0.425 |
| Exploratory threshold ≈ 0.911 | 131 / 131 | 48 / 229 | 0.845 |

The experimental threshold is the 95th percentile of peak scores on 116 separate no-injection controls. Both rows use the same 360 held-out runs. The other half was used for development. This comparison is specific to the generator. The [full report](data/synthetic/report.json) includes simple baselines and single-signal results. The [per-run CSV](data/synthetic/runs.csv) includes the split, seed index, failure label and alert timing.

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

Maryam Fatima. 2025. [A Proactive Reliability Metric for Detecting Failures in Language Model Training](https://aclanthology.org/2025.emnlp-industry.193/). Proceedings of EMNLP 2025, Industry Track, pages 2897–2913. The PDF title includes “Large” before “Language Model”. This citation follows the ACL Anthology record.

The project code is licensed under [Apache 2.0](LICENSE). The project’s released data in `JSONL/`, `results/`, `data/` and the data downloads and trace values in `docs/` are licensed under [CC BY 4.0](LICENSE-DATA.txt). Please credit Maryam Fatima, identify the data version, link to the license and describe modifications. The paper and external models and corpora retain their own terms.
