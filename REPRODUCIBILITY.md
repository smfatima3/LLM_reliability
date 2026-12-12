# What can be reproduced?

The [paper](https://aclanthology.org/2025.emnlp-industry.193.pdf) describes a training monitor and several studies. The repository contains a reference implementation, selected historical examples and a newly generated software benchmark. They answer different questions.

| Question | Available evidence | Limit |
| --- | --- | --- |
| Does the implementation follow the published score? | [Monitor](main_scripts/metric.py), [tests](tests/test_reliability.py) and 32,053 synthetic evaluations with worker norms and event flags | Initialization and time units require explicit conventions. |
| Can earlier examples be replayed? | [Eight simulations](data/archive/outcomes.csv) have terminal events. | They use different weights and scenarios. Pooling them would not estimate study accuracy. |
| Can the earlier ablation code run again? | [720 CPU runs](data/cpu-rerun) from commit `233ba7f` match across two executions with seed 193. | The study design and scoring code differ from Section 4.1 and Section 3 of the paper. |
| Can recorded telemetry be checked? | [42 traces](data/archive/runs.csv) have finite components and R values that match their saved weights. | No verified crash time, complete worker gradients or independent hardware provenance. |
| Can the published simulation F1 or GPU lead times be independently recovered? | The published tables are available in the paper. | The full corresponding raw runs, seeds and original split are unavailable here. |

## Source review

The original [GitHub commit](https://github.com/smfatima3/LLM_reliability/tree/5ad5a14329d7ff8f01437dc78be18ec609fad7c4) exposed three demonstration logs. Both logged failures occurred on the injection step, leaving no observable warning interval for those faults. In the successful router example the score first crossed the threshold at step 300, well before the injection at step 2,500.

Five additional historical simulations are available. The GPT-2 learning-rate spike is particularly useful for testing timing. Its first crossing at step 300 precedes the intervention. A new crossing at 2,500 precedes the recorded failure at 2,526 by 26 steps. Taking the last metrics row as the crash or taking the first alert regardless of onset gives a different and misleading answer.

Of 42 telemetry series with no confirmed crash, 36 record an initial alert. Every one of those initial alerts precedes the scheduled injection. We retain their measured scores and do not carry over the old lead-time labels. A separate CPU log shows that the requested model failed to load and the experiment used GPT-2. The old CPU figures and earlier instructions remain available in the linked base commit.

## CPU ablation rerun

The [July 2025 runner](https://github.com/smfatima3/LLM_reliability/blob/233ba7f22867b178d9387166693487a6ea9d4dd8/run_ablation_studies.py) assigns 180 runs to each of four metric modes. Every mode records 108 completions and 72 simulated failures. The [manifest](data/cpu-rerun/manifest.csv) lists the 720 individual outcomes. Only the gradient explosion and learning-rate spike scenarios activate instability. The two MoE scenarios have no effect and the hardware-only score stays zero.

The paper describes 40 repetitions per model and fault. This runner uses 12 per model, scenario and mode. Only 180 of the 720 logs use `FULL_METRIC`, which combines two min–max normalized signals. The original random state is unknown. A new batch seed makes these runs repeatable. See the [CPU data card](data/cpu-rerun) for the exact scripts, verification commands and event format.

## Earlier exports

The [earlier threshold sweep](data/archive/diagnostics/threshold_sweep.csv) comes from a previous supplement. It contains seven threshold/F1 pairs. Six pairs agree exactly with [Appendix A.3, Table 6](https://aclanthology.org/2025.emnlp-industry.193.pdf#page=11). The earlier file lists 0.55 with F1 of 0.986, where the published table lists 0.57 with the same F1. The earlier summary also reports 72 failures across two fault types, precision 0.973, recall 1.000 and F1 0.986. Its 0.50 sweep row separately reports F1 0.973. The experiment versions cannot be equated without the source runs. The export preserves the earlier values and the reference implementation follows the published 0.57 default.

The [comparison records](data/archive/diagnostics/method_alerts.csv) cover 160 scenario settings evaluated by four methods. All 160 first R-Metric alerts preceded the scheduled injection. The file has no terminal steps and cannot tell us whether a later alert preceded a failure. We omitted the old success, lead-time and F1 labels. These records support auditing the timing only.

Two additional Qwen traces have 39 observations each. The Qwen2 trace has zero gradient norms throughout. The other trace used the same numeric series for training and validation loss. We include these separately so they cannot silently enter the benchmark.

## Reference implementation choices

- **Signals.** Sections 3.2–3.3 and Algorithm 1 define the weights, the absolute validation drift, the percentile, exponential smoothing and sigmoid. We use population variance, a one-hour inclusive event window and the last 100 evaluations before the current sample. The first percentile is zero. Initial smoothing state is zero. The loss window grows to ten observations. The score is left unscaled.
- **Ties.** The paper uses ≤ for ranking. If the hardware signal stays at zero, its percentile becomes one once history exists. The same applies to any other constant signal. The tests capture this behavior. It is one reason to check false alarms on healthy controls. A different tie convention would be a new variant.
- **Timing.** Algorithm 2 requires a strict threshold crossing after step 30. The synthetic study uses Table 9’s 5,000-step simulation and 100-step evaluation cadence. Appendix F describes a different 1,000-step schedule. The synthetic generator uses its own aligned schedule and the appendix’s 0.7 injection probability. Trigger step and severity are independent of score. No hidden labels enter the monitor.
- **Attribution.** Replay uses a new upward crossing during the interval from recorded fault onset to just before failure. A sustained earlier alarm cannot become a new prediction simply because the fault has started. A successful intervention is not inferred from a crossing. We count one outcome per run, record pre-fault alerts separately and leave undefined means or rates empty.
- **Cases.** Section 6 and Appendix G differ on devices, models, duration and thresholds. The optional single-device example is a separate implementation. No multi-GPU reproduction or hardware-overhead measurement is claimed.
- **Units.** Section 5.1 reports 380 simulation steps while Section 5.2 and Table 1 describe 340. Table 2’s 260 steps in 13 minutes implies 3 seconds per step, whereas Section 6.1 mentions 12. We present step counts and avoid extrapolating times or costs.

## What changed from the public snapshot?

| Problem in the earlier code | Current behavior |
| --- | --- |
| Missing simulator and case-study imports, indentation failure in plotting, sets and paths in JSON | Shared modules, strict serializable logs, offline integration tests and a plot generated from observed steps |
| Runner, simulator and tables used different models, directories and weights | One configuration for the new experiment and explicit paths for replay |
| Signed loss difference, min–max scaling and wall-clock event rates | Published absolute drift and rank/EMA/sigmoid pipeline with supplied event times |
| Fault time was sometimes used as failure time | Explicit failure event, alert episodes, separate pre-fault count and no inferred lead |
| Gradient accumulation and learning-rate injection could be ineffective | Accumulated backward passes, held-out evaluation and per-step rate scheduling |
| Baselines could train on an observation being evaluated | Separate fit and evaluation runs for optional learned baselines |
| Old figures and printed tables implied verification | Recomputed outcomes, source labels, data downloads and a trace explorer |

The six main scenarios use explicit, simplified response curves. They are illustrative. They do not implement all hardware and distributed faults described in Appendix F. The [results JSON](data/synthetic/report.json) includes cases where simple baselines outperform the default R-Metric. The holdout comparison is an exploratory calibration exercise. Any decision to use it for live alerts would need testing on independent operational traces.

## Synthetic benchmark

The reference simulator generates 3 model labels × 6 scenarios × 40 repetitions. These are synthetic response curves for testing the implementation. The following scores describe this generator alone.

| Synthetic test split only | Warned / failures | False alarms / completed | F1 |
| --- | ---: | ---: | ---: |
| Default threshold 0.57 | 97 / 131 | 229 / 229 | 0.425 |
| Exploratory threshold ≈ 0.911 | 131 / 131 | 48 / 229 | 0.845 |

The experimental threshold is the 95th percentile of peak scores on 116 separate no-injection controls. Both rows use the same 360 held-out runs. The other half was used for development. This comparison is specific to the generator. The [full report](data/synthetic/report.json) includes simple baselines and single-signal results. The [per-run CSV](data/synthetic/runs.csv) includes the split, seed index, failure label and alert timing.

## Evidence required for a full replication

A complete study archive would need per-run IDs, configuration and seeds, raw time series, evidence of actual injection, independent fault or terminal labels, controls and the validation/test assignment. For the hardware results, device configuration, measured step durations and paired timing runs would also be needed. Keep these separate from the synthetic files. Preserve existing raw scores when comparing a later implementation.
