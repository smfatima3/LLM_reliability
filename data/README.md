# R-Metric data card

Maryam Fatima · EMNLP 2025 Industry Track · [Paper](https://aclanthology.org/2025.emnlp-industry.193.pdf) · [Code](https://github.com/smfatima3/LLM_reliability)

The two downloads have different origins. Keep them separate in analyses. Neither contains the original 720-run study or a complete set of the four-model GPU experiments. The archive contains numeric measurements, configuration metadata and simulated event logs. It distributes no prompts, token sequences, training corpora, checkpoints or model weights.

## Historical archive

| Path in archive.zip | Records | Interpretation |
| --- | ---: | --- |
| `JSONL/` | 3 logs | Public simulation examples from commit `5ad5a14`. Two failures occur on the injection step. |
| `data/archive/simulations/` | 5 logs | Earlier GPT-2 and BERT simulations. The filename distinguishes runs with reused experiment IDs. |
| `data/archive/outcomes.csv` | 8 rows | New replay of both sets with their own recorded thresholds. |
| `data/archive/runs.csv` | 42 series | 9 case-study and 33 scaling traces. Metadata describes the configuration as saved. |
| `data/archive/measurements.csv` | 1,221 rows | One observation per `(run_id, step)`, exported without rounding the saved scores. |
| `data/archive/sources.csv` | 47 rows | Source filenames, original SHA-256, optional zero-based array index and sample counts for the five added logs and 42 traces. |
| `results/` | 9 measurements and an experiment log | Earlier CPU demonstration. The log records a GPT-2 fallback after a Qwen load error. Do not label it a Qwen run or use its printed lead time. |

The source archive combined multiple revisions. `case-` and `scale-` IDs use a source hash prefix and an array index. Join by ID, never by position. GPU labels and model names reflect the saved metadata only. Blank cells mean unavailable or inapplicable. `scheduled_step` is the planned injection. `reported_first_alert` is the source's first alert, which may precede injection. The 42 traces have no documented terminal failure. An absent crash label cannot establish success. These traces are excluded from precision, recall, F1 and lead-time results.

`loss` copies `train_loss` for case studies or `loss` for scaling. `lambda`, `sigma_sq` and `delta_l` are recorded signals. Their `_norm` columns are the original normalized values. `r_metric` is the weighted sum using the three `weight_*` columns in `runs.csv`. Some older code used proxy hardware values or parameter-level gradients. Do not infer cross-worker variance, hardware measurements or Algorithm 1 compliance from field names. The validation checks finiteness, order, uniqueness and weighted sums. A passing check cannot verify experimental provenance.

Only allowlisted numeric signals and selected run metadata are exported from the JSON results. The five simulation logs retain original fields with line endings standardized. We omitted redundant CSVs, broken JSON, runs with missing or non-finite measurements, setup errors, config-only summaries and aggregates with no recoverable trace. The source hash is computed before conversion. The repository's `data/SHA256SUMS` covers packaged files.

## Earlier diagnostics in the historical download

The following records in `data/archive/diagnostics/` are separate from the 42-series export. They have no independent terminal labels and are excluded from all benchmark calculations.

| File | Contents and limits |
| --- | --- |
| `qwen2_telemetry.csv` | 39 observations for a Qwen2-1.5B-Instruct configuration. The run log records completion, a first alert at 60, a scheduled learning-rate spike at 400 and a threshold of 0.60. Gradient norm and variance stay at zero. The weights are 0, 0.52 and 0.78. We used the intact CSV and log because the companion JSON is truncated. |
| `qwen_early_scores.csv` | 39 observations from an earlier Qwen CSV. The source repeats training loss as validation loss. We kept only step, training loss and R. No verified model identifier or independent validation measurement is available in this file. |
| `method_alerts.csv` | 640 rows from four methods × four simulated GPU counts × four fault types × ten repetitions. Each row retains the schedule, first alert if any, total alerts and timing relative to the scheduled step. No failure step was recorded. Source success labels and inferred lead times are excluded. |
| `threshold_sweep.csv` | Seven reported aggregate pairs from an earlier supplement. At F1 0.986 the lower threshold is 0.55 in this file and 0.57 in the published Table 6. No missing row has been interpolated. |
| `sources.csv` | Original filenames and SHA-256 values for these exports. |

## Synthetic benchmark v1

`synthetic-v1.zip` contains `logs/`, `runs.csv`, `report.json`, this card and the data license. Run `python -m main_scripts.benchmark runs/full` in a fresh location to rebuild the 720 examples. Seed 193, 3 model labels × 6 scheduled scenarios × 40 repetitions. No LLM or GPU is being simulated at the level of weights or computation. A model label changes a loss scale. Scenarios change a loss curve, worker dispersion or hardware-event frequency. These assumptions are visible in `main_scripts/real_simulator.py`.

Each run has up to 5,000 steps, eight worker norms every 100 steps and one synthetic second per step. The schedule samples an aligned injection from steps 1,600 through 3,300 with probability 0.7. Otherwise the run is a control. `scenario` is the planned type, `fault` is the actual type or `NONE`. A high training loss (>100) terminates a run. Injected runs can complete. Both the simulated signals and the terminal label depend on the same generator, so this is a software test, unsuitable for estimating production performance.

`EXPERIMENT_START` contains the run configuration. `FAULT_INJECTED` marks onset when present. `METRICS` stores raw values, normalized values, R, worker norms, event indicator, loss and `alert` (currently over threshold after warm-up). The last record is `EXPERIMENT_SUCCESS` or `EXPERIMENT_FAILURE`. Historical JSONL fields vary. Replay uses recorded scores and terminal events, never a sticky `alerts` dictionary.

## Evaluation

An alert is an upward crossing (`R > threshold` after a previous inactive sample). Consecutive high observations are one episode. A warning requires `injection_step <= warning_step < failure_step`. `lead_steps` equals failure minus warning. The first measurement can start an episode. A pre-injection episode must end and a new one begin to qualify. `first_alert` and `pre_fault_alerts` expose early noise. An alert at failure has zero predictive lead and cannot qualify.

Each failed run contributes one TP if warned or one FN otherwise. A completed run contributes one FP if it ever alerted or one TN otherwise. FPR is FP / (FP + TN). Pre-fault alerts on failed runs are reported separately, so run-level precision does not count every nuisance alert. Undefined rates and missing leads are null or empty. There is no conversion to minutes or money.

Repetitions 0–19 form the development half. The optional threshold takes the nearest-rank 95th percentile of the maximum score in each of its 116 no-injection controls. Repetitions 20–39 are a fixed test split. The reported comparison is exploratory and specific to this synthetic generator. It does not replace the 0.57 default. This split shares all model and scenario families across both halves.

## Credit and license

Project data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See `LICENSE-DATA.txt` in each download. Suggested attribution is “Maryam Fatima, R-Metric historical archive / synthetic benchmark v1, https://github.com/smfatima3/LLM_reliability, CC BY 4.0.” Identify which set you used and describe changes. Third-party models and datasets mentioned in metadata are outside this license.
