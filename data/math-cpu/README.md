# R-Metric 0.1.0 · CPU arithmetic stress test

[Open the notebook](../../notebooks/rmetric_math.ipynb) · [Download the CPU results](https://raw.githubusercontent.com/smfatima3/LLM_reliability/main/data/math-cpu/results-v0.1.0.zip)

A 9,580-parameter causal Transformer learned to predict answer digits on 3,967 addition problems. A fixed set of 128 different problems supplied validation loss. Each of five seeds used a clean control and two learning-rate ramps. Starting weights and minibatches matched within each group. The runs used two local microbatches on a single CPU to measure gradient norms before averaging. No hardware errors were injected.

The notebook reads the released `rmetric-llm` 0.1.0 package, using a threshold of 0.57 and a 30-step warmup. It compares the live monitor with and without local gradient norms. In each arm an independent guard stops training after three consecutive training losses above twice the median from steps 61–80, or on nonfinite values. The ramps begin at step 81 and cap at 100 or 1,000 times the base learning rate. Interruption means the guard fired. This is a separate package test with no original paper measurements.

## Results

| Inputs | Warned before severe stop | Median lead among warned | Clean runs with alerts | Completed 100× ramps with alerts |
| --- | ---: | ---: | ---: | ---: |
| Worker norms and validation loss | 5 / 5 | 19 steps | 5 / 5 | 5 / 5 |
| Validation loss alone | 5 / 5 | 9 steps | 0 / 5 | 5 / 5 |

The five seeds are matched across arms. Alerts before the ramp do not count as advance warnings for an injected disturbance. The two ramps initially use the same learning rates, so an early alert on both can indicate instability without distinguishing which run will eventually stop. Evaluate both lead and false alarms on separate workloads before applying a threshold.

## Files in the ZIP

- `settings.json` records the seeds, optimizer schedule, stopping policy and software versions.
- `<seed>_<arm>.jsonl` contains one record per optimizer step, 1,727 across the 15 runs. `worker_norms` holds local L2 norms. `new_alert` and `loss_only_alert` mark new warning episodes. `stop_reason` is null until the guard intervenes. Elapsed wall time can vary across replays.
- `summary.csv` and `loss_only.csv` report one row per run. `early` counts warnings before step 81. `after` counts warnings from step 81 onward. Blank warning or lead fields mean no qualifying warning.
- `ramp1000_101.png` plots the first seed alongside its control.

The CPU traces and summaries use [CC BY 4.0](../../LICENSE-DATA.txt). Credit Maryam Fatima, R-Metric CPU arithmetic stress test, version 0.1.0. The notebook code uses [Apache 2.0](../../LICENSE). The optional Qwen checkpoints and their outputs are excluded.
