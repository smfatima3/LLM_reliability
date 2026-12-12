# Working with the scripts

Run the commands in the [root README](../README.md) from the repository root. `run_experiments.py` and `python -m main_scripts.real_simulator` share a deterministic simulator. `All_tables_generator.py` and `generate_all_results.py` are compatibility entry points for `python -m main_scripts.evaluation`. With no arguments they analyze the three public examples. Pass a directory of complete JSONL files to replay other runs. They no longer print hard-coded paper tables or hypothetical cost savings.

## Optional single-device training

For a full-length offline smoke test with the optional packages, run `python -m main_scripts.cpu_demo runs/paired`. This trains two identical, randomly initialized miniature Qwen3 models for 600 steps each on synthetic tokens. One receives a learning-rate spike at step 300, the other is a control. The check compares their pre-injection histories and verifies both the spike and recovery. It produces CSV, JSON and a plot in each run folder. These are software checks only.

The following command downloads pretrained weights and a streamed subset of IMDb. It requires network access, sufficient memory for full-parameter AdamW and the [optional requirements](requirements.txt). The CPU integration test in the root README avoids those downloads. Use a new output directory for each experiment.

```sh
python -m main_scripts.run_qwen_case_study --model-size 0.6B --max-steps 600 --fault-step 300 --eval-every 20 --accumulation 2 --output runs/qwen
python -m main_scripts.visualization runs/qwen
```

The trainer uses a held-out batch, masks padding labels, accumulates gradients, measures the gradient norm before clipping and applies a temporary learning-rate multiplier for 20 optimizer steps. Set `--fault-step 0` for a control. The scheduler recomputes the intended rate every step. Training writes `results.json`, `summary.json` and, when evaluations exist, `metrics.csv`. The plotting command writes `training_trace.png`. A non-finite loss or gradient, or training loss above 100, ends the run. Exceptions loading the requested model propagate. No alternate model is selected.

This example has one worker and no external hardware feed. Raw variance and the raw event rate are zero. Ties in the paper’s rank transformation can still give nonzero normalized contributions. A run with no terminal failure has no measurable lead. This example cannot reproduce a multi-GPU experiment. The older `results/` example lacks the full JSON required by the plotting command.

## Baselines

The core evaluation computes three consecutive loss increases, a loss spike above three standard deviations of the preceding ten losses, a maximum worker norm above 100 and two normalized component ablations. Each method uses only runs with its required columns. Compare the reported sample counts.

The optional learned comparison expects two folders of synthetic logs with distinct seeds. The training folder must contain only successful controls. Isolation Forest uses validation loss with contamination 0.05. The LSTM predicts three standardized signals from ten previous observations with 16 hidden units and a 95th-percentile residual cutoff. VAR(3) uses least squares and a mean plus 2.5 standard deviations cutoff. No training window crosses a run boundary. Evaluation observations do not enter fitting. The initial unscored sequence prefix counts as inactive.

The separate diagnostic export uses `python -m main_scripts.historical PATH_TO_ARCHIVE PREVIOUS_SUPPLEMENT_EXTRA runs/diagnostics`. The second input is the directory containing the earlier summary text. Verification of released files needs neither source folder.

## Rebuild the release assets

```sh
python -m main_scripts.benchmark runs/rebuild
python -m main_scripts.release --build runs/rebuild/logs
python -m main_scripts.release
```

The build command replaces the generated ZIPs, page trace data, result tables and hash manifest in the checkout. The last command is read-only. To re-extract the historical data from the author's collection, use `python -m main_scripts.import_archive PATH_TO_ARCHIVE runs/reimport`. The original collection is not required to verify the distributed data. Review any changes to source files before using the export.
