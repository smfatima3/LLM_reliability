"""Re-extract earlier, non-benchmark records without exporting notebooks or prompts."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from .evaluation import write_csv

SIGNALS = ("lambda", "sigma_sq", "delta_l", "lambda_norm", "sigma_sq_norm", "delta_l_norm")
METHODS = {"R-Metric", "Loss Spike (3σ)", "Grad Norm", "Combined Heuristic"}
FAULTS = {"LR_SPIKE", "GRADIENT_EXPLOSION", "ROUTER_IMBALANCE", "IO_BOTTLENECK"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate(folder):
    for filename in ("qwen2_telemetry.csv", "qwen_early_scores.csv"):
        records = read(folder / filename)
        require([int(r["step"]) for r in records] == list(range(20, 800, 20)), filename)
        for r in records:
            require(all(math.isfinite(float(v)) for v in r.values()), filename)
            if filename == "qwen2_telemetry.csv":
                score = .52 * float(r["sigma_sq_norm"]) + .78 * float(r["delta_l_norm"])
                require(math.isclose(score, float(r["r_metric"]), abs_tol=1e-8), "score mismatch")
                require(float(r["sigma_sq"]) == float(r["grad_norm"]) == 0, "check gradient trace")
    timing = read(folder / "method_alerts.csv")
    keys = set()
    for r in timing:
        require(r["method"] in METHODS and r["fault_type"] in FAULTS, "unexpected method or fault")
        key = (r["method"], r["fault_type"], int(r["simulated_gpus"]), int(r["repetition"]))
        require(key[2] in (64, 128, 256, 512) and 0 <= key[3] < 10 and key not in keys, "bad key")
        keys.add(key)
        first = int(r["first_alert_step"]) if r["first_alert_step"] else None
        total, onset = int(r["total_alerts"]), int(r["scheduled_step"])
        require(total >= 0 and onset > 0 and (first is None) == (total == 0), "alert counts")
        timing_label = "none" if first is None else "before" if first < onset else "at_or_after"
        require(r["first_alert_timing"] == timing_label, "timing mismatch")
    require(len(keys) == 640, "incomplete method matrix")
    sweep = read(folder / "threshold_sweep.csv")
    require([float(r["threshold"]) for r in sweep] == [.4, .45, .5, .55, .6, .65, .7], "thresholds")
    require(all(0 <= float(r["reported_f1"]) <= 1 for r in sweep), "score outside bounds")
    source_rows = read(folder / "sources.csv")
    require(len(source_rows) == 5 and all(re.fullmatch("[0-9a-f]{64}", r["sha256"])
                                         for r in source_rows), "invalid source manifest")
    return Counter((r["method"], r["first_alert_timing"]) for r in timing)


def extract(collection, previous, target):
    """Use the R-Metric collection and the prior supplement's extra folder."""
    target.mkdir(parents=True, exist_ok=False)
    sources = []

    def source(path, output):
        sources.append(dict(filename=path.name, output=output,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        return path

    log = source(collection / "experiment.log", "qwen2_telemetry.csv").read_text(encoding="utf8")
    cfg, _ = json.JSONDecoder().raw_decode(log.split("Configuration: ", 1)[1])
    require(cfg["model_name"] == "Qwen/Qwen2-1.5B-Instruct" and cfg["fault_injection_step"] == 400
            and cfg["r_metric_alert_threshold"] == .6 and "Training completed!" in log, "wrong run")
    for path, output, fields in (
        (collection / "metrics.csv", "qwen2_telemetry.csv",
         ("step", "train_loss", "grad_norm", *SIGNALS, "r_metric")),
        (collection / "r-metric new/case_study_results_qwen.csv", "qwen_early_scores.csv",
         ("step", "train_loss", "r_metric")),
    ):
        raw = read(source(path, output))
        if output == "qwen_early_scores.csv":
            require(all(row["train_loss"] == row["validation_loss"] for row in raw), "check proxy")
        rows = [{k: int(r[k]) if k == "step" else float(r[k]) for k in fields} for r in raw]
        write_csv(target / output, rows)

    metrics = source(collection / "paper_ready_prod_code/experiment_results.csv", "method_alerts.csv")
    timings = []
    for r in read(metrics):
        require(not r["failure_step"], "review unexpected failure step")
        start = int(r["fault_injection_step"])
        first = float(r["first_alert_step"]) if r["first_alert_step"] else None
        require(first is None or first.is_integer() and first >= 0, "invalid alert")
        label = "none" if first is None else "before" if first < start else "at_or_after"
        timings.append(dict(method=r["method"], fault_type=r["fault_type"],
                            simulated_gpus=int(r["gpu_count"]), repetition=int(r["repetition"]),
                            scheduled_step=start, first_alert_step=None if first is None else int(first),
                            total_alerts=int(r["total_alerts"]), first_alert_timing=label))
    write_csv(target / "method_alerts.csv", timings)
    old = source(previous / "all_result.txt", "threshold_sweep.csv").read_text(encoding="utf8")
    pairs = re.findall(r"(?m)^\|\s*(0\.\d\d)\s*\|\s*(0\.\d\d\d)\s*\|", old)
    write_csv(target / "threshold_sweep.csv",
              [dict(threshold=t, reported_f1=f1) for t, f1 in pairs])
    write_csv(target / "sources.csv", sources)
    return validate(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("collection", "previous", "target"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(extract(args.collection, args.previous, args.target))
