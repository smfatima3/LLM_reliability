"""Export only whitelisted numeric telemetry from the author's local experiment archive."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from .evaluation import parse_log, write_csv, finite, check_numbers

FIELDS = ("lambda", "sigma_sq", "delta_l", "lambda_norm", "sigma_sq_norm",
          "delta_l_norm", "r_metric")
SUPPLEMENT = "455_A_Proactive_Reliability_Me_Supplementary Material"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(source, target):
    if target.exists() and any(target.iterdir()):
        raise ValueError("choose an empty export directory")
    simulations = target / "simulations"
    simulations.mkdir(parents=True, exist_ok=True)
    provenance, series, observations = [], [], []
    seen = set()

    def record(run, path, index, count):
        provenance.append(dict(run_id=run, source=path.relative_to(source).as_posix(),
                               item=index, source_sha256=digest(path), samples=count))

    for path in sorted((source / "r-metric").glob("*.jsonl")) + [
        source / SUPPLEMENT / "run_001_gpt2_node_failure (1).jsonl"
    ]:
        run = parse_log(path)
        run_id = path.stem.replace(" (1)", "_supplement")
        dest = simulations / (run_id + ".jsonl")
        content = path.read_text(encoding="utf8")
        if re.search(r"(?i)(token|password|secret|@|https?://|[a-z]:\\)", content):
            raise ValueError(f"review unexpected text in {path.name}")
        dest.write_text(content, encoding="utf8", newline="\n")
        record(run_id, path, "", len(run["samples"]))

    paths = []
    for subdir in ("r-metric new", "r-metric new/qwen", "r-metric new/other",
                   "results/4xt4", "testing script for rebuttal"):
        paths.extend(p for p in sorted((source / subdir).glob("results*.json"))
                     if not (subdir == "results/4xt4" and p.name in ("results (2).json", "results (3).json")))
    for subdir in ("2xt4", "T4", "L4"):
        paths.extend(sorted((source / "results" / subdir).glob("scaling_results*.json")))

    for path in paths:
        obj = json.loads(path.read_bytes())
        check_numbers(obj)
        scaling = isinstance(obj, list)
        for i, entry in enumerate(obj if scaling else [obj]):
            if scaling:
                rows = entry["metrics_history"]
                weights = [entry["weight_" + k] for k in FIELDS[:3]]
                model, gpu = "", entry["gpu_config"]
                scheduled = entry["fault_injection_step"]
                first = entry["first_alert_step"]
                threshold = None
                if entry["crash_step"] is not None:
                    raise ValueError("review new crash metadata")
            else:
                cfg, rows = entry["config"], entry["metrics"]
                weights = [cfg["r_metric_weights"][k] for k in FIELDS[:3]]
                model, gpu = cfg["model_name"], ""
                scheduled = cfg["fault_injection_step"]
                first = entry["alerts"]["r_metric"]
                threshold = cfg["r_metric_alert_threshold"]
            if not all(re.fullmatch(r"[\w./-]*", label) for label in (model, gpu)):
                raise ValueError("unexpected metadata")
            if not all(finite(x) for x in weights + [scheduled] +
                       [v for v in (threshold, first) if v is not None]):
                raise ValueError("invalid metadata")
            run_id = ("scale" if scaling else "case") + "-" + digest(path)[:10] + f"-{i}"
            samples = []
            last = -1
            for row in rows:
                loss = row["loss" if scaling else "train_loss"]
                values = {k: row[k] for k in FIELDS}
                if not all(finite(x) for x in (loss, *values.values())) or row["step"] <= last:
                    raise ValueError(f"invalid sample in {path}")
                last = row["step"]
                samples.append(dict(step=last, loss=loss, **values))
            signature = json.dumps(samples, sort_keys=True)
            if signature in seen:
                print(f"Skipping identical telemetry from {path.name}, item {i}")
                continue
            seen.add(signature)
            series.append(dict(run_id=run_id, configured_model=model, gpu_label=gpu,
                               scheduled_step=scheduled, reported_first_alert=first,
                               threshold=threshold, weight_lambda=weights[0],
                               weight_sigma_sq=weights[1], weight_delta_l=weights[2],
                               samples=len(samples)))
            observations.extend(dict(run_id=run_id, **row) for row in samples)
            record(run_id, path, i if scaling else "", len(samples))
    write_csv(target / "sources.csv", provenance)
    write_csv(target / "runs.csv", series)
    write_csv(target / "measurements.csv", observations)
    print(f"Exported {len(series)} telemetry series, {len(observations)} samples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    export(args.source, args.target)
