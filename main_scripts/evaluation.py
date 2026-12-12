"""Strict event-log replay. Never infer a crash from a scheduled injection."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean, pstdev

from .metric import THRESHOLD

ROOT = Path(__file__).resolve().parents[1]


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def check_numbers(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            check_numbers(value)
    elif isinstance(obj, list):
        for value in obj:
            check_numbers(value)
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError("non-finite JSON number")


def parse_log(path):
    path = Path(path)
    try:
        events = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        check_numbers(events)
        if len(events) < 3 or events[0]["event"] != "EXPERIMENT_START":
            raise ValueError("missing start or incomplete run")
        config = events[0]["config"]
        final = events[-1]
        if final["event"] not in ("EXPERIMENT_SUCCESS", "EXPERIMENT_FAILURE"):
            raise ValueError("missing terminal event")
        success = final["event"] == "EXPERIMENT_SUCCESS"
        end = final["step"]
        if type(end) is not int or end < 1 or end > config["total_training_steps"]:
            raise ValueError("invalid terminal step")
        if success and end != config["total_training_steps"]:
            raise ValueError("premature completion")
        threshold = config["alert_thresholds"]["r_metric"]
        if not finite(threshold) or threshold < 0:
            raise ValueError("invalid threshold")
        samples, injection, last = [], None, -1
        for event in events[1:-1]:
            step = event["step"]
            if type(step) is not int or not last <= step <= end or step < 0:
                raise ValueError("invalid or out-of-order step")
            if event["event"] == "FAULT_INJECTED":
                if injection is not None or last == step:
                    raise ValueError("duplicate or misplaced injection")
                injection = step
            elif event["event"] == "METRICS":
                if samples and samples[-1]["step"] == step:
                    raise ValueError("duplicate measurement")
                if not finite(event["r_metric"]):
                    raise ValueError("invalid score")
                samples.append(event)
            else:
                raise ValueError("unexpected event")
            last = step
        if not samples:
            raise ValueError("no measurements")
        fault = config["fault_injection"]
        if injection != fault.get("trigger_step") or (injection is None) != (fault["type"] == "NONE"):
            raise ValueError("fault metadata does not match recorded injection")
        return dict(run_id=path.stem, config=config, samples=samples,
                    injection=injection, failure=None if success else end)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_runs(directory):
    paths = sorted(Path(directory).glob("*.jsonl"))
    if not paths:
        raise ValueError(f"No JSONL logs in {directory}")
    return [parse_log(path) for path in paths]


def alerts(samples, method, threshold, warmup):
    """Return rising edges, independent of sticky historical alerts."""
    history = []
    steps = []
    previous = False
    for row in samples:
        if method in ("r_metric", "sigma_sq_norm", "delta_l_norm"):
            active = row[method] > threshold
        elif method == "gradient":
            active = row["grad_norm"] > 100
        else:
            loss = row["validation_loss"]
            if method == "slope":
                active = len(history) >= 3 and history[-3] < history[-2] < history[-1] < loss
            elif method == "loss_spike":
                window = history[-10:]
                active = (len(window) == 10 and pstdev(window) > 0 and
                          loss > fmean(window) + 3 * pstdev(window))
            else:
                raise ValueError(f"Unknown method {method}")
            history.append(loss)
        active = row["step"] > warmup and active
        if active and not previous:
            steps.append(row["step"])
        previous = active
    return steps


def evaluate(run, method="r_metric", threshold=None):
    cfg = run["config"]
    if threshold is None:
        threshold = cfg["alert_thresholds"]["r_metric"]
    if not finite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    steps = alerts(run["samples"], method, threshold, cfg.get("warmup_steps", -1))
    injection, failure = run["injection"], run["failure"]
    pre = [t for t in steps if injection is not None and t < injection]
    warning = next((t for t in steps if failure is not None and
                    (injection is None or t >= injection) and t < failure), None)
    outcome = ("TP" if warning is not None else "FN") if failure is not None else (
        "FP" if steps else "TN")
    return {
        "run_id": run["run_id"], "model": cfg["model_type"],
        "fault": cfg["fault_injection"]["type"], "injection_step": injection,
        "failure_step": failure, "method": method, "threshold": threshold if method in
        ("r_metric", "sigma_sq_norm", "delta_l_norm") else None,
        "first_alert": steps[0] if steps else None,
        "alerts": len(steps), "pre_fault_alerts": len(pre),
        "warning_step": warning, "lead_steps": failure - warning if warning is not None else None,
        "outcome": outcome,
    }


def summarize(rows):
    if not rows:
        raise ValueError("empty evaluation")
    counts = Counter(r["outcome"] for r in rows)
    tp, fp, tn, fn = (counts[k] for k in ("TP", "FP", "TN", "FN"))
    leads = [r["lead_steps"] for r in rows if r["lead_steps"] is not None]

    def ratio(a, b):
        return a / b if b else None

    return dict(runs=len(rows), tp=tp, fp=fp, tn=tn, fn=fn,
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                f1=ratio(2 * tp, 2 * tp + fp + fn), fpr=ratio(fp, fp + tn),
                runs_with_pre_fault_alerts=sum(r["pre_fault_alerts"] > 0 for r in rows),
                mean_lead_steps=fmean(leads) if leads else None)


def compare(runs, threshold=None):
    methods = {"r_metric": "r_metric", "slope": "validation_loss",
               "loss_spike": "validation_loss", "gradient": "grad_norm",
               "sigma_sq_norm": "sigma_sq_norm", "delta_l_norm": "delta_l_norm"}
    result = {}
    for method, field in methods.items():
        eligible = [r for r in runs if all(finite(s.get(field)) for s in r["samples"])]
        if eligible:
            result[method] = summarize([evaluate(r, method, threshold) for r in eligible])
    return result


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "JSONL")
    parser.add_argument("--threshold", type=float, help="override the threshold stored in each log")
    parser.add_argument("--csv", type=Path, help="write per-run R-Metric outcomes")
    args = parser.parse_args()
    try:
        runs = load_runs(args.directory)
        report = compare(runs, args.threshold)
        rows = [evaluate(run, threshold=args.threshold) for run in runs]
        if args.csv:
            write_csv(args.csv, rows)
        by_fault = {fault: summarize([r for r in rows if r["fault"] == fault])
                    for fault in sorted({r["fault"] for r in rows})}
        sweep = {str(t): summarize([evaluate(r, threshold=t) for r in runs])["f1"]
                 for t in (0.4, 0.5, THRESHOLD, 0.6, 0.7, 0.8)}
        print(json.dumps(dict(methods=report, by_fault=by_fault, f1_at_threshold=sweep),
                         indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
