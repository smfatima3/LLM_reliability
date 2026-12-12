"""Rebuild the synthetic benchmark and test a control-only calibration policy."""
import argparse
import json
import math
from pathlib import Path

from .evaluation import evaluate, load_runs, summarize, write_csv, compare
from .real_simulator import FAULTS, MODELS, STUDY, generate


def control_threshold(controls, quantile=0.95):
    """Nearest-rank quantile of per-control maxima, using no failure labels."""
    if not controls or not 0 < quantile <= 1:
        raise ValueError("need controls and a valid quantile")
    peaks = []
    for run in controls:
        if run["injection"] is not None or run["failure"] is not None:
            raise ValueError("calibration requires fault-free controls")
        peaks.append(max(m["r_metric"] for m in run["samples"]
                         if m["step"] > run["config"]["warmup_steps"]))
    return sorted(peaks)[math.ceil(len(peaks) * quantile) - 1]


def benchmark(runs):
    expected = {f"{m}_{f}_{i:03d}" for m in MODELS for f in FAULTS for i in range(40)}
    if len(runs) != len(expected) or {r["run_id"] for r in runs} != expected:
        raise ValueError("expected the complete synthetic matrix")
    controls, holdout, rows = [], [], []
    for r in runs:
        cfg = r["config"]
        if cfg.get("origin") != "synthetic-v1" or cfg["seed"] != f"{STUDY['seed']}:{r['run_id']}":
            raise ValueError("unexpected synthetic provenance")
        rep = int(r["run_id"].rsplit("_", 1)[1])
        if rep >= 20:
            holdout.append(r)
        elif r["injection"] is None:
            controls.append(r)
        rows.append(dict(**evaluate(r), scenario=cfg["scenario"], repetition=rep,
                         severity=cfg["fault_injection"]["severity"],
                         split="test" if rep >= 20 else "development"))
    threshold = control_threshold(controls)
    report = {
        "origin": "synthetic-v1",
        "all_runs": compare(runs),
        "n_calibration_controls": len(controls),
        "control_p95_threshold": threshold,
        "test_default": summarize([evaluate(r) for r in holdout]),
        "test_control_p95": summarize([evaluate(r, threshold=threshold) for r in holdout]),
    }
    return rows, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    logdir = args.output / "logs"
    generate(logdir, STUDY["repetitions"])
    rows, report = benchmark(load_runs(logdir))
    write_csv(args.output / "runs.csv", rows)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)
                                            + "\n", encoding="utf8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
