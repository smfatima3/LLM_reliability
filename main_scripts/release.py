"""Build and check the data files used by the static project page."""
import argparse
import csv
import hashlib
import json
import math
import tempfile
import zipfile
from pathlib import Path

from .benchmark import benchmark
from . import cpu_rerun
from .evaluation import ROOT, load_runs, evaluate, write_csv, parse_log
from .metric import ReliabilityMonitor
from .historical import validate as validate_diagnostics

DATA = ROOT / "data"
SITE = ROOT / "docs"
ARCHIVE = DATA / "archive"
SYNTHETIC = DATA / "synthetic"
CHECKS = DATA / "SHA256SUMS"
PACK = SITE / "synthetic-v1.zip"


def validate(condition, message):
    if not condition:
        raise ValueError(message)


def read_table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def validate_archive():
    validate_diagnostics(ARCHIVE / "diagnostics")
    rows = read_table(ARCHIVE / "measurements.csv")
    runs = read_table(ARCHIVE / "runs.csv")
    sources = read_table(ARCHIVE / "sources.csv")
    validate(len(runs) == 42 and len(rows) == 1221, "unexpected archive size")
    validate(len(sources) == len({r["run_id"] for r in sources}) == 47, "duplicate or missing sources")
    by_id = {r["run_id"]: r for r in sources}
    seen = set()
    for run in runs:
        key = run["run_id"]
        samples = [s for s in rows if s["run_id"] == key]
        validate(len(samples) == int(run["samples"]) == int(by_id[key]["samples"]), key)
        steps = [int(s["step"]) for s in samples]
        validate(steps == sorted(set(steps)), f"step order in {key}")
        signature = tuple((s["step"], s["loss"], s["r_metric"]) for s in samples)
        validate(signature not in seen, f"duplicate series {key}")
        seen.add(signature)
        for s in samples:
            validate(all(math.isfinite(float(v)) for k, v in s.items() if k != "run_id"), key)
            components = ("lambda", "sigma_sq", "delta_l")
            validate(all(0 <= float(s[k + "_norm"]) <= 1 for k in components), key)
            score = sum(float(run["weight_" + k]) * float(s[k + "_norm"]) for k in components)
            validate(math.isclose(score, float(s["r_metric"]), abs_tol=1e-8), f"score in {key}")
    for run in load_runs(ARCHIVE / "simulations"):
        validate(len(run["samples"]) == int(by_id[run["run_id"]]["samples"]), "bad sample count")
    return len(rows)


def traces(logdir):
    names = ["Llama-3-8B_LR_SPIKE_000", "Mistral-7B_DATA_CORRUPTION_001",
             "GPT-4-MoE_NCCL_BUG_000"]
    runs = [parse_log(logdir / (name + ".jsonl")) for name in names]
    runs += [parse_log(ROOT / "JSONL/run_001_llama3_router_imbalance_failure.jsonl"),
             parse_log(ARCHIVE / "simulations/run_001_gpt-2_lr_spike_medium_rep1.jsonl")]
    data = []
    for run in runs:
        data.append(dict(id=run["run_id"], injection=run["injection"], failure=run["failure"],
                         threshold=run["config"]["alert_thresholds"]["r_metric"],
                         points=[[s["step"], s["r_metric"], s["validation_loss"],
                                  s["lambda_norm"], s["sigma_sq_norm"], s["delta_l_norm"]]
                                 for s in run["samples"]]))
    return "const traces = " + json.dumps(data, allow_nan=False, separators=(",", ":")) + ";\n"


def bundle(path, entries):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, source in entries:
            info = zipfile.ZipInfo(name)
            info.external_attr = 0o644 << 16
            z.writestr(info, source.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)


def archived_rows():
    return [evaluate(run) for folder in (ROOT / "JSONL", ARCHIVE / "simulations")
            for run in load_runs(folder)]


def inventory():
    paths = [p for directory in (DATA, ROOT / "JSONL", ROOT / "results")
             for p in directory.rglob("*") if p.is_file() and p != CHECKS]
    paths.extend([PACK, SITE / "archive.zip", SITE / "traces.js", cpu_rerun.PACK, cpu_rerun.MERGED])
    return "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n"
                   for p in sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix()))


def build(logdir):
    validate_archive()
    SITE.mkdir(exist_ok=True)
    SYNTHETIC.mkdir(exist_ok=True)
    rows, report = benchmark(load_runs(logdir))
    write_csv(SYNTHETIC / "runs.csv", rows)
    write_csv(ARCHIVE / "outcomes.csv", archived_rows())
    (SYNTHETIC / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                            encoding="utf8", newline="\n")
    (SITE / "traces.js").write_text(traces(logdir), encoding="utf8", newline="\n")
    common = [("LICENSE-DATA.txt", ROOT / "LICENSE-DATA.txt"), ("README.md", DATA / "README.md")]
    bundle(PACK, common + [(p.name, p) for p in sorted(SYNTHETIC.iterdir())] +
           [("logs/" + p.name, p) for p in sorted(logdir.glob("*.jsonl"))])
    bundle(SITE / "archive.zip", common + [(p.relative_to(ROOT).as_posix(), p)
           for d in (ROOT / "JSONL", ARCHIVE, ROOT / "results") for p in sorted(d.rglob("*")) if p.is_file()])
    CHECKS.write_text(inventory(), encoding="utf8", newline="\n")


def verify():
    validate(CHECKS.read_text(encoding="utf8") == inventory(), "data inventory has changed")
    cpu_rerun.verify()
    validate_archive()
    with tempfile.TemporaryDirectory() as td:
        directory = Path(td)
        table = directory / "table.csv"
        write_csv(table, archived_rows())
        validate(table.read_bytes() == (ARCHIVE / "outcomes.csv").read_bytes(), "archive replay")
        with zipfile.ZipFile(PACK) as z:
            validate(z.testzip() is None, "damaged synthetic archive")
            for name in z.namelist():
                if name.startswith("logs/") and name.endswith(".jsonl"):
                    p = directory / Path(name).name
                    with p.open("xb") as f:
                        f.write(z.read(name))
        runs = load_runs(directory)
        for run in runs:
            monitor = ReliabilityMonitor()
            for m in run["samples"]:
                if m["hardware_event"]:
                    monitor.log_hardware_event(m["step"])
                calc = monitor.update(m["step"], m["step"], m["worker_norms"], m["validation_loss"])
                for key, value in calc.items():
                    validate(math.isclose(m[key], value, abs_tol=1e-10), f"{run['run_id']} {key}")
        rows, report = benchmark(runs)
        write_csv(table, rows)
        validate(table.read_bytes() == (SYNTHETIC / "runs.csv").read_bytes(), "synthetic replay")
        expected = json.loads((SYNTHETIC / "report.json").read_bytes())
        for key in ("all_runs", "test_default", "test_control_p95", "n_calibration_controls"):
            validate(report[key] == expected[key], f"report discrepancy in {key}")
        validate(math.isclose(report["control_p95_threshold"], expected["control_p95_threshold"]),
                 "calibration discrepancy")
        validate(traces(directory) == (SITE / "traces.js").read_text(encoding="utf8"), "page data")
    print("Verified checksums, 8 historical simulations, 42 telemetry series, historical diagnostics, "
          "720 CPU ablation runs, 720 synthetic benchmark runs and page data.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, help="repackage a freshly generated full log directory")
    args = parser.parse_args()
    if args.build:
        build(args.build)
    verify()
