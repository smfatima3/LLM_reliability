"""Check the 233ba7f ablation logs or rerun the pinned CPU simulator."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/cpu-rerun"
PACK = ROOT / "docs/cpu-rerun.zip"
MERGED = ROOT / "docs/cpu-rerun.jsonl"
COMMIT = "233ba7f22867b178d9387166693487a6ea9d4dd8"
SEED = 193
SOURCES = {
    "run_ablation_studies.py": "bd99e3034fc2aed355766f386e7396f277e841e74809d6f7d38776713508cf80",
    "simulator.py": "7e29e8c0ec5abcb80a4665c54dc9727e24037045dff2e4f512851314517f6bb8",
}
MODES = ("FULL_METRIC", "LAMBDA_ONLY", "SIGMA_ONLY", "DELTA_L_ONLY")
MODELS = ("Llama-3-8B", "Mistral-7B", "GPT-4-MoE")
SCENARIOS = ("EXPERT_FAILURE", "ROUTER_IMBALANCE", "GRADIENT_EXPLOSION", "LR_SPIKE", "NONE")
PARAMS = {"EXPERT_FAILURE": {"expert_to_kill": 2}, "ROUTER_IMBALANCE": {"imbalance_factor": 0.7}}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def matrix():
    cases = itertools.product(MODES, MODELS, SCENARIOS, range(1, 13))
    for i, (mode, model, scenario, rep) in enumerate(cases, 1):
        run = f"run_{i:03d}_{model.lower()}_{scenario.lower()}_rep{rep}"
        yield f"logs_{mode}/{run}.jsonl", run, mode, model, scenario, rep


def check_events(events, run, mode, model, scenario):
    expected = {
        "experiment_id": run, "model_type": model, "METRIC_MODE": mode,
        "num_workers": 8, "total_training_steps": 5000, "eval_every_n_steps": 100,
        "fault_injection": {"type": scenario, "trigger_step": 2500, "params": PARAMS.get(scenario, {})},
        "alert_thresholds": {"r_metric": 0.57},
    }
    require(len(events) >= 3 and events[0] == {"event": "EXPERIMENT_START", "config": expected},
            f"{run}: missing or incorrect start")
    failed = scenario in ("LR_SPIKE", "GRADIENT_EXPLOSION")
    step = events[-1].get("step")
    require(type(step) is int and (2500 <= step <= 2514 if failed else step == 5000),
            f"{run}: unexpected terminal step")
    outcome = "EXPERIMENT_FAILURE" if failed else "EXPERIMENT_SUCCESS"
    require(events[-1] == {"step": step, "event": outcome}, f"{run}: wrong outcome")
    require(len(events) == 2 + step // 100, f"{run}: wrong measurement count")
    limit = {"FULL_METRIC": 1.28, "LAMBDA_ONLY": 0.0}.get(mode, 1.0)
    for index, event in enumerate(events[1:-1], 1):
        score = event.get("r_metric")
        require(event == {"step": index * 100, "event": "METRICS", "r_metric": score},
                f"{run}: unexpected event at sample {index}")
        require(type(score) in (int, float) and math.isfinite(score) and 0 <= score <= limit,
                f"{run}: invalid score at sample {index}")


def exports(names, read):
    """Derive both representations from the original per-run byte streams."""
    require(sorted(names) == sorted(case[0] for case in matrix()), "unexpected or missing log files")
    manifest = io.StringIO()
    writer = csv.writer(manifest, lineterminator="\n")
    writer.writerow(["source_file", "run_id", "mode", "model", "scenario", "repetition",
                     "measurements", "outcome", "terminal_step", "sha256"])
    merged = io.StringIO()
    for path, run, mode, model, scenario, rep in matrix():
        raw = read(path)
        events = [json.loads(line) for line in raw.splitlines()]
        check_events(events, run, mode, model, scenario)
        writer.writerow([path, run, mode, model, scenario, rep, len(events) - 2,
                         events[-1]["event"], events[-1]["step"], hashlib.sha256(raw).hexdigest()])
        record = dict(run_id=run, source_file=path, source_commit=COMMIT, batch_seed=SEED, events=events)
        merged.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    return manifest.getvalue().encode(), merged.getvalue().encode()


def verify():
    with zipfile.ZipFile(PACK) as z:
        for name, digest in SOURCES.items():
            require(hashlib.sha256(z.read("source/" + name)).hexdigest() == digest, name)
        for f in (DATA / "README.md", ROOT / "LICENSE", ROOT / "LICENSE-DATA.txt"):
            require(z.read(f.name) == f.read_bytes(), f.name)
        manifest, merged = exports([n for n in z.namelist() if n.endswith(".jsonl")], z.read)
        require(manifest == z.read("manifest.csv") == (DATA / "manifest.csv").read_bytes(),
                "CPU manifest mismatch")
        require(merged == MERGED.read_bytes(), "CPU JSONL mismatch")


def rerun(directory):
    """Execute only the two pinned scripts in a fresh directory with one batch seed."""
    directory.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(PACK) as z:
        for name, digest in SOURCES.items():
            code = z.read("source/" + name)
            require(hashlib.sha256(code).hexdigest() == digest, name)
            (directory / name).write_bytes(code)
    command = ("import random, run_ablation_studies; "
               f"random.seed({SEED}); run_ablation_studies.main()")
    with (directory / "stdout.txt").open("wb") as log:
        subprocess.run([sys.executable, "-B", "-c", command], cwd=directory, stdout=log, check=True)
    names = [p.relative_to(directory).as_posix() for p in directory.glob("logs_*/*.jsonl")]
    manifest, merged = exports(names, lambda p: (directory / p).read_bytes())
    (directory / "manifest.csv").write_bytes(manifest)
    (directory / MERGED.name).write_bytes(merged)
    # Raw hashes are platform dependent because the old logger uses native line endings.
    require(merged == MERGED.read_bytes(), "event values differ from the released rerun")
    print(f"All 720 event streams match. Output in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", type=Path, help="new output folder for the CPU rerun (requires NumPy)")
    args = parser.parse_args()
    verify()
    print("Verified all 720 CPU logs, the manifest, the pinned scripts and the merged JSONL.")
    if args.rerun:
        rerun(args.rerun)
