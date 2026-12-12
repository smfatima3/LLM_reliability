"""Seeded toy telemetry, not a reconstruction of unpublished measurements."""
import argparse
import itertools
import json
import math
import random
from pathlib import Path

if __package__:
    from .metric import ReliabilityMonitor, THRESHOLD, WARMUP, WEIGHTS, SETTINGS
else:
    from metric import ReliabilityMonitor, THRESHOLD, WARMUP, WEIGHTS, SETTINGS

STUDY = SETTINGS["simulation_study"]
MODELS = STUDY["model_architectures"]
FAULTS = STUDY["fault_types"]
# Scenario coefficients are explicit simulation assumptions. Each row changes
# loss drift, worker dispersion, and event probability per evaluation.
EFFECTS = {
    "GRADIENT_EXPLOSION": (1.4, 38, 0),
    "LR_SPIKE": (2.4, 6, 0),
    "DATA_CORRUPTION": (1.8, 1, 0),
    "BIT_FLIP": (0.9, 9, 0.4),
    "IO_BOTTLENECK": (0.0, 0, 0.9),
    "NCCL_BUG": (0.1, 4, 0.6),
    "ROUTER_IMBALANCE": (0.3, 5, 0),
    "EXPERT_FAILURE": (0.5, 2, 0),
    "GQA_MISMATCH": (0.6, 1, 0),
    "RMS_NORM_ERROR": (0.4, 12, 0),
    "NONE": (0, 0, 0),
}


def configurations(repetitions, seed, probability):
    if repetitions <= 0 or not 0 <= probability <= 1:
        raise ValueError("invalid repetitions or injection probability")
    for rep, model, scenario in itertools.product(range(repetitions), MODELS, FAULTS):
        run_id = f"{model}_{scenario}_{rep:03d}"
        key = f"{seed}:{run_id}"
        rng = random.Random(key)
        injected = rng.random() < probability
        yield {
            "experiment_id": run_id, "origin": "synthetic-v1", "seed": key,
            "model_type": model, "scenario": scenario, "num_workers": STUDY["num_workers"],
            "total_training_steps": STUDY["total_training_steps"],
            "eval_every_n_steps": STUDY["eval_every_n_steps"],
            "fault_injection": {"type": scenario if injected else "NONE",
                                "trigger_step": rng.randint(16, 33) * 100 if injected else None,
                                "severity": rng.choice(["low", "medium", "high"])},
            "r_metric_weights": WEIGHTS, "alert_thresholds": {"r_metric": THRESHOLD},
            "warmup_steps": WARMUP,
        }


def simulate(config):
    """Produce a causal stream. No alert is used to determine failure or fault onset."""
    rng = random.Random(config["seed"] + ":telemetry")
    monitor = ReliabilityMonitor()
    fault = config["fault_injection"]
    at = fault["trigger_step"]
    loss_gain, dispersion, event_rate = EFFECTS[fault["type"]]
    severity = {"low": 0.25, "medium": 0.7, "high": 1.3}[fault["severity"]]
    model_scale = dict(zip(MODELS, (1., 0.85, 1.2)))[config["model_type"]]
    interval, end = config["eval_every_n_steps"], config["total_training_steps"]
    if end % interval or (at is not None and (at % interval or not 0 < at <= end)):
        raise ValueError("injection and end must align to the evaluation interval")
    yield {"event": "EXPERIMENT_START", "config": config}
    for step in range(interval, end + 1, interval):
        if at == step:
            yield {"event": "FAULT_INJECTED", "step": step, "details": fault["type"]}
        age = 0 if at is None or step < at else 1 + (step - at) / interval
        # Sustained optimization faults grow geometrically. I/O stalls only
        # trigger hardware events. Communication faults perturb a worker.
        strength = severity * age
        noise = rng.uniform(-0.045, 0.045)
        base = 1.0 + model_scale * 3 * math.exp(-step / 2200)
        extra = loss_gain * (math.exp(0.55 * strength) - 1)
        if fault["type"] == "NCCL_BUG":
            extra = loss_gain * min(1, strength)
        train = base + noise + extra
        val = train + 0.08 + rng.uniform(-0.025, 0.025)
        norms = [(1 + 9 * math.exp(-step / 2000)) * rng.uniform(0.9, 1.1)
                 for _ in range(config["num_workers"])]
        if strength:
            norms[0] += dispersion * strength * rng.uniform(0.6, 1.4)
        event = rng.random() < (event_rate if age else 0.0)
        if event:
            monitor.log_hardware_event(step)
        yield {"event": "METRICS", **monitor.update(step, step, norms, val),
               "training_loss": train, "hardware_event": event, "worker_norms": norms}
        if train > 100:
            yield {"event": "EXPERIMENT_FAILURE", "step": step, "reason": "training_loss > 100"}
            return
    yield {"event": "EXPERIMENT_SUCCESS", "step": end}


def generate(output, repetitions=1, seed=STUDY["seed"], probability=STUDY["injection_probability"]):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"{output} is not empty. Choose a new output directory.")
    output.mkdir(parents=True, exist_ok=True)
    total = 0
    for config in configurations(repetitions, seed, probability):
        path = output / (config["experiment_id"] + ".jsonl")
        content = "".join(json.dumps(e, allow_nan=False, separators=(",", ":")) + "\n"
                          for e in simulate(config))
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(content)
        total += 1
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--full", action="store_true", help="40 replicates per scenario")
    size.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("experiment_logs"))
    parser.add_argument("--seed", type=int, default=STUDY["seed"])
    parser.add_argument("--probability", type=float, default=STUDY["injection_probability"])
    args = parser.parse_args()
    try:
        count = generate(args.output, STUDY["repetitions"] if args.full else args.repetitions,
                         args.seed, args.probability)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {count} synthetic runs to {args.output}")


if __name__ == "__main__":
    main()
