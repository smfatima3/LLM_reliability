"""Compare detectors on event logs. Optional ML models fit on separate controls."""
import argparse
import json
from pathlib import Path

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main_scripts.evaluation import compare, evaluate, load_runs, summarize


def learned_scores(controls, runs):
    """Fit once, on control prefixes only. Never refit on evaluated observations."""
    import numpy as np
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    import torch
    from torch import nn

    if not controls or any(r["injection"] is not None or r["failure"] is not None for r in controls):
        raise ValueError("training logs must be completed fault-free controls")
    def identities(group):
        return {r["config"].get("seed", r["run_id"]) for r in group}

    if identities(controls) & identities(runs):
        raise ValueError("training and evaluation seeds overlap")
    torch.manual_seed(193)
    torch.set_num_threads(1)
    signals = ("lambda", "sigma_sq", "delta_l")

    def raw(run):
        return np.asarray([[m[k] for k in signals] for m in run["samples"]], dtype=np.float64)

    def windows(x, length):
        return np.stack([x[i-length:i] for i in range(length, len(x))])

    def array(run):
        return scaler.transform(raw(run)).astype("float32")

    if any(len(r["samples"]) <= 10 for r in controls + runs):
        raise ValueError("each sequence needs at least 11 observations")
    scaler = StandardScaler().fit(np.concatenate([raw(r) for r in controls]))
    forest = IsolationForest(random_state=193, contamination=.05).fit(
        [[m["validation_loss"]] for r in controls for m in r["samples"]])
    # Pool windows, never crossing a run boundary.
    x = np.concatenate([windows(array(r), 10) for r in controls])
    y = np.concatenate([array(r)[10:] for r in controls])
    lstm = nn.LSTM(3, 16, batch_first=True)
    readout = nn.Linear(16, 3)
    optimizer = torch.optim.Adam([*lstm.parameters(), *readout.parameters()], lr=.01)

    def predict(a):
        return readout(lstm(torch.from_numpy(a))[0][:, -1])

    for _ in range(12):
        optimizer.zero_grad()
        nn.functional.mse_loss(predict(x), torch.from_numpy(y)).backward()
        optimizer.step()

    def residuals(a, b):
        with torch.no_grad():
            return np.linalg.norm(predict(a).numpy() - b, axis=1)

    limit = np.quantile(residuals(x, y), .95)
    # VAR(3) with intercept, least squares, and a pooled residual cutoff.
    def design(a):
        w = windows(a, 3).reshape(-1, 9)
        return np.column_stack((np.ones(len(w)), w))

    vx = np.concatenate([design(array(r)) for r in controls])
    vy = np.concatenate([array(r)[3:] for r in controls])
    coef = np.linalg.lstsq(vx, vy, rcond=None)[0]
    err = np.linalg.norm(vx @ coef - vy, axis=1)
    cutoff = err.mean() + 2.5 * err.std()
    results = {name: [] for name in ("isolation_forest", "lstm", "var3")}
    for run in runs:
        samples = run["samples"]
        a = array(run)
        flags = {
            "isolation_forest": forest.predict([[s["validation_loss"]] for s in samples]) < 0,
            "lstm": np.r_[np.zeros(10), residuals(windows(a, 10), a[10:]) > limit],
            "var3": np.r_[np.zeros(3), np.linalg.norm(design(a) @ coef - a[3:], axis=1) > cutoff],
        }
        for name, active in flags.items():
            scored = [dict(s, r_metric=float(flag)) for s, flag in zip(samples, active)]
            results[name].append(evaluate(dict(run, samples=scored), threshold=.5))
    return {name: summarize(rows) for name, rows in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--train-controls", type=Path, help="separate synthetic controls for ML baselines")
    args = parser.parse_args()
    runs = load_runs(args.logs)
    report = compare(runs)
    if args.train_controls:
        report.update(learned_scores(load_runs(args.train_controls), runs))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
