"""Create an offline figure from the observed steps in a saved case study."""
import argparse
import json
from pathlib import Path

if __package__:
    from .metric import THRESHOLD
else:
    from metric import THRESHOLD


def create_case_study_visualizations(output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(output_path)
    run = json.loads((folder / "results.json").read_bytes())
    samples = run["metrics"]
    if not samples:
        raise ValueError("no recorded evaluations")
    steps = [s["step"] for s in samples]
    cfg = run["config"]
    fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(10, 7), sharex=True,
                                             layout="constrained")
    top.set_title(cfg["model_name"] + "   /   Training trace", loc="left")
    for ax, fields in ((top, ("train_loss", "validation_loss")),
                       (middle, ("lambda_norm", "sigma_sq_norm", "delta_l_norm")),
                       (bottom, ("r_metric",))):
        for key, color in zip(fields, ("#216456", "#D14D30", "#5B53B1")):
            if all(key in row for row in samples):
                ax.plot(steps, [r[key] for r in samples], label=key, color=color, lw=2)
        if run.get("injection_step") is not None:
            ax.axvline(run["injection_step"], color="#986322", ls=":", label="Injection")
        if run.get("failure_step") is not None:
            ax.axvline(run["failure_step"], color="#BD3434", ls="--", label="Failure")
        ax.grid(alpha=.15)
        ax.spines[["top", "right"]].set_visible(False)
    bottom.axhline(cfg.get("r_metric_alert_threshold", THRESHOLD), color="#555",
                   ls="--", label="Threshold")
    bottom.set_xlabel("Optimizer step")
    for ax in (top, middle, bottom):
        ax.legend(fontsize=8, ncols=3)
    path = folder / "training_trace.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(create_case_study_visualizations(parser.parse_args().directory))
