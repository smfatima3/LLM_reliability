"""Training-time alerts and optional scalar JSONL logging."""
import json
import logging
import math
from pathlib import Path
from time import monotonic

from .core import THRESHOLD, WARMUP, ReliabilityMonitor

logger = logging.getLogger("rmetric")


class TrainingMonitor:
    """Use one instance per run. Call observe at each held-out evaluation.

    Times use one monotonic clock. Missing worker variance and zero-valued
    signals contribute zero in live mode. The other weights are unchanged.
    """

    def __init__(self, threshold=THRESHOLD, *, warmup=WARMUP, on_alert=None, log_path=None):
        self._score = ReliabilityMonitor(threshold=threshold, warmup=warmup)
        if on_alert is not None and not callable(on_alert):
            raise TypeError("on_alert must be callable")
        self.on_alert = on_alert
        self.log_path = None if log_path is None else Path(log_path)
        self.last_sample = None
        self._start = monotonic()

    @property
    def threshold(self):
        return self._score.threshold

    def log_hardware_event(self):
        """Record one observed error or timeout at the current time."""
        self._score.log_hardware_event(monotonic() - self._start)

    def observe(self, step, validation_loss, *, worker_norms=None):
        """Return one snapshot. Supply distinct same-step norms before synchronization."""
        previous = self.last_sample
        if type(step) is not int or step < 0 or (previous is not None and step <= previous["step"]):
            raise ValueError("step must be a non-negative, strictly increasing integer")
        loss = float(validation_loss)
        norms = [] if worker_norms is None else [float(n) for n in worker_norms]
        if any(n < 0 and math.isfinite(n) for n in norms):
            raise ValueError("gradient norms must be non-negative")
        seconds = monotonic() - self._start
        reason = None
        if not math.isfinite(loss) or not all(map(math.isfinite, norms)):
            # Never serialize NaN, poison later history, or silently miss a divergence.
            reason = "nonfinite_loss" if not math.isfinite(loss) else "nonfinite_gradient"
            sample = dict(step=step, validation_loss=loss if math.isfinite(loss) else None,
                          grad_norm=None, sigma_sq=None, delta_l=None, r_metric=None, alert=True)
            sample["lambda"] = None
            for key in ("lambda_norm", "sigma_sq_norm", "delta_l_norm"):
                sample[key] = None
        else:
            sample = self._score._update(step, seconds, norms, loss, live=True)
            if sample["alert"]:
                reason = "threshold"
        crossing = reason is not None and (previous is None or previous["reason"] != reason)
        sample.update(seconds=seconds, threshold=self.threshold, reason=reason,
                      new_alert=crossing, norm_count=len(norms))
        self.last_sample = dict(sample)
        if self.log_path is not None:
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf8", newline="\n") as stream:
                    stream.write(json.dumps(sample, allow_nan=False) + "\n")
            except OSError:
                logger.exception("R-Metric could not write %s. Disabling file logging.", self.log_path)
                self.log_path = None
        if crossing:
            logger.warning("R-Metric warning at step %d (%s, score=%s, threshold=%s)",
                           step, reason, sample["r_metric"], self.threshold)
            if self.on_alert is not None:
                try:
                    self.on_alert(dict(sample))
                except Exception:
                    logger.exception("R-Metric alert handler failed at step %d", step)
        return sample
