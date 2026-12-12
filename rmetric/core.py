"""Streaming implementation of Eqs. 1–5 and Algorithms 1–2."""
import json
from pathlib import Path
from collections import deque
from math import exp, isfinite
from statistics import fmean, pvariance

SETTINGS = json.loads(Path(__file__).with_name("hyperparameters.json").read_bytes())
PARAMS = SETTINGS["r_metric"]
WEIGHTS = tuple(PARAMS["weights"])
THRESHOLD = PARAMS["threshold"]
WARMUP = PARAMS["warmup_steps"]


class Normalizer:
    """Percentile against previous evaluations, EMA, then sigmoid."""

    def __init__(self):
        self.history = deque(maxlen=PARAMS["history"])
        self.smooth = 0.0

    def update(self, value):
        if not isfinite(value):
            raise ValueError("non-finite signal")
        rank = sum(x <= value for x in self.history) / len(self.history) if self.history else 0.0
        self.history.append(value)
        alpha = PARAMS["alpha"]
        self.smooth = alpha * rank + (1 - alpha) * self.smooth
        return 1 / (1 + exp(-4 * (self.smooth - 0.5)))


class ReliabilityMonitor:
    """One instance per run. Times are seconds on one monotonic clock."""

    def __init__(self, threshold=THRESHOLD, warmup=WARMUP, window_seconds=PARAMS["event_window_seconds"]):
        if not (isfinite(window_seconds) and window_seconds > 0 and
                isfinite(threshold) and threshold >= 0 and isinstance(warmup, int) and warmup >= 0):
            raise ValueError("invalid threshold, warmup or event window")
        self.threshold, self.warmup = threshold, warmup
        self.window_seconds = window_seconds
        self.events = deque()
        self.losses = deque(maxlen=PARAMS["loss_window"])
        self.normalizers = [Normalizer() for _ in WEIGHTS]
        self.step = -1
        self.now = 0.0

    def log_hardware_event(self, seconds):
        if not isfinite(seconds) or seconds < self.now:
            raise ValueError("hardware timestamps must be chronological")
        self.now = seconds
        self.events.append(seconds)

    def update(self, step, seconds, worker_norms, validation_loss):
        """Score a complete observation using the paper's inclusive percentile ranks."""
        return self._update(step, seconds, worker_norms, validation_loss, live=False)

    def _update(self, step, seconds, worker_norms, validation_loss, *, live):
        if not isinstance(step, int) or step <= self.step or not isfinite(seconds) or seconds < self.now:
            raise ValueError("steps must increase and time cannot go backwards")
        norms = [float(n) for n in worker_norms]
        if (not live and not norms) or any(not isfinite(x) or x < 0 for x in norms):
            raise ValueError("expected finite, non-negative worker gradient norms")
        if not isfinite(validation_loss):
            raise ValueError("non-finite validation loss")
        variance = pvariance(norms) if not live or len(norms) >= 2 else None
        drift = abs(validation_loss - fmean(self.losses)) if self.losses else 0.0
        while self.events and self.events[0] < seconds - self.window_seconds:
            self.events.popleft()
        rate = len(self.events) * 3600 / self.window_seconds
        raw = (rate, variance, drift)
        normalized = []
        for normalizer, value in zip(self.normalizers, raw):
            # Live training may not supply a worker population. Do not turn
            # absent measurements into observations or score ties at zero.
            if value is None:
                normalized.append(0.0)
                continue
            transformed = normalizer.update(value)
            normalized.append(0.0 if live and value == 0 else transformed)
        score = sum(w * x for w, x in zip(WEIGHTS, normalized))
        self.step, self.now = step, seconds
        self.losses.append(validation_loss)
        return {
            "step": step, "validation_loss": validation_loss, "grad_norm": max(norms, default=None),
            "lambda": rate, "sigma_sq": variance, "delta_l": drift,
            "lambda_norm": normalized[0], "sigma_sq_norm": normalized[1],
            "delta_l_norm": normalized[2], "r_metric": score,
            "alert": step > self.warmup and score > self.threshold,
        }
