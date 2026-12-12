"""Optional Hugging Face Trainer integration."""
import logging

try:
    from transformers import TrainerCallback
except ModuleNotFoundError as exc:
    if exc.name != "transformers":
        raise
    raise ImportError("Install the rmetric-llm[trainer] extra to use ReliabilityCallback.") from exc

from .core import THRESHOLD, WARMUP
from .live import TrainingMonitor

logger = logging.getLogger("rmetric")


class ReliabilityCallback(TrainerCallback):
    """Observe evaluations on global rank zero, without changing Trainer control.

    worker_norms_fn(step) may read existing local telemetry for that exact
    optimizer step. It must not initiate a distributed collective.
    """

    def __init__(self, threshold=THRESHOLD, *, warmup=WARMUP, on_alert=None, log_path=None,
                 loss_key="eval_loss", worker_norms_fn=None):
        self._options = dict(threshold=threshold, warmup=warmup, on_alert=on_alert, log_path=log_path)
        if worker_norms_fn is not None and not callable(worker_norms_fn):
            raise TypeError("worker_norms_fn must be callable")
        self.loss_key = loss_key
        self.worker_norms_fn = worker_norms_fn
        self._reset()

    def _reset(self):
        self.monitor = TrainingMonitor(**self._options)
        self._logged_norm = None
        self._missing_loss = False

    @property
    def last_sample(self):
        return self.monitor.last_sample

    def log_hardware_event(self):
        """Record an external hardware event on the reporting process."""
        self.monitor.log_hardware_event()

    def on_train_begin(self, args, state, control, **kwargs):
        self._reset()
        strategy = getattr(args, "eval_strategy", None)
        if state.is_world_process_zero and getattr(strategy, "value", strategy) == "no":
            logger.warning("R-Metric needs evaluations. Set eval_strategy='steps' or 'epoch' "
                           "and supply an eval_dataset.")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs and logs.get("grad_norm") is not None:
            # A single Trainer norm is useful for diagnostics, never worker variance.
            self._logged_norm = (state.global_step, logs["grad_norm"])

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not state.is_world_process_zero:
            return
        step = state.global_step
        if self.last_sample is not None and step <= self.last_sample["step"]:
            return
        if metrics is None or metrics.get(self.loss_key) is None:
            if not self._missing_loss:
                logger.warning("R-Metric skipped an evaluation without %s. Check loss_key.", self.loss_key)
                self._missing_loss = True
            return
        norms = None
        if self.worker_norms_fn is not None:
            try:
                values = self.worker_norms_fn(step)
                if values is not None:
                    measured = [float(x) for x in values]
                    if any(x < 0 for x in measured):
                        raise ValueError("a gradient norm cannot be negative")
                    norms = measured
            except Exception:
                logger.exception("R-Metric could not read worker norms at step %d", step)
        elif self._logged_norm is not None and self._logged_norm[0] == step:
            norms = [self._logged_norm[1]]
        try:
            self.monitor.observe(step, metrics[self.loss_key], worker_norms=norms)
        except (TypeError, ValueError, ArithmeticError):
            logger.exception("R-Metric skipped invalid evaluation data at step %d", step)
