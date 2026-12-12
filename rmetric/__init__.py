"""R-Metric training monitors. Framework integrations load only on request."""
from .core import ReliabilityMonitor
from .live import TrainingMonitor

__all__ = ["ReliabilityMonitor", "TrainingMonitor"]


def __getattr__(name):
    if name == "ReliabilityCallback":
        from .trainer import ReliabilityCallback
        return ReliabilityCallback
    raise AttributeError(name)
