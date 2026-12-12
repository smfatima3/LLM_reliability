"""Compatibility imports for the original research scripts."""
if not __package__:
    # Support running a script directly from a checkout without installing it.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rmetric.core import (SETTINGS, PARAMS, WEIGHTS, THRESHOLD, WARMUP,
                          Normalizer, ReliabilityMonitor)

__all__ = ["SETTINGS", "PARAMS", "WEIGHTS", "THRESHOLD", "WARMUP", "Normalizer", "ReliabilityMonitor"]
