"""Legal actions at each decision time."""

import math

import numpy as np


def mask_for_phase(phase, green_elapsed, min_green, max_green, decision_interval):
    if not (0 < min_green < max_green):
        raise ValueError("Require 0 < min_green < max_green")
    if not (0 < decision_interval <= max_green - min_green):
        raise ValueError("Decision interval must be positive and <= green range")
    if phase in (1, 3):
        return np.array([True, False], dtype=np.bool_)
    if phase not in (0, 2):
        raise ValueError(f"Unexpected phase: {phase}")
    if green_elapsed is None or not math.isfinite(float(green_elapsed)):
        raise ValueError("A green phase needs a finite elapsed time")
    elapsed = float(green_elapsed)
    if elapsed < -1e-6:
        raise ValueError("Negative green elapsed time")
    if elapsed < min_green - 1e-9:
        return np.array([True, False], dtype=np.bool_)

    if elapsed + decision_interval > max_green + 1e-9:
        return np.array([False, True], dtype=np.bool_)
    return np.array([True, True], dtype=np.bool_)
