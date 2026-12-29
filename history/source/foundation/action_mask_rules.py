"""Pre-decision action masks for synchronous 5-second traffic-signal control.

True = valid. Action 0 = keep, action 1 = request switch.
Green-phase look-ahead is intentional: at elapsed + D > max_green,
keep is masked out so the next sampled action is switch, rather than
letting the safety manager force a switch *inside* the interval.
At elapsed == max_green, switch is the only action and the phase manager
may label it forced_max_green; that is consistent with the sampled action.
"""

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
    # Look ahead to the NEXT decision tick. Equality is permitted:
    # a green interval can end exactly at max_green, when the following
    # decision must sample a compulsory switch.
    if elapsed + decision_interval > max_green + 1e-9:
        return np.array([False, True], dtype=np.bool_)
    return np.array([True, True], dtype=np.bool_)
