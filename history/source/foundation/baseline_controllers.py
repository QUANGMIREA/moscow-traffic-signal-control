"""Step 5.19: fixed-time and signed *phase* pressure heuristic for the Moscow TLS pilot.

Both policies select ONLY actions permitted by MoscowTLSParallelEnv.action_masks().
They share exactly the same 0->1->2->3 phase manager, 4/5 s transition phases,
min_green=10, max_green=30 and 5 s decision ticks as MaskablePPO.

The MP policy is an AUDITABLE, unit-weight, lane-density signed-phase pressure
PROXY, not a saturation-flow/turning-ratio-calibrated theoretical Max-Pressure.
It is distinct from the absolute aggregate pressure penalty used in PPO-QP.
"""

from collections import defaultdict
from pathlib import Path
import csv
import math

import traci

AGENTS = ("A2", "A3", "A4")
GREEN_PHASES = (0, 2)


def _valid_actions(env, agent):
    mask = env.action_masks(agent)
    if mask.shape != (2,) or not mask.any():
        raise RuntimeError(f"Invalid action mask for {agent}: {mask}")
    return bool(mask[0]), bool(mask[1])


class FixedTime:
    """Pure clock-based phase split, with safety action mask taking priority."""

    def __init__(self, green0=20, green2=20):
        if green0 not in (10, 15, 20, 25, 30) or green2 not in (10, 15, 20, 25, 30):
            raise ValueError("FT green times must be multiples of 5 in [10,30]")
        self.green0 = int(green0)
        self.green2 = int(green2)

    def action(self, env, agent):
        keep, switch = _valid_actions(env, agent)
        if not switch:
            return 0
        if not keep:
            return 1
        phase = env.tracker[agent]["phase"]
        if phase not in GREEN_PHASES:
            raise RuntimeError(f"Unexpected free-choice transition: {agent}, {phase}")
        since = env.tracker[agent]["green_since"]
        elapsed = float(traci.simulation.getTime() - since)
        target = self.green0 if phase == 0 else self.green2
        return int(elapsed >= target - 1e-9)


class SignedPhasePressure:
    """Select higher signed phase pressure, subject to the same masks.

    Score(phase)= sum_{unique (in,out) with green in phase}
                     [n(in)/C(in) - n(out)/C(out)].

    - n counts ALL vehicles on a lane (not just halted vehicles).
    - C=max(1, lane length / 7.5m), the SAME provisional normalization as
      the study's pilot pressure profiler (not a saturation flow).
    - Green 'G' and permissive green 'g' both count as served links, unit weights.
    - A4 common always-green link occurs in both phase sums; the shared term
      cancels when comparing phases because we do NOT divide by movement count.
    - An optional hysteresis threshold suppresses marginal phase changes.
    """

    def __init__(self, movement_csv, hysteresis=0.0):
        self.path = Path(movement_csv)
        self.hysteresis = float(hysteresis)
        if not math.isfinite(self.hysteresis) or self.hysteresis < 0:
            raise ValueError("hysteresis must be finite and >=0")
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        raw = defaultdict(set)
        with self.path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                agent = row["agent"].strip()
                if agent not in AGENTS:
                    continue
                phase = int(row["phase"])
                if phase not in GREEN_PHASES:
                    continue  # transitions are not selectable steady-green phases
                if row["signal"] not in ("G", "g"):
                    continue
                source = row["incoming_lane"].strip()
                target = row["outgoing_lane"].strip()
                if not source or not target:
                    raise ValueError(f"Empty movement: {row}")
                raw[(agent, phase)].add((source, target))
        self.movements = {}
        self.lanes = {}
        for agent in AGENTS:
            for phase in GREEN_PHASES:
                pairs = tuple(sorted(raw[(agent, phase)]))
                expected = (3 if phase == 0 else 4) if agent != "A4" else (3 if phase == 0 else 5)
                if len(pairs) != expected:
                    raise RuntimeError(
                        f"{agent}, phase {phase}: {len(pairs)} movement links, expected {expected}"
                    )
                self.movements[(agent, phase)] = pairs
            self.lanes[agent] = tuple(sorted({
                lane for phase in GREEN_PHASES
                for pair in self.movements[(agent, phase)]
                for lane in pair
            }))
        self.capacities = None

    def initialize(self, env):
        """Run AFTER env.reset() to validate lane IDs and precompute proxy C."""
        lanes = sorted({lane for values in self.lanes.values() for lane in values})
        available = set(traci.lane.getIDList())
        missing = set(lanes) - available
        if missing:
            raise RuntimeError(f"Missing lanes for MP: {sorted(missing)}")
        self.capacities = {
            lane: max(1.0, float(traci.lane.getLength(lane)) / 7.5)
            for lane in lanes
        }
        return self

    def scores(self, agent):
        if self.capacities is None:
            raise RuntimeError("Call controller.initialize(env) AFTER env.reset()")
        counts = {
            lane: float(traci.lane.getLastStepVehicleNumber(lane))
            for lane in self.lanes[agent]
        }
        return {
            phase: sum(
                counts[source] / self.capacities[source]
                - counts[target] / self.capacities[target]
                for source, target in self.movements[(agent, phase)]
            )
            for phase in GREEN_PHASES
        }

    def action(self, env, agent):
        keep, switch = _valid_actions(env, agent)
        if not switch:
            return 0
        if not keep:
            return 1
        current = env.tracker[agent]["phase"]
        if current not in GREEN_PHASES:
            raise RuntimeError(f"Unexpected free-choice transition: {agent}, {current}")
        other = 2 if current == 0 else 0
        value = self.scores(agent)
        # Current phase is preferred in ties to avoid gratuitous transitions.
        return int(value[other] > value[current] + self.hysteresis)
