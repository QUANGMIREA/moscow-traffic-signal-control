"""V2 downstream-observation pure logic. No SUMO / SB3 dependencies.

Features: [mean occupancy fraction, max occupancy fraction,
           mean halted / lane capacity, share of lanes >=80% occupancy].
All statistics are over UNIQUE immediate outgoing lanes of the agent's
seven audited legal movements. No forecast, downstream reward, or test data.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

EXPECTED_AGENTS = ('A2', 'A3', 'A4')
MOVEMENTS_PER_AGENT = 7
DOWNSTREAM_DIM = 4
BLOCKED_OCCUPANCY_FRACTION = 0.80


def load_movement_topology(path: Path) -> dict[str, tuple[str, ...]]:
    """Read audited 7 movements/agent and return sorted unique outgoing lane IDs."""
    if not Path(path).is_file():
        raise FileNotFoundError(f'Missing frozen movement topology: {path}')
    movements: dict[str, set[tuple[str, str]]] = {a: set() for a in EXPECTED_AGENTS}
    with Path(path).open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        needed = {'agent', 'incoming_lane', 'outgoing_lane'}
        if not reader.fieldnames or not needed.issubset(reader.fieldnames):
            raise ValueError(f'Movement CSV lacks required columns {needed}: {path}')
        for row in reader:
            agent = row['agent'].strip()
            if agent not in movements:
                continue
            upstream = row['incoming_lane'].strip()
            downstream = row['outgoing_lane'].strip()
            if not upstream or not downstream:
                raise ValueError(f'Empty incoming/outgoing lane in {path}')
            movements[agent].add((upstream, downstream))
    result = {}
    for agent, pairs in movements.items():
        if len(pairs) != MOVEMENTS_PER_AGENT:
            raise ValueError(f'{agent}: expected {MOVEMENTS_PER_AGENT} unique movements, got {len(pairs)}')
        downstream = tuple(sorted({dst for _, dst in pairs}))
        if not downstream:
            raise ValueError(f'{agent}: no downstream lanes')
        result[agent] = downstream
    return result


def compute_downstream_features(
    lanes: tuple[str, ...],
    occupancy_percent: dict[str, float],
    halted_counts: dict[str, float],
    capacity: dict[str, float],
    blocked_threshold: float = BLOCKED_OCCUPANCY_FRACTION,
) -> tuple[float, float, float, float]:
    """Compute four fixed local-downstream features from TraCI lane measurements."""
    if not lanes or len(lanes) != len(set(lanes)):
        raise ValueError('Expected nonempty unique downstream lane IDs')
    if not 0 < blocked_threshold <= 1:
        raise ValueError('Invalid downstream blocked threshold')
    occupancy_fractions = []
    normalized_halting = []
    for lane in lanes:
        pct = float(occupancy_percent[lane])
        halted = float(halted_counts[lane])
        cap = float(capacity[lane])
        if not (math.isfinite(pct) and pct >= 0):
            raise ValueError(f'{lane}: invalid occupancy percent: {pct}')
        if not (math.isfinite(halted) and halted >= 0):
            raise ValueError(f'{lane}: invalid halted count: {halted}')
        if not (math.isfinite(cap) and cap >= 1):
            raise ValueError(f'{lane}: invalid capacity: {cap}')
        occupancy_fractions.append(min(pct / 100.0, 1.0))  # Saturate SUMO >100% estimates
        normalized_halting.append(halted / cap)
    n = len(lanes)
    return (
        sum(occupancy_fractions) / n,
        max(occupancy_fractions),
        sum(normalized_halting) / n,
        sum(value >= blocked_threshold for value in occupancy_fractions) / n,
    )
