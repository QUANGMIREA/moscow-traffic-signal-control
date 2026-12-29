from __future__ import annotations

import csv
from pathlib import Path

EXPECTED_AGENTS = ("A2", "A3", "A4")
MOVEMENTS_PER_AGENT = 7
DOWNSTREAM_DIM = 4
BLOCKED_OCCUPANCY_FRACTION = 0.80


def load_movement_topology(path: Path) -> dict[str, tuple[str, ...]]:
    """Read audited 7 movements/agent and return sorted unique outgoing lane IDs."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing frozen movement topology: {path}")
    movements: dict[str, set[tuple[str, str]]] = {a: set() for a in EXPECTED_AGENTS}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        needed = {"agent", "incoming_lane", "outgoing_lane"}
        if not reader.fieldnames or not needed.issubset(reader.fieldnames):
            raise ValueError(f"Movement CSV lacks required columns {needed}: {path}")
        for row in reader:
            agent = row["agent"].strip()
            if agent not in movements:
                continue
            upstream = row["incoming_lane"].strip()
            downstream = row["outgoing_lane"].strip()
            if not upstream or not downstream:
                raise ValueError(f"Empty incoming/outgoing lane in {path}")
            movements[agent].add((upstream, downstream))
    result = {}
    for agent, pairs in movements.items():
        if len(pairs) != MOVEMENTS_PER_AGENT:
            raise ValueError(
                f"{agent}: expected {MOVEMENTS_PER_AGENT} unique movements, got {len(pairs)}"
            )
        downstream = tuple(sorted({dst for _, dst in pairs}))
        if not downstream:
            raise ValueError(f"{agent}: no downstream lanes")
        result[agent] = downstream
    return result
