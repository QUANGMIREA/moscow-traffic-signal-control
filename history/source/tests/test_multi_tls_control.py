
from pathlib import Path
from collections import Counter
import csv
import gzip
import xml.etree.ElementTree as ET

import sumolib
import traci


ROOT = Path(__file__).resolve().parents[1]

NET = (
    ROOT / "2026-10-28-02-48-30"
    / "osm.net.xml.gz"
)

ROUTES = (
    ROOT / "03_SUMO_Network"
    / "validation"
    / "moscow_test_routes.rou.xml"
)

OUT = (
    ROOT / "04_Experiments"
    / "multi_agent_design"
)

OUT.mkdir(parents=True, exist_ok=True)

AGENTS = {
    "A2": "267758239",
    "A3": "267758240",
    "A4": "410985382",
}

PROGRAM = "rl_multi_smoke"
SIM_END = 420
DECISION_INTERVAL = 5

MIN_GREEN = 10
MAX_GREEN = 30

CONTROLLED_GREEN_PHASES = {0, 2}

# --------------------------------------------------
# 1. Build safe-order program definitions
# --------------------------------------------------

with gzip.open(NET, "rb") as file:
    root = ET.parse(file).getroot()

additional = ET.Element("additional")

definitions = {}

for agent, tls in AGENTS.items():
    original = next(
        (
            logic
            for logic in root.findall("tlLogic")
            if logic.get("id") == tls
            and logic.get("programID") == "0"
        ),
        None,
    )

    if original is None:
        raise RuntimeError(
            f"Original program not found: {tls}"
        )

    phases = list(original.findall("phase"))

    if len(phases) != 4:
        raise RuntimeError(
            f"{agent}: expected 4 phases"
        )

    states = [
        phase.get("state", "")
        for phase in phases
    ]

    if len(set(len(state) for state in states)) != 1:
        raise RuntimeError(
            f"{agent}: inconsistent state lengths"
        )

    expected = (
        ["GGGrrrr", "yyyrrrr", "rrrGGGG", "rrryyyy"]
        if agent in ("A2", "A3")
        else ["GGGrrrr", "Gyyrrrr", "GrrGGGg", "Grryyyy"]
    )

    if states != expected:
        raise RuntimeError(
            f"{agent}: unexpected states: {states}"
        )

    # Preserve original transition durations.
    transition_duration = {
        1: float(phases[1].get("duration")),
        3: float(phases[3].get("duration")),
    }

    definitions[agent] = {
        "tls": tls,
        "states": states,
        "transition_duration": transition_duration,
    }

    logic = ET.SubElement(
        additional,
        "tlLogic",
        {
            "id": tls,
            "type": "static",
            "programID": PROGRAM,
            "offset": original.get("offset", "0"),
        },
    )

    for index, original_phase in enumerate(phases):
        duration = (
            1000
            if index in CONTROLLED_GREEN_PHASES
            else float(original_phase.get("duration"))
        )

        ET.SubElement(
            logic,
            "phase",
            {
                "duration": str(duration),
                "state": states[index],
            },
        )

ADD_FILE = OUT / "multi_tls_smoke.add.xml"

ET.ElementTree(additional).write(
    ADD_FILE,
    encoding="utf-8",
    xml_declaration=True,
)

# --------------------------------------------------
# 2. Start SUMO and initialize controllers
# --------------------------------------------------

sumo = sumolib.checkBinary("sumo")

traci.start([
    sumo,
    "-n", str(NET),
    "-r", str(ROUTES),
    "--additional-files", str(ADD_FILE),
    "--scale", "4",
    "--seed", "123",
    "--begin", "0",
    "--end", str(SIM_END),
    "--step-length", "1",
    "--no-step-log", "true",
    "--log", str(OUT / "multi_tls_smoke.log"),
])

trackers = {}

event_rows = []
teleports = 0

try:
    for agent, definition in definitions.items():
        tls = definition["tls"]

        # Preserve the initial phase index rather
        # than forcing all TLS to start at phase 0.
        initial_phase = traci.trafficlight.getPhase(
            tls
        )

        traci.trafficlight.setProgram(
            tls, PROGRAM
        )
        traci.trafficlight.setPhase(
            tls, initial_phase
        )

        if traci.trafficlight.getProgram(tls) != PROGRAM:
            raise RuntimeError(
                f"{agent}: program not activated"
            )

        trackers[agent] = {
            "phase": initial_phase,
            "green_since": (
                0.0
                if initial_phase in CONTROLLED_GREEN_PHASES
                else None
            ),
            "transition_count": 0,
            "accepted_switches": 0,
            "forced_switches": 0,
            "transition_runs": [],
            "sample_count": 0,
            "first_run": True,
        }

    # --------------------------------------------------
    # 3. Simulate all TLS together
    # --------------------------------------------------

    for _ in range(SIM_END):
        now = traci.simulation.getTime()

        for agent, definition in definitions.items():
            tls = definition["tls"]
            tracker = trackers[agent]

            phase = traci.trafficlight.getPhase(tls)

            if phase != tracker["phase"]:
                raise RuntimeError(
                    f"{agent}: unexpected external phase change"
                )

            # Transition phases run automatically.
            if phase not in CONTROLLED_GREEN_PHASES:
                continue

            elapsed = now - tracker["green_since"]

            # First part: KEEP to test max green.
            # Second part: request SWITCH to test
            # the minimum green threshold.
            request_switch = (
                now >= 160
                and int(now) % DECISION_INTERVAL == 0
            )

            reason = None

            if elapsed >= MAX_GREEN:
                reason = "forced_max_green"

            elif request_switch and elapsed >= MIN_GREEN:
                reason = "accepted_switch"

            if reason is None:
                continue

            next_phase = (phase + 1) % 4

            traci.trafficlight.setPhase(
                tls, next_phase
            )

            if reason == "forced_max_green":
                tracker["forced_switches"] += 1
            else:
                tracker["accepted_switches"] += 1

            event_rows.append({
                "time": now,
                "agent": agent,
                "event": reason,
                "from_phase": phase,
                "to_phase": next_phase,
            })

        traci.simulationStep()

        now = traci.simulation.getTime()

        teleports += (
            traci.simulation.getStartingTeleportNumber()
        )

        for agent, definition in definitions.items():
            tls = definition["tls"]
            tracker = trackers[agent]

            phase = traci.trafficlight.getPhase(tls)
            old_phase = tracker["phase"]

            state = (
                traci.trafficlight
                .getRedYellowGreenState(tls)
            )

            if state != definition["states"][phase]:
                raise RuntimeError(
                    f"{agent} t={now}: wrong signal state"
                )

            if phase != old_phase:
                expected_next = (old_phase + 1) % 4

                if phase != expected_next:
                    raise RuntimeError(
                        f"{agent}: forbidden transition "
                        f"{old_phase}->{phase}"
                    )

                # Completed transition phase:
                # verify its observed duration.
                if (
                    old_phase in (1, 3)
                    and not tracker["first_run"]
                ):
                    expected_duration = (
                        definition["transition_duration"][
                            old_phase
                        ]
                    )

                    observed = tracker["sample_count"]

                    if abs(observed - expected_duration) > 0.01:
                        raise RuntimeError(
                            f"{agent}: phase {old_phase} "
                            f"lasted {observed}s; "
                            f"expected {expected_duration}s"
                        )

                    tracker["transition_runs"].append(
                        (old_phase, observed)
                    )

                tracker["transition_count"] += 1
                tracker["phase"] = phase
                tracker["sample_count"] = 1
                tracker["first_run"] = False

                if phase in CONTROLLED_GREEN_PHASES:
                    tracker["green_since"] = now
                else:
                    tracker["green_since"] = None

                event_rows.append({
                    "time": now,
                    "agent": agent,
                    "event": "observed_transition",
                    "from_phase": old_phase,
                    "to_phase": phase,
                })

            else:
                tracker["sample_count"] += 1

finally:
    traci.close()

# --------------------------------------------------
# 4. Report
# --------------------------------------------------

print("=" * 85)
print("MULTI TLS CONTROL SMOKE TEST")
print("=" * 85)

for agent, tracker in trackers.items():
    print(
        f"{agent} | "
        f"transitions={tracker['transition_count']} | "
        f"agent_switch={tracker['accepted_switches']} | "
        f"forced={tracker['forced_switches']} | "
        f"transition_runs={len(tracker['transition_runs'])}"
    )

    assert tracker["accepted_switches"] > 0, (
        f"{agent}: no accepted switches"
    )
    assert tracker["forced_switches"] > 0, (
        f"{agent}: max green never tested"
    )
    assert tracker["transition_runs"], (
        f"{agent}: no complete transition runs"
    )

print("Teleport starts:", teleports)

EVENT_FILE = OUT / "multi_tls_events.csv"

with EVENT_FILE.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(event_rows[0])
    )
    writer.writeheader()
    writer.writerows(event_rows)

print("\nPASS: three TLS controlled in one SUMO run")
print("PASS: phase order preserved for each TLS")
print("PASS: transition durations preserved")
print("PASS: min/max green control exercised")
print("\nSaved:", EVENT_FILE)
print("MULTI TLS TEST COMPLETED")
