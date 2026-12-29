
from pathlib import Path
from collections import Counter
import csv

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
    / "tls_control_smoke_test"
)

ADD_FILE = OUT / "pilot_tls.add.xml"
TRACE_FILE = OUT / "tls_timing_trace.csv"

TLS = "267758239"
PROGRAM = "rl_pilot_static"

EXPECTED = [
    "GGGrrrr",
    "yyyrrrr",
    "rrrGGGG",
    "rrryyyy",
]

GREEN_TIME = 20
END = 150

for path in (NET, ROUTES, ADD_FILE):
    if not path.exists():
        raise FileNotFoundError(path)

sumo = sumolib.checkBinary("sumo")

traci.start([
    sumo,
    "-n", str(NET),
    "-r", str(ROUTES),
    "--additional-files", str(ADD_FILE),
    "--scale", "2",
    "--seed", "123",
    "--end", str(END),
    "--no-step-log", "true",
])

rows = []

try:
    traci.trafficlight.setProgram(TLS, PROGRAM)
    traci.trafficlight.setPhase(TLS, 0)

    if traci.trafficlight.getProgram(TLS) != PROGRAM:
        raise RuntimeError("Incorrect TLS program")

    green_start = 0.0
    last_phase = 0

    for _ in range(END):
        # Apply control before advancing SUMO.
        now = traci.simulation.getTime()
        current = traci.trafficlight.getPhase(TLS)

        if (
            current in (0, 2)
            and now - green_start >= GREEN_TIME
        ):
            traci.trafficlight.setPhase(
                TLS, current + 1
            )

        traci.simulationStep()

        now = traci.simulation.getTime()
        phase = traci.trafficlight.getPhase(TLS)
        state = traci.trafficlight.getRedYellowGreenState(
            TLS
        )
        next_switch = traci.trafficlight.getNextSwitch(
            TLS
        )

        if state != EXPECTED[phase]:
            raise RuntimeError(
                f"Unexpected state at t={now}: "
                f"phase={phase}, state={state}"
            )

        if phase != last_phase:
            allowed = {
                (0, 1), (1, 2),
                (2, 3), (3, 0)
            }

            if (last_phase, phase) not in allowed:
                raise RuntimeError(
                    f"Forbidden transition "
                    f"{last_phase}->{phase}"
                )

            print(
                f"t={now:.0f}: "
                f"{last_phase} -> {phase}, "
                f"nextSwitch={next_switch:.0f}"
            )

            if phase in (0, 2):
                green_start = now

        last_phase = phase

        rows.append({
            "time": now,
            "phase": phase,
            "state": state,
            "next_switch": next_switch,
        })

finally:
    traci.close()

OUT.mkdir(parents=True, exist_ok=True)

with TRACE_FILE.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )
    writer.writeheader()
    writer.writerows(rows)

# Count consecutive sampled seconds in yellow.
yellow_runs = []
active_yellow = None
count = 0

for row in rows:
    phase = row["phase"]

    if phase in (1, 3):
        if active_yellow == phase:
            count += 1
        else:
            if active_yellow is not None:
                yellow_runs.append(
                    (active_yellow, count)
                )
            active_yellow = phase
            count = 1
    else:
        if active_yellow is not None:
            yellow_runs.append(
                (active_yellow, count)
            )
            active_yellow = None
            count = 0

# Exclude an incomplete final yellow segment.
if active_yellow is not None:
    print("Last yellow segment is truncated.")

print("\n" + "=" * 65)
print("TLS TIMING AUDIT")
print("=" * 65)

print("Yellow runs (phase, observed steps):")
for phase, steps in yellow_runs:
    print(f"  Phase {phase}: {steps} steps")

durations = Counter(
    steps for _, steps in yellow_runs
)

print("Yellow duration distribution:", dict(durations))

if yellow_runs and all(
    steps == 4 for _, steps in yellow_runs
):
    print("PASS: All complete yellow runs lasted 4 sampled steps.")
else:
    print("REVIEW: Yellow duration differs from 4 steps.")

print("Saved:", TRACE_FILE)
print("TIMING AUDIT COMPLETED")
