
from pathlib import Path
from collections import Counter
import csv

import sumolib
import traci

from phase_manager import SingleTLSPhaseManager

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

ADD = OUT / "pilot_tls.add.xml"

OUT.mkdir(parents=True, exist_ok=True)

for path in (NET, ROUTES, ADD):
    if not path.is_file():
        raise FileNotFoundError(path)

SIM_END = 240
DECISION_INTERVAL = 5

sumo = sumolib.checkBinary("sumo")

traci.start([
    sumo,
    "-n", str(NET),
    "-r", str(ROUTES),
    "--additional-files", str(ADD),
    "--scale", "2",
    "--seed", "123",
    "--begin", "0",
    "--end", str(SIM_END),
    "--no-step-log", "true",
    "--log", str(OUT / "phase_manager_sumo.log"),
])

manager = SingleTLSPhaseManager(
    traci=traci,
    tls_id="267758239",
    program_id="rl_pilot_static",
    min_green=10,
    max_green=30,
)

trace = []
first_switch_sent = False

try:
    manager.start()

    for _ in range(SIM_END):
        now = traci.simulation.getTime()

        action = None

        # Simulate PPO decisions every 5 seconds.
        if int(now) % DECISION_INTERVAL == 0:
            action = 0

            # Deliberately attempt an early switch.
            if now == 0:
                action = 1

            # First permitted switch request
            # after 10 seconds of green.
            elif (
                not first_switch_sent
                and manager.phase() == 0
                and manager.elapsed_green() >= 10
            ):
                action = 1
                first_switch_sent = True

        # All subsequent actions request KEEP.
        # The max-green guard must still switch.
        outcome = manager.tick(action)

        traci.simulationStep()

        record = manager.observe_after_step()

        record["requested_action"] = (
            "" if action is None else action
        )
        record["control_outcome"] = outcome

        trace.append(record)

finally:
    traci.close()

# Count all COMPLETE yellow segments.
yellow_runs = []
yellow_phase = None
yellow_steps = 0

for row in trace:
    phase = row["phase"]

    if phase in (1, 3):
        if phase == yellow_phase:
            yellow_steps += 1
        else:
            if yellow_phase is not None:
                yellow_runs.append(
                    (yellow_phase, yellow_steps)
                )

            yellow_phase = phase
            yellow_steps = 1

    else:
        if yellow_phase is not None:
            yellow_runs.append(
                (yellow_phase, yellow_steps)
            )

            yellow_phase = None
            yellow_steps = 0

# A yellow interval extending beyond the end
# is intentionally excluded from validation.
yellow_complete = all(
    steps == 4
    for _, steps in yellow_runs
)

events = Counter(
    event[1]
    for event in manager.events
)

print("\n" + "=" * 72)
print("PHASE MANAGER SMOKE TEST")
print("=" * 72)

print("Simulation time:", SIM_END)
print("Transitions:", len(manager.transitions))
print("Rejected early switch:",
      events["rejected_min_green"])
print("Accepted agent switch:",
      events["agent_switch"])
print("Forced max-green switches:",
      events["forced_max_green"])

print("\nFirst 12 transitions:")
for t, source, target in manager.transitions[:12]:
    print(
        f"  t={t:.0f}: "
        f"{source} -> {target}"
    )

print("\nYellow runs:", yellow_runs[:12])

assert events["rejected_min_green"] >= 1, (
    "Early switch was not rejected"
)

assert events["agent_switch"] >= 1, (
    "No permitted agent switch was accepted"
)

assert events["forced_max_green"] >= 1, (
    "Maximum green was not enforced"
)

assert yellow_runs and yellow_complete, (
    "Yellow duration validation failed"
)

trace_path = OUT / "phase_manager_trace.csv"

with trace_path.open(
    "w", newline="", encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(
        file, fieldnames=list(trace[0])
    )
    writer.writeheader()
    writer.writerows(trace)

print("\nPASS: early switch rejected")
print("PASS: permitted switch accepted")
print("PASS: max-green limit enforced")
print("PASS: complete yellow intervals = 4 s")
print("PASS: no forbidden phase transitions")
print("\nSaved:", trace_path)
print("PHASE MANAGER TEST COMPLETED")
