
from pathlib import Path
import gzip
import xml.etree.ElementTree as ET

import sumolib
import traci

ROOT = Path(__file__).resolve().parents[1]

NET = ROOT / "2026-10-28-02-48-30" / "osm.net.xml.gz"
ROUTES = (
    ROOT / "03_SUMO_Network"
    / "validation"
    / "moscow_test_routes.rou.xml"
)

OUT = ROOT / "04_Experiments" / "tls_control_smoke_test"
OUT.mkdir(parents=True, exist_ok=True)

TLS_ID = "267758239"
PROGRAM_ID = "rl_pilot_static"

SIM_END = 600
GREEN_TIME = 20

# Only use this test on the known four-phase TLS.
EXPECTED_STATES = [
    "GGGrrrr",
    "yyyrrrr",
    "rrrGGGG",
    "rrryyyy",
]

# 1. Read and validate the original signal states.
with gzip.open(NET, "rb") as f:
    root = ET.parse(f).getroot()

logic = next(
    (x for x in root.findall("tlLogic")
     if x.get("id") == TLS_ID),
    None,
)

if logic is None:
    raise RuntimeError("TLS logic not found")

original_phases = logic.findall("phase")
states = [p.get("state") for p in original_phases]

if states != EXPECTED_STATES:
    raise RuntimeError(
        "Unexpected phase structure. Aborting: "
        + repr(states)
    )

yellow_1 = float(original_phases[1].get("duration"))
yellow_3 = float(original_phases[3].get("duration"))

if yellow_1 < 3 or yellow_3 < 3:
    raise RuntimeError(
        "Unexpected yellow duration. Aborting."
    )

# 2. Create a separate static signal program.
# Original network and program '0' stay unchanged.
additional = ET.Element("additional")

new_logic = ET.SubElement(
    additional,
    "tlLogic",
    {
        "id": TLS_ID,
        "type": "static",
        "programID": PROGRAM_ID,
        "offset": "0",
    },
)

durations = [
    1000,
    yellow_1,
    1000,
    yellow_3,
]

for state, duration in zip(states, durations):
    ET.SubElement(
        new_logic,
        "phase",
        {
            "duration": str(duration),
            "state": state,
        },
    )

ADD_FILE = OUT / "pilot_tls.add.xml"

ET.ElementTree(additional).write(
    ADD_FILE,
    encoding="utf-8",
    xml_declaration=True,
)

# 3. Start SUMO with the new program available.
sumo = sumolib.checkBinary("sumo")

traci.start([
    sumo,
    "-n", str(NET),
    "-r", str(ROUTES),
    "--additional-files", str(ADD_FILE),
    "--scale", "2",
    "--seed", "123",
    "--begin", "0",
    "--end", str(SIM_END),
    "--no-step-log", "true",
    "--log", str(OUT / "sumo.log"),
])

try:
    # Explicitly activate pilot program at t=0.
    traci.trafficlight.setProgram(
        TLS_ID, PROGRAM_ID
    )
    traci.trafficlight.setPhase(TLS_ID, 0)

    if traci.trafficlight.getProgram(TLS_ID) != PROGRAM_ID:
        raise RuntimeError("Pilot program not activated")

    allowed_transitions = {
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
    }

    last_phase = traci.trafficlight.getPhase(TLS_ID)
    green_entered = 0.0
    transitions = []

    for _ in range(SIM_END):
        traci.simulationStep()
        now = traci.simulation.getTime()

        phase = traci.trafficlight.getPhase(TLS_ID)

        if phase != last_phase:
            pair = (last_phase, phase)

            if pair not in allowed_transitions:
                raise RuntimeError(
                    f"Unexpected transition: {pair}"
                )

            transitions.append((now, *pair))

            if phase in (0, 2):
                green_entered = now

            last_phase = phase

        # End a green by entering the original
        # next yellow phase. Never jump green->green.
        if (
            phase in (0, 2)
            and now - green_entered >= GREEN_TIME
        ):
            yellow_phase = 1 if phase == 0 else 3

            traci.trafficlight.setPhase(
                TLS_ID, yellow_phase
            )

            pair = (phase, yellow_phase)
            transitions.append((now, *pair))
            last_phase = yellow_phase

    print("\n" + "=" * 65)
    print("SINGLE TLS CONTROL SMOKE TEST")
    print("=" * 65)

    print("TLS:", TLS_ID)
    print("Program:", traci.trafficlight.getProgram(TLS_ID))
    print("Simulation end:", traci.simulation.getTime())
    print("Phase transitions:", len(transitions))

    print("\nFirst 12 transitions:")
    for time, source, target in transitions[:12]:
        print(
            f"  t={time:.0f}s: "
            f"phase {source} -> {target}"
        )

    print("\nPASS: No forbidden phase-index transition detected")
    print("SUMO log:", OUT / "sumo.log")

finally:
    traci.close()
