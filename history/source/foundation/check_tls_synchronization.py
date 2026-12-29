
from pathlib import Path
from collections import defaultdict
import csv

import sumolib
import traci

PROJECT = Path(__file__).resolve().parents[1]

CONFIG = (
    PROJECT
    / "2026-10-28-02-48-30"
    / "osm.sumocfg"
)

OUTPUT = (
    PROJECT
    / "03_SUMO_Network"
    / "validation"
    / "tls_runtime.csv"
)

DURATION = 600

GROUPS = {
    "J1_Shvernika": [
        "267758014",
        "267758238",
    ],
    "J2_Vinokurova": [
        "cluster_280136319_2845467946_392574215",
        "cluster_280136385_2845467963_392574209",
    ],
    "J3_Dmitriya_Ulyanova": [
        "267758015",
        "267758016",
        "267758239",
        "267758240",
    ],
    "J4_Kedrova": [
        "410985382",
        "410992738",
    ],
}

if not CONFIG.is_file():
    raise FileNotFoundError(CONFIG)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

sumo_binary = sumolib.checkBinary("sumo")

traci.start([
    sumo_binary,
    "-c", str(CONFIG),
    "--seed", "123",
    "--no-step-log", "true",
])

try:
    available = set(traci.trafficlight.getIDList())

    targets = [
        (group, tls_id)
        for group, ids in GROUPS.items()
        for tls_id in ids
    ]

    missing = [
        tls_id
        for _, tls_id in targets
        if tls_id not in available
    ]

    if missing:
        raise RuntimeError(
            f"TLS missing from SUMO: {missing}"
        )

    previous = {}
    transition_counts = defaultdict(int)

    j3_ids = [
        "267758016",
        "267758239",
        "267758240",
    ]

    j3_equal_steps = 0
    observed_steps = 0

    with OUTPUT.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "time",
            "group",
            "tls_id",
            "phase_index",
            "signal_state",
            "next_switch",
            "phase_changed",
        ])

        while traci.simulation.getTime() < DURATION:
            traci.simulationStep()
            observed_steps += 1

            current_time = traci.simulation.getTime()

            for group, tls_id in targets:
                phase = traci.trafficlight.getPhase(
                    tls_id
                )

                state = (
                    traci.trafficlight
                    .getRedYellowGreenState(tls_id)
                )

                next_switch = (
                    traci.trafficlight
                    .getNextSwitch(tls_id)
                )

                current = (phase, state)

                changed = (
                    tls_id in previous
                    and previous[tls_id] != current
                )

                if changed:
                    transition_counts[tls_id] += 1

                previous[tls_id] = current

                writer.writerow([
                    current_time,
                    group,
                    tls_id,
                    phase,
                    state,
                    next_switch,
                    int(changed),
                ])

            # Compare the three TLS with
            # identical static phase-state patterns.
            states = [
                (
                    traci.trafficlight.getPhase(tls),
                    traci.trafficlight
                    .getRedYellowGreenState(tls)
                )
                for tls in j3_ids
            ]

            if len(set(states)) == 1:
                j3_equal_steps += 1

    print("\nTLS RUNTIME INSPECTION")
    print("=" * 65)
    print("Observed steps:", observed_steps)

    for group, ids in GROUPS.items():
        print("\n", group)

        for tls_id in ids:
            print(
                tls_id,
                "transitions:",
                transition_counts[tls_id]
            )

    if observed_steps:
        ratio = j3_equal_steps / observed_steps

        print("\nJ3 three-TLS matching fraction:")
        print(f"{ratio:.2%}")

    print("\nOutput:", OUTPUT)
    print("INSPECTION COMPLETED")

finally:
    traci.close()
