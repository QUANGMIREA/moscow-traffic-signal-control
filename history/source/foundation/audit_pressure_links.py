
from pathlib import Path
import csv

import sumolib
import traci


ROOT = Path(__file__).resolve().parents[1]

NETWORK = (
    ROOT / "2026-10-28-02-48-30"
    / "osm.net.xml.gz"
)

ROUTES = (
    ROOT / "03_SUMO_Network"
    / "validation"
    / "moscow_test_routes.rou.xml"
)

ADDITIONAL = (
    ROOT / "04_Experiments"
    / "multi_agent_design"
    / "multi_tls_smoke.add.xml"
)

OUTPUT = (
    ROOT / "04_Experiments"
    / "multi_agent_design"
    / "pressure_audit"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

AGENTS = {
    "A2": "267758239",
    "A3": "267758240",
    "A4": "410985382",
}

rows = []

traci.start([
    sumolib.checkBinary("sumo"),
    "-n", str(NETWORK),
    "-r", str(ROUTES),
    "--additional-files", str(ADDITIONAL),
    "--scale", "4",
    "--seed", "123",
    "--no-step-log", "true",
])

try:
    print("=" * 85)
    print("PRESSURE MOVEMENT-LINK AUDIT")
    print("=" * 85)

    for agent, tls in AGENTS.items():
        links = traci.trafficlight.getControlledLinks(
            tls
        )

        logic = next(
            program
            for program in
            traci.trafficlight.getAllProgramLogics(tls)
            if program.programID == "rl_multi_smoke"
        )

        print(f"\n{agent} | {tls}")

        for phase_index, phase in enumerate(
            logic.phases
        ):
            state = phase.state

            if len(state) != len(links):
                raise RuntimeError(
                    f"{agent}: phase/link count mismatch"
                )

            green_movements = 0
            green_indices = set()
            unique_pairs = set()

            for link_index, signal in enumerate(state):
                if signal not in "Gg":
                    continue

                for connection in links[link_index] or ():
                    if not connection:
                        continue

                    incoming, outgoing, via = connection

                    if not incoming or not outgoing:
                        continue

                    green_indices.add(link_index)
                    unique_pairs.add(
                        (incoming, outgoing)
                    )

                    rows.append({
                        "agent": agent,
                        "tls_id": tls,
                        "phase": phase_index,
                        "signal_index": link_index,
                        "signal": signal,
                        "incoming_lane": incoming,
                        "outgoing_lane": outgoing,
                        "via_lane": via,
                        "outgoing_is_internal":
                            outgoing.startswith(":"),
                    })

                    green_movements += 1

            print(
                f"  phase={phase_index} "
                f"| state={state:<10} "
                f"| green_indices="
                f"{len(green_indices):>2} "
                f"| movements="
                f"{green_movements:>2} "
                f"| unique_pairs="
                f"{len(unique_pairs):>2}"
            )

finally:
    traci.close()

if not rows:
    raise RuntimeError(
        "No green movement links were found."
    )

output_path = (
    OUTPUT / "green_phase_movements.csv"
)

with output_path.open(
    "w",
    newline="",
    encoding="utf-8-sig",
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nSaved:", output_path)
print("PRESSURE LINK AUDIT COMPLETED")
