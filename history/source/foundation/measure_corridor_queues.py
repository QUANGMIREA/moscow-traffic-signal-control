
from pathlib import Path
from collections import defaultdict
import csv

import sumolib
import traci

ROOT = Path(__file__).resolve().parents[1]

NETWORK = ROOT / "2026-10-28-02-48-30" / "osm.net.xml.gz"
ROUTES = (
    ROOT / "03_SUMO_Network"
    / "validation"
    / "moscow_test_routes.rou.xml"
)

OUTPUT = ROOT / "04_Experiments" / "corridor_queue_profile"

SCALES = [2.0, 4.0, 4.5]
SEED = 123
DEMAND_END = 3600
SIM_END = 4200
SAMPLE_EVERY = 10

GROUPS = {
    "J1": [
        "267758014",
        "267758238",
    ],
    "J2": [
        "cluster_280136319_2845467946_392574215",
        "cluster_280136385_2845467963_392574209",
    ],
    "J3": [
        "267758015",
        "267758016",
        "267758239",
        "267758240",
    ],
    "J4": [
        "410985382",
        "410992738",
    ],
}

OUTPUT.mkdir(parents=True, exist_ok=True)

sumo = sumolib.checkBinary("sumo")

series_rows = []
lane_rows = []
junction_rows = []

for scale in SCALES:
    print(f"\nRunning queue profile: scale={scale:g}")

    command = [
        sumo,
        "-n", str(NETWORK),
        "-r", str(ROUTES),
        "--begin", "0",
        "--end", str(SIM_END),
        "--scale", str(scale),
        "--seed", str(SEED),
        "--no-step-log", "true",
    ]

    traci.start(command)

    try:
        available_tls = set(
            traci.trafficlight.getIDList()
        )

        group_lanes = {}

        for group, ids in GROUPS.items():
            missing = [
                tls for tls in ids
                if tls not in available_tls
            ]

            if missing:
                raise RuntimeError(
                    f"Missing TLS in {group}: {missing}"
                )

            # A lane may control several turns.
            # Count it once per physical junction.
            lanes = set()

            for tls_id in ids:
                lanes.update(
                    traci.trafficlight.getControlledLanes(
                        tls_id
                    )
                )

            group_lanes[group] = sorted(lanes)

            print(
                f"  {group}: "
                f"{len(group_lanes[group])} unique input lanes"
            )

        lane_history = defaultdict(list)
        junction_history = defaultdict(list)

        for second in range(1, SIM_END + 1):
            traci.simulationStep()

            if second > DEMAND_END:
                continue

            if second % SAMPLE_EVERY != 0:
                continue

            for group, lanes in group_lanes.items():
                total_halting = 0
                total_vehicles = 0

                for lane_id in lanes:
                    halting = (
                        traci.lane.getLastStepHaltingNumber(
                            lane_id
                        )
                    )

                    vehicles = (
                        traci.lane.getLastStepVehicleNumber(
                            lane_id
                        )
                    )

                    lane_history[(group, lane_id)].append(
                        (halting, vehicles)
                    )

                    total_halting += halting
                    total_vehicles += vehicles

                junction_history[group].append(
                    (total_halting, total_vehicles)
                )

                series_rows.append({
                    "scale": scale,
                    "seed": SEED,
                    "time": second,
                    "junction": group,
                    "halting_vehicles": total_halting,
                    "vehicles_on_approaches": total_vehicles,
                })

        for group, observations in junction_history.items():
            halts = [x[0] for x in observations]
            counts = [x[1] for x in observations]

            junction_rows.append({
                "scale": scale,
                "seed": SEED,
                "junction": group,
                "input_lanes": len(group_lanes[group]),
                "mean_halting": round(
                    sum(halts) / len(halts), 2
                ),
                "peak_halting": max(halts),
                "mean_vehicles": round(
                    sum(counts) / len(counts), 2
                ),
                "peak_vehicles": max(counts),
            })

        for (group, lane_id), observations in lane_history.items():
            halts = [x[0] for x in observations]

            lane_rows.append({
                "scale": scale,
                "seed": SEED,
                "junction": group,
                "lane_id": lane_id,
                "mean_halting": round(
                    sum(halts) / len(halts), 3
                ),
                "peak_halting": max(halts),
                "lane_length_m": round(
                    traci.lane.getLength(lane_id), 1
                ),
            })

    finally:
        traci.close()

def save_csv(filename, rows):
    if not rows:
        return

    path = OUTPUT / filename

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)

save_csv("junction_queue_summary.csv", junction_rows)
save_csv("lane_queue_summary.csv", lane_rows)
save_csv("queue_timeseries.csv", series_rows)

print("\n" + "=" * 75)
print("QUEUE SUMMARY — FIRST 3600 SECONDS")
print("=" * 75)

for row in junction_rows:
    print(
        f"Scale={row['scale']:>3g} | "
        f"{row['junction']} | "
        f"lanes={row['input_lanes']:>2} | "
        f"mean_halt={row['mean_halting']:>7.2f} | "
        f"peak_halt={row['peak_halting']:>4}"
    )

print("\nTOP 10 QUEUED LANES AT SCALE 4.5")

top = sorted(
    [
        row for row in lane_rows
        if row["scale"] == 4.5
    ],
    key=lambda x: x["mean_halting"],
    reverse=True,
)

for row in top[:10]:
    print(
        f"{row['junction']} | "
        f"{row['lane_id']} | "
        f"mean={row['mean_halting']:.3f} | "
        f"peak={row['peak_halting']}"
    )

print("\nQUEUE PROFILING COMPLETED")
