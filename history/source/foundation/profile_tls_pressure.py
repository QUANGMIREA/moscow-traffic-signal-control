
from pathlib import Path
from collections import defaultdict
from statistics import mean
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

MOVEMENTS = (
    ROOT / "03_SUMO_Network"
    / "validation"
    / "tls_lane_movements.csv"
)

OUTPUT = (
    ROOT / "04_Experiments"
    / "tls_pressure_profile"
)

GROUPS = {
    "J1": ["267758014", "267758238"],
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
    "J4": ["410985382", "410992738"],
}

SCALES = [2.0, 4.0, 4.5]
SEED = 123
SIM_END = 3600
SAMPLE_EVERY = 10

# Diagnostic assumption, NOT calibrated capacity.
VEHICLE_SPACE_M = 7.5

TLS_TO_GROUP = {
    tls: group
    for group, tls_list in GROUPS.items()
    for tls in tls_list
}

OUTPUT.mkdir(parents=True, exist_ok=True)

for path in [NETWORK, ROUTES, MOVEMENTS]:
    if not path.is_file():
        raise FileNotFoundError(path)

# tls -> incoming lane -> distinct outgoing lanes
out_by_in = defaultdict(lambda: defaultdict(set))

with MOVEMENTS.open(
    "r", newline="", encoding="utf-8-sig"
) as file:
    for row in csv.DictReader(file):
        tls_id = row["tls_id"]

        if tls_id not in TLS_TO_GROUP:
            continue

        out_by_in[tls_id][
            row["incoming_lane"]
        ].add(row["outgoing_lane"])

all_tls = [
    tls
    for ids in GROUPS.values()
    for tls in ids
]

if any(tls not in out_by_in for tls in all_tls):
    raise RuntimeError(
        "Some target TLS have no movement mapping"
    )

all_lanes = set()

for inputs in out_by_in.values():
    for incoming, outputs in inputs.items():
        all_lanes.add(incoming)
        all_lanes.update(outputs)

sumo = sumolib.checkBinary("sumo")

summary_rows = []
timeseries_rows = []

for scale in SCALES:
    print(f"\nRunning scale={scale:g}", flush=True)

    traci.start([
        sumo,
        "-n", str(NETWORK),
        "-r", str(ROUTES),
        "--scale", str(scale),
        "--seed", str(SEED),
        "--begin", "0",
        "--end", str(SIM_END),
        "--no-step-log", "true",
    ])

    try:
        available_tls = set(
            traci.trafficlight.getIDList()
        )

        missing = [
            tls for tls in all_tls
            if tls not in available_tls
        ]

        if missing:
            raise RuntimeError(
                f"Missing TLS: {missing}"
            )

        available_lanes = set(
            traci.lane.getIDList()
        )

        missing_lanes = all_lanes - available_lanes

        if missing_lanes:
            raise RuntimeError(
                "Missing mapped lanes: "
                + repr(sorted(missing_lanes))
            )

        lane_lengths = {
            lane: traci.lane.getLength(lane)
            for lane in all_lanes
        }

        observations = defaultdict(list)

        for second in range(1, SIM_END + 1):
            traci.simulationStep()

            if second % SAMPLE_EVERY != 0:
                continue

            # Collect each lane once per sample.
            vehicle_count = {
                lane: traci.lane.getLastStepVehicleNumber(
                    lane
                )
                for lane in all_lanes
            }

            halting_count = {
                lane: traci.lane.getLastStepHaltingNumber(
                    lane
                )
                for lane in all_lanes
            }

            # Diagnostic density proxy,
            # bounded between 0 and 1.
            density = {}

            for lane in all_lanes:
                length = max(
                    lane_lengths[lane],
                    VEHICLE_SPACE_M
                )

                density[lane] = min(
                    1.0,
                    vehicle_count[lane]
                    * VEHICLE_SPACE_M
                    / length
                )

            for tls_id in all_tls:
                inputs = out_by_in[tls_id]

                input_lanes = set(inputs)

                output_lanes = set().union(
                    *inputs.values()
                )

                # Count an incoming lane only once.
                local_queue = sum(
                    halting_count[lane]
                    for lane in input_lanes
                )

                # Each incoming lane contributes once,
                # averaging across its distinct exits.
                movement_differences = []

                for incoming, outgoing_set in inputs.items():
                    downstream_mean = mean(
                        density[lane]
                        for lane in outgoing_set
                    )

                    movement_differences.append(
                        density[incoming]
                        - downstream_mean
                    )

                pressure_proxy = mean(
                    movement_differences
                )

                downstream_load = mean(
                    density[lane]
                    for lane in output_lanes
                )

                observations[tls_id].append({
                    "queue": local_queue,
                    "pressure": pressure_proxy,
                    "downstream": downstream_load,
                })

                timeseries_rows.append({
                    "scale": scale,
                    "seed": SEED,
                    "time": second,
                    "junction": TLS_TO_GROUP[tls_id],
                    "tls_id": tls_id,
                    "local_queue": local_queue,
                    "pressure_proxy": round(
                        pressure_proxy, 5
                    ),
                    "downstream_load": round(
                        downstream_load, 5
                    ),
                })

        for tls_id in all_tls:
            data = observations[tls_id]

            queues = [x["queue"] for x in data]
            pressures = [x["pressure"] for x in data]
            downstream = [
                x["downstream"] for x in data
            ]

            inputs = out_by_in[tls_id]
            unique_outputs = set().union(
                *inputs.values()
            )

            summary_rows.append({
                "scale": scale,
                "seed": SEED,
                "junction": TLS_TO_GROUP[tls_id],
                "tls_id": tls_id,
                "incoming_lanes": len(inputs),
                "outgoing_lanes": len(unique_outputs),
                "mean_queue": round(
                    mean(queues), 3
                ),
                "peak_queue_sampled": max(queues),
                "mean_pressure_proxy": round(
                    mean(pressures), 5
                ),
                "mean_downstream_load": round(
                    mean(downstream), 5
                ),
            })

    finally:
        traci.close()


def save_csv(name, rows):
    path = OUTPUT / name

    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)


save_csv(
    "tls_pressure_summary.csv",
    summary_rows
)

save_csv(
    "tls_pressure_timeseries.csv",
    timeseries_rows
)

print("\n" + "=" * 100)
print("TLS QUEUE AND PRESSURE PROXY SUMMARY")
print("=" * 100)

for scale in SCALES:
    print(f"\nSCALE {scale:g}")

    for row in summary_rows:
        if row["scale"] != scale:
            continue

        print(
            f"{row['junction']} | "
            f"{row['tls_id']} | "
            f"in={row['incoming_lanes']} | "
            f"Qmean={row['mean_queue']:.3f} | "
            f"Qpeak={row['peak_queue_sampled']} | "
            f"Pmean={row['mean_pressure_proxy']:+.5f} | "
            f"Dmean={row['mean_downstream_load']:.5f}"
        )

print("\nPRESSURE PROFILING COMPLETED")
