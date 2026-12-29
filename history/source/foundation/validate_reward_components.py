
from pathlib import Path
from collections import defaultdict
from statistics import mean
import csv

import sumolib
import traci

ROOT = Path(__file__).resolve().parents[1]

NETWORK = ROOT / "2026-10-28-02-48-30" / "osm.net.xml.gz"

ROUTES = (
    ROOT / "03_SUMO_Network"
    / "validation" / "moscow_test_routes.rou.xml"
)

MOVEMENTS = (
    ROOT / "03_SUMO_Network"
    / "validation" / "tls_lane_movements.csv"
)

OUTPUT = (
    ROOT / "04_Experiments"
    / "reward_validation"
)

SCALES = [2.0, 4.0, 4.5]
SEED = 123
SIM_END = 3600
SAMPLE_EVERY = 10

# Provisional storage reference, not calibrated.
SPACE_PER_VEHICLE = 7.5

OUTPUT.mkdir(parents=True, exist_ok=True)

with MOVEMENTS.open(
    "r", encoding="utf-8-sig", newline=""
) as f:
    rows = list(csv.DictReader(f))

# Preserve each controlled movement.
movements = defaultdict(list)
incoming = defaultdict(set)
group_of = {}

for row in rows:
    tls = row["tls_id"]
    lane_in = row["incoming_lane"]
    lane_out = row["outgoing_lane"]

    movements[tls].append((lane_in, lane_out))
    incoming[tls].add(lane_in)
    group_of[tls] = row["junction"]

if len(rows) != 67 or len(movements) != 10:
    raise RuntimeError(
        "Unexpected movement inventory size"
    )

all_lanes = set()

for tls in movements:
    for lane_in, lane_out in movements[tls]:
        all_lanes.add(lane_in)
        all_lanes.add(lane_out)

sumo = sumolib.checkBinary("sumo")

summary = []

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
        available = set(traci.lane.getIDList())

        if not all_lanes.issubset(available):
            raise RuntimeError(
                "Missing mapped lanes: "
                + repr(sorted(all_lanes - available))
            )

        # Capacity proxy in vehicles.
        # This is a declared experimental assumption.
        # Never silently clamp observed n/C to 1.
        capacity = {
            lane: max(
                1.0,
                traci.lane.getLength(lane)
                / SPACE_PER_VEHICLE
            )
            for lane in all_lanes
        }

        history = defaultdict(list)
        over_capacity_samples = 0

        for second in range(1, SIM_END + 1):
            traci.simulationStep()

            if second % SAMPLE_EVERY:
                continue

            counts = {
                lane: traci.lane.getLastStepVehicleNumber(
                    lane
                )
                for lane in all_lanes
            }

            halted = {
                lane: traci.lane.getLastStepHaltingNumber(
                    lane
                )
                for lane in all_lanes
            }

            density = {
                lane: counts[lane] / capacity[lane]
                for lane in all_lanes
            }

            over_capacity_samples += sum(
                value > 1.0
                for value in density.values()
            )

            for tls in movements:
                # Queue: each input lane counted once.
                qnorm = mean(
                    halted[lane] / capacity[lane]
                    for lane in incoming[tls]
                )

                # Movement pressure:
                # one term per controlled connection.
                differences = [
                    density[lane_in] - density[lane_out]
                    for lane_in, lane_out in movements[tls]
                ]

                signed = (
                    sum(differences) / len(differences)
                )

                # Absolute value OUTSIDE the sum.
                pressure = abs(signed)

                # Diagnostic alternative:
                # absolute value INSIDE aggregation.
                mean_abs = mean(
                    abs(value)
                    for value in differences
                )

                history[tls].append(
                    (qnorm, pressure, signed, mean_abs)
                )

        for tls in sorted(movements):
            values = history[tls]

            summary.append({
                "scale": scale,
                "seed": SEED,
                "junction": group_of[tls],
                "tls_id": tls,
                "incoming_lanes": len(incoming[tls]),
                "movements": len(movements[tls]),
                "mean_Qnorm": round(
                    mean(v[0] for v in values), 6
                ),
                "mean_P_abs_sum": round(
                    mean(v[1] for v in values), 6
                ),
                "mean_P_signed": round(
                    mean(v[2] for v in values), 6
                ),
                "mean_abs_movement_diff": round(
                    mean(v[3] for v in values), 6
                ),
            })

        print(
            "  Lane occupancy-ratio observations > 1:",
            over_capacity_samples
        )

    finally:
        traci.close()

csv_path = OUTPUT / "reward_components_summary.csv"

with csv_path.open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(summary[0])
    )
    writer.writeheader()
    writer.writerows(summary)

print("\n" + "=" * 95)
print("REWARD COMPONENT VALIDATION")
print("=" * 95)

for scale in SCALES:
    print(f"\nSCALE {scale:g}")

    for row in summary:
        if row["scale"] != scale:
            continue

        print(
            f"{row['junction']} | "
            f"{row['tls_id']} | "
            f"Qnorm={row['mean_Qnorm']:.6f} | "
            f"Pabs={row['mean_P_abs_sum']:.6f} | "
            f"Psigned={row['mean_P_signed']:+.6f}"
        )

print("\nSaved:", csv_path)
print("REWARD VALIDATION COMPLETED")
