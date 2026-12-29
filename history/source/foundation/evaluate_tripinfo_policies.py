
from pathlib import Path
from collections import defaultdict
from statistics import mean
import csv
import xml.etree.ElementTree as ET

import sumolib
import traci

from phase_manager import SingleTLSPhaseManager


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
    / "tls_control_smoke_test"
    / "pilot_tls.add.xml"
)

MOVEMENTS = (
    ROOT / "03_SUMO_Network"
    / "validation"
    / "tls_lane_movements.csv"
)

OUTPUT = (
    ROOT / "04_Experiments"
    / "ppo_q_single_tls_pilot"
    / "network_evaluation"
)

SEEDS = [123, 456, 789]

POLICIES = [
    "KEEP_ONLY",
    "SWITCH_AT_20",
    "ALWAYS_SWITCH",
]

SCALE = 4.0
DEMAND_END = 3600
SIM_END = 4200
DECISION_INTERVAL = 5

OUTPUT.mkdir(parents=True, exist_ok=True)

for path in (NETWORK, ROUTES, ADDITIONAL, MOVEMENTS):
    if not path.is_file():
        raise FileNotFoundError(path)

# Collect unique incoming lanes for J1--J4.
junction_lanes = defaultdict(set)

with MOVEMENTS.open(
    "r",
    encoding="utf-8-sig",
    newline="",
) as f:
    for row in csv.DictReader(f):
        junction_lanes[row["junction"]].add(
            row["incoming_lane"]
        )

if set(junction_lanes) != {"J1", "J2", "J3", "J4"}:
    raise RuntimeError("Unexpected junction mapping")

sumo = sumolib.checkBinary("sumo")


def choose_action(policy, manager):
    if policy == "KEEP_ONLY":
        return 0

    if policy == "ALWAYS_SWITCH":
        return 1

    if policy == "SWITCH_AT_20":
        return int(
            manager.phase() in (0, 2)
            and manager.elapsed_green() >= 20
        )

    raise ValueError(policy)


def read_tripinfo(path):
    root = ET.parse(path).getroot()
    trips = root.findall("tripinfo")

    def avg(attribute):
        values = [
            float(trip.attrib[attribute])
            for trip in trips
            if attribute in trip.attrib
        ]

        return mean(values) if values else float("nan")

    return {
        "tripinfo_count": len(trips),
        "mean_duration_s": avg("duration"),
        "mean_waiting_s": avg("waitingTime"),
        "mean_time_loss_s": avg("timeLoss"),
        "mean_depart_delay_s": avg("departDelay"),
    }


def run_one(policy, seed):
    trip_path = OUTPUT / (
        f"tripinfo_{policy}_seed{seed}.xml"
    )

    command = [
        sumo,
        "-n", str(NETWORK),
        "-r", str(ROUTES),
        "--additional-files", str(ADDITIONAL),
        "--scale", str(SCALE),
        "--seed", str(seed),
        "--begin", "0",
        "--end", str(SIM_END),
        "--step-length", "1",
        "--no-step-log", "true",
        "--tripinfo-output", str(trip_path),
    ]

    departed = 0
    arrived = 0
    teleports = 0

    arrived_3600 = None
    remaining_3600 = None
    remaining_4200 = None

    sampled_queues = defaultdict(float)
    sample_count = 0

    started = False

    try:
        traci.start(command)
        started = True

        manager = SingleTLSPhaseManager(
            traci=traci,
            tls_id="267758239",
            program_id="rl_pilot_static",
            min_green=10,
            max_green=30,
        )

        manager.start()

        available = set(traci.lane.getIDList())

        for junction, lanes in junction_lanes.items():
            missing = lanes - available

            if missing:
                raise RuntimeError(
                    f"{junction}: missing {sorted(missing)}"
                )

        for _ in range(SIM_END):
            now = int(traci.simulation.getTime())

            # Match the earlier Gymnasium policy:
            # one decision every five seconds.
            action = None

            if now % DECISION_INTERVAL == 0:
                action = choose_action(
                    policy, manager
                )

            manager.tick(action)

            traci.simulationStep()
            manager.observe_after_step()

            now = int(traci.simulation.getTime())

            departed += (
                traci.simulation.getDepartedNumber()
            )
            arrived += (
                traci.simulation.getArrivedNumber()
            )
            teleports += (
                traci.simulation
                .getStartingTeleportNumber()
            )

            # Comparable with previous 3600 s queue
            # results, sampled every five seconds.
            if (
                now <= DEMAND_END
                and now % DECISION_INTERVAL == 0
            ):
                sample_count += 1

                for junction, lanes in junction_lanes.items():
                    sampled_queues[junction] += sum(
                        traci.lane.getLastStepHaltingNumber(
                            lane
                        )
                        for lane in lanes
                    )

            if now == DEMAND_END:
                arrived_3600 = arrived

                remaining_3600 = (
                    traci.simulation
                    .getMinExpectedNumber()
                )

        remaining_4200 = (
            traci.simulation.getMinExpectedNumber()
        )

        transitions = len(manager.transitions)

    finally:
        if started:
            traci.close()

    trip_metrics = read_tripinfo(trip_path)

    result = {
        "policy": policy,
        "seed": seed,
        "scale": SCALE,
        "departed_4200": departed,
        "arrived_3600": arrived_3600,
        "arrived_4200": arrived,
        "remaining_3600": remaining_3600,
        "remaining_4200": remaining_4200,
        "teleports_4200": teleports,
        "phase_transitions": transitions,
    }

    result.update(trip_metrics)

    for junction in ("J1", "J2", "J3", "J4"):
        result[f"{junction}_mean_halt_3600"] = (
            sampled_queues[junction] / sample_count
        )

    result["corridor_mean_halt_3600"] = (
        sum(sampled_queues.values()) / sample_count
    )

    # A mismatch should be investigated, not hidden.
    if trip_metrics["tripinfo_count"] != arrived:
        print(
            "WARNING: tripinfo count differs from "
            f"TraCI arrival count: {policy}, seed={seed}"
        )

    return result


results = []

print("=" * 100)
print("NETWORK PERFORMANCE EVALUATION")
print("=" * 100)

for seed in SEEDS:
    print(f"\nSEED {seed}", flush=True)

    for policy in POLICIES:
        row = run_one(policy, seed)
        results.append(row)

        print(
            f"{policy:<14}"
            f" | arrived3600={row['arrived_3600']:>4}"
            f" | arrived4200={row['arrived_4200']:>4}"
            f" | remaining={row['remaining_4200']:>3}"
            f" | teleports={row['teleports_4200']:>3}"
            f" | travel={row['mean_duration_s']:>7.2f}s"
            f" | waiting={row['mean_waiting_s']:>7.2f}s"
            f" | timeLoss={row['mean_time_loss_s']:>7.2f}s",
            flush=True,
        )

output_csv = OUTPUT / "network_performance_summary.csv"

with output_csv.open(
    "w",
    newline="",
    encoding="utf-8-sig",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0]),
    )

    writer.writeheader()
    writer.writerows(results)

print("\nSaved:", output_csv)
print("NETWORK EVALUATION COMPLETED")
