
from pathlib import Path
from collections import defaultdict
import csv
import heapq

import sumolib


ROOT = Path(__file__).resolve().parents[1]

NET_FILE = (
    ROOT / "2026-10-28-02-48-30"
    / "osm.net.xml.gz"
)

MOVEMENTS = (
    ROOT / "03_SUMO_Network"
    / "validation"
    / "tls_lane_movements.csv"
)

OUTPUT = (
    ROOT / "04_Experiments"
    / "multi_agent_design"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

AGENTS = {
    "A2": "267758239",
    "A3": "267758240",
    "A4": "410985382",
}

MAX_DISTANCE_M = 2000.0
MAX_LANE_HOPS = 20

net = sumolib.net.readNet(str(NET_FILE))

incoming = defaultdict(set)
outgoing = defaultdict(set)

with MOVEMENTS.open(
    "r", newline="", encoding="utf-8-sig"
) as f:
    for row in csv.DictReader(f):
        tls = row["tls_id"]

        if tls not in AGENTS.values():
            continue

        incoming[tls].add(row["incoming_lane"])
        outgoing[tls].add(row["outgoing_lane"])


def get_lane_checked(lane_id):
    try:
        return net.getLane(lane_id)
    except Exception as exc:
        raise RuntimeError(
            f"Lane not found in network: {lane_id}"
        ) from exc


# Validate all mapped lanes before searching.
for tls in AGENTS.values():
    if not incoming[tls] or not outgoing[tls]:
        raise RuntimeError(
            f"Missing movement mapping: {tls}"
        )

    for lane_id in incoming[tls] | outgoing[tls]:
        get_lane_checked(lane_id)


def shortest_lane_connection(
    source_lanes,
    target_lanes,
    vehicle_class="passenger",
):
    """
    Directed lane-level search.

    Distance is a search-cost proxy:
    sum of lengths of newly entered lanes.

    It is NOT a precise TLS-to-TLS distance.
    """

    target_lanes = set(target_lanes)

    heap = []
    best = {}

    for lane_id in sorted(source_lanes):
        lane = get_lane_checked(lane_id)

        if (
            vehicle_class is not None
            and not lane.allows(vehicle_class)
        ):
            continue

        best[lane_id] = 0.0

        heapq.heappush(
            heap,
            (0.0, lane_id, (lane_id,))
        )

    while heap:
        distance, lane_id, path = heapq.heappop(
            heap
        )

        if distance > best.get(
            lane_id, float("inf")
        ) + 1e-9:
            continue

        if lane_id in target_lanes:
            return distance, list(path)

        if len(path) - 1 >= MAX_LANE_HOPS:
            continue

        lane = get_lane_checked(lane_id)

        # Follow only declared directed
        # lane-to-lane SUMO connections.
        for connection in lane.getOutgoing():
            next_lane = connection.getToLane()

            if (
                vehicle_class is not None
                and not next_lane.allows(
                    vehicle_class
                )
            ):
                continue

            next_id = next_lane.getID()

            next_distance = (
                distance + next_lane.getLength()
            )

            if next_distance > MAX_DISTANCE_M:
                continue

            if next_distance + 1e-9 < best.get(
                next_id, float("inf")
            ):
                best[next_id] = next_distance

                heapq.heappush(
                    heap,
                    (
                        next_distance,
                        next_id,
                        path + (next_id,),
                    ),
                )

    return None, None


results = []

print("=" * 95)
print("LANE-LEVEL NEIGHBOR TOPOLOGY AUDIT")
print("=" * 95)

for source_agent, source_tls in AGENTS.items():
    for target_agent, target_tls in AGENTS.items():
        if source_agent == target_agent:
            continue

        shared = sorted(
            outgoing[source_tls]
            & incoming[target_tls]
        )

        passenger_distance, passenger_path = (
            shortest_lane_connection(
                outgoing[source_tls],
                incoming[target_tls],
                vehicle_class="passenger",
            )
        )

        # Secondary diagnostic without the
        # passenger permission restriction.
        unrestricted_distance, unrestricted_path = (
            shortest_lane_connection(
                outgoing[source_tls],
                incoming[target_tls],
                vehicle_class=None,
            )
        )

        if shared:
            status = "DIRECT_SHARED_LANE"

        elif passenger_path is not None:
            status = "INDIRECT_PASSENGER_PATH"

        elif unrestricted_path is not None:
            status = "ONLY_UNRESTRICTED_PATH"

        else:
            status = "NOT_FOUND_WITHIN_LIMIT"

        result = {
            "source_agent": source_agent,
            "target_agent": target_agent,
            "status": status,
            "shared_lanes": ";".join(shared),
            "passenger_cost_m": (
                round(passenger_distance, 2)
                if passenger_distance is not None
                else ""
            ),
            "passenger_path": (
                ";".join(passenger_path)
                if passenger_path else ""
            ),
            "unrestricted_cost_m": (
                round(unrestricted_distance, 2)
                if unrestricted_distance is not None
                else ""
            ),
            "unrestricted_path": (
                ";".join(unrestricted_path)
                if unrestricted_path else ""
            ),
        }

        results.append(result)

        print(
            f"{source_agent} -> {target_agent} "
            f"| {status}"
        )

        if shared:
            print("  Shared lanes:", shared)

        if passenger_path:
            print(
                "  Passenger path:",
                " -> ".join(passenger_path)
            )
            print(
                "  Search cost:",
                f"{passenger_distance:.2f} m"
            )

        elif unrestricted_path:
            print(
                "  Unrestricted path:",
                " -> ".join(unrestricted_path)
            )

output_file = (
    OUTPUT / "lane_level_neighbor_audit.csv"
)

with output_file.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0]),
    )
    writer.writeheader()
    writer.writerows(results)

print("\nSaved:", output_file)
print("LANE-LEVEL NEIGHBOR AUDIT COMPLETED")
