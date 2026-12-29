
from pathlib import Path
from collections import defaultdict
import csv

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

OUT = (
    ROOT / "04_Experiments"
    / "multi_agent_design"
)

OUT.mkdir(parents=True, exist_ok=True)

AGENTS = {
    "A2": "267758239",
    "A3": "267758240",
    "A4": "410985382",
}

MAX_PATH_M = 1200.0

net = sumolib.net.readNet(str(NET_FILE))

incoming_lanes = defaultdict(set)
outgoing_lanes = defaultdict(set)

incoming_edges = defaultdict(set)
outgoing_edges = defaultdict(set)

with MOVEMENTS.open(
    "r", encoding="utf-8-sig", newline=""
) as f:
    for row in csv.DictReader(f):
        tls = row["tls_id"]

        if tls not in AGENTS.values():
            continue

        incoming_lanes[tls].add(
            row["incoming_lane"]
        )
        outgoing_lanes[tls].add(
            row["outgoing_lane"]
        )

        incoming_edges[tls].add(
            row["incoming_road"]
        )
        outgoing_edges[tls].add(
            row["outgoing_road"]
        )


def find_shortest_connection(source_tls, target_tls):
    best_distance = None
    best_path = None

    for source_edge_id in outgoing_edges[source_tls]:
        if not net.hasEdge(source_edge_id):
            continue

        source_edge = net.getEdge(source_edge_id)

        for target_edge_id in incoming_edges[target_tls]:
            if not net.hasEdge(target_edge_id):
                continue

            target_edge = net.getEdge(target_edge_id)

            path, distance = net.getShortestPath(
                source_edge,
                target_edge,
                maxCost=MAX_PATH_M,
                vClass="passenger",
            )

            if path is None:
                continue

            if (
                best_distance is None
                or distance < best_distance
            ):
                best_distance = distance
                best_path = [
                    edge.getID()
                    for edge in path
                ]

    return best_distance, best_path


results = []

print("=" * 95)
print("AGENT NEIGHBOR TOPOLOGY AUDIT")
print("=" * 95)

for source_agent, source_tls in AGENTS.items():
    for target_agent, target_tls in AGENTS.items():
        if source_agent == target_agent:
            continue

        shared_lanes = sorted(
            outgoing_lanes[source_tls]
            & incoming_lanes[target_tls]
        )

        distance, path = find_shortest_connection(
            source_tls, target_tls
        )

        row = {
            "source_agent": source_agent,
            "target_agent": target_agent,
            "direct_shared_lanes": ";".join(
                shared_lanes
            ),
            "direct_connection": bool(shared_lanes),
            "candidate_path_m": (
                round(distance, 2)
                if distance is not None
                else ""
            ),
            "candidate_path": (
                ";".join(path)
                if path is not None
                else ""
            ),
        }

        results.append(row)

        print(
            f"{source_agent} -> {target_agent}"
            f" | direct={bool(shared_lanes)}"
            f" | shared={shared_lanes}"
            f" | candidate_distance="
            f"{distance if distance is not None else 'NONE'}"
        )

        if path:
            print("   path:", " -> ".join(path))


csv_path = OUT / "agent_neighbor_candidates.csv"

with csv_path.open(
    "w",
    encoding="utf-8-sig",
    newline="",
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )
    writer.writeheader()
    writer.writerows(results)

print("\nSaved:", csv_path)
print("NEIGHBOR AUDIT COMPLETED")
