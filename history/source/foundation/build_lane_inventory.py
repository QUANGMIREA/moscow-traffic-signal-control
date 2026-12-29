
from pathlib import Path
from collections import defaultdict
import gzip
import csv
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]

NETWORK = (
    ROOT / "2026-10-28-02-48-30"
    / "osm.net.xml.gz"
)

OUTPUT = (
    ROOT / "03_SUMO_Network"
    / "validation"
)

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
        "267758015", "267758016",
        "267758239", "267758240",
    ],
    "J4": [
        "410985382", "410992738",
    ],
}

TLS_TO_GROUP = {
    tls: group
    for group, ids in GROUPS.items()
    for tls in ids
}

OUTPUT.mkdir(parents=True, exist_ok=True)

with gzip.open(NETWORK, "rb") as f:
    root = ET.parse(f).getroot()

edge_names = {}
lane_info = {}

for edge in root.findall("edge"):
    edge_id = edge.get("id")
    edge_names[edge_id] = edge.get("name", "")

    for lane in edge.findall("lane"):
        lane_info[lane.get("id")] = {
            "length": lane.get("length", ""),
            "speed": lane.get("speed", ""),
        }

# Check phase-state lengths against link indices.
state_lengths = defaultdict(set)

for logic in root.findall("tlLogic"):
    tls_id = logic.get("id")

    if tls_id in TLS_TO_GROUP:
        for phase in logic.findall("phase"):
            state_lengths[tls_id].add(
                len(phase.get("state", ""))
            )

movements = []
incoming_by_tls = defaultdict(set)
outgoing_by_tls = defaultdict(set)

for connection in root.findall("connection"):
    tls_id = connection.get("tl")

    if tls_id not in TLS_TO_GROUP:
        continue

    from_edge = connection.get("from")
    to_edge = connection.get("to")

    from_lane = (
        f"{from_edge}_{connection.get('fromLane')}"
    )
    to_lane = (
        f"{to_edge}_{connection.get('toLane')}"
    )

    link_index = int(connection.get("linkIndex"))

    if from_lane not in lane_info:
        raise RuntimeError(
            f"Unknown incoming lane: {from_lane}"
        )

    if to_lane not in lane_info:
        raise RuntimeError(
            f"Unknown outgoing lane: {to_lane}"
        )

    lengths = state_lengths.get(tls_id, set())

    if not lengths or any(
        link_index >= length for length in lengths
    ):
        raise RuntimeError(
            f"Invalid link index at TLS {tls_id}: "
            f"{link_index} vs phase lengths {lengths}"
        )

    incoming_by_tls[tls_id].add(from_lane)
    outgoing_by_tls[tls_id].add(to_lane)

    movements.append({
        "junction": TLS_TO_GROUP[tls_id],
        "tls_id": tls_id,
        "link_index": link_index,
        "direction": connection.get("dir", ""),
        "incoming_lane": from_lane,
        "incoming_road": edge_names.get(
            from_edge, ""
        ),
        "incoming_length_m": lane_info[
            from_lane
        ]["length"],
        "outgoing_lane": to_lane,
        "outgoing_road": edge_names.get(
            to_edge, ""
        ),
        "outgoing_length_m": lane_info[
            to_lane
        ]["length"],
    })

movements.sort(
    key=lambda r: (
        r["junction"],
        r["tls_id"],
        r["link_index"],
    )
)

csv_path = OUTPUT / "tls_lane_movements.csv"

with csv_path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(movements[0])
    )
    writer.writeheader()
    writer.writerows(movements)

# Aggregate by physical location, removing repeated lanes.
incoming_by_group = {}
outgoing_by_group = {}

for group, tls_ids in GROUPS.items():
    incoming_by_group[group] = set().union(
        *(incoming_by_tls[tls] for tls in tls_ids)
    )
    outgoing_by_group[group] = set().union(
        *(outgoing_by_tls[tls] for tls in tls_ids)
    )

print("=" * 75)
print("MOSCOW TLS LANE INVENTORY")
print("=" * 75)

print("Total controlled movement records:", len(movements))

for group, tls_ids in GROUPS.items():
    print("\n" + group)
    print(
        "Unique incoming lanes:",
        len(incoming_by_group[group])
    )
    print(
        "Unique outgoing lanes:",
        len(outgoing_by_group[group])
    )

    lane_owners = defaultdict(set)

    for tls_id in tls_ids:
        for lane in incoming_by_tls[tls_id]:
            lane_owners[lane].add(tls_id)

        print(
            f"  TLS {tls_id}: "
            f"in={len(incoming_by_tls[tls_id])}, "
            f"out={len(outgoing_by_tls[tls_id])}"
        )

    shared = {
        lane: owners
        for lane, owners in lane_owners.items()
        if len(owners) > 1
    }

    print(
        "Incoming lanes controlled by multiple TLS:",
        len(shared)
    )

    for lane, owners in sorted(shared.items()):
        print("  SHARED:", lane, sorted(owners))

print("\nCROSS-JUNCTION INCOMING LANE OVERLAP")

found_overlap = False

for i, group_a in enumerate(GROUPS):
    for group_b in list(GROUPS)[i + 1:]:
        shared = (
            incoming_by_group[group_a]
            & incoming_by_group[group_b]
        )
        if shared:
            found_overlap = True
            print(
                group_a, group_b,
                "shared lanes:", sorted(shared)
            )

if not found_overlap:
    print("No shared incoming lanes across J1-J4")

print("\nDIRECT OUTGOING-TO-INCOMING LANE MATCHES")

for group_a in GROUPS:
    for group_b in GROUPS:
        if group_a == group_b:
            continue

        matched = (
            outgoing_by_group[group_a]
            & incoming_by_group[group_b]
        )

        if matched:
            print(
                f"{group_a} -> {group_b}: "
                f"{len(matched)} shared lane IDs"
            )

print("\nSaved:", csv_path)
print("LANE INVENTORY COMPLETED")
