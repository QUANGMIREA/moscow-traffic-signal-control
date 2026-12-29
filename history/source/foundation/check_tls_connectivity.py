
from pathlib import Path
from collections import defaultdict
import heapq
import sumolib

ROOT = Path(__file__).resolve().parents[1]
NET_FILE = ROOT / "2026-10-28-02-48-30" / "osm.net.xml.gz"

GROUPS = {
    "J1": ["267758014", "267758238"],
    "J2": [
        "cluster_280136319_2845467946_392574215",
        "cluster_280136385_2845467963_392574209",
    ],
    "J3": [
        "267758015", "267758016",
        "267758239", "267758240",
    ],
    "J4": ["410985382", "410992738"],
}

MAX_DISTANCE = 2000.0  # metres, diagnostic search limit

net = sumolib.net.readNet(str(NET_FILE))

nodes = {}
tls_to_group = {}

for group, tls_ids in GROUPS.items():
    for tls_id in tls_ids:
        matching = [
            n for n in net.getNodes()
            if n.getTLSID() == tls_id
        ]
        if len(matching) != 1:
            raise RuntimeError(
                f"{tls_id}: expected 1 node, found {len(matching)}"
            )
        nodes[tls_id] = matching[0]
        tls_to_group[tls_id] = group

# Include ALL network TLS as stopping points.
# This detects intermediate signals outside the candidate list.
all_tls_nodes = defaultdict(list)
for node in net.getNodes():
    tls_id = node.getTLSID()
    if tls_id:
        all_tls_nodes[node.getID()].append(tls_id)

def find_next_tls(start_tls):
    start_node = nodes[start_tls]
    queue = [(0.0, start_node.getID())]
    best = {start_node.getID(): 0.0}
    found = {}

    while queue:
        distance, node_id = heapq.heappop(queue)

        if distance > MAX_DISTANCE:
            continue

        if distance > best.get(node_id, float("inf")):
            continue

        # End path at the first encountered signalized node.
        if node_id != start_node.getID():
            other_tls = all_tls_nodes.get(node_id, [])
            if other_tls:
                for tls in other_tls:
                    found[tls] = min(
                        distance, found.get(tls, float("inf"))
                    )
                continue

        node = net.getNode(node_id)

        for edge in node.getOutgoing():
            if not edge.allows("passenger"):
                continue

            target = edge.getToNode().getID()
            new_distance = distance + edge.getLength()

            if new_distance < best.get(target, float("inf")):
                best[target] = new_distance
                heapq.heappush(queue, (new_distance, target))

    return sorted(found.items(), key=lambda x: x[1])

print("=" * 75)
print("MOSCOW TLS DIRECTED CONNECTIVITY")
print("=" * 75)

for group, ids in GROUPS.items():
    print(f"\n{group}")

    for tls_id in ids:
        print(f"\n  FROM: {tls_id}")

        reachable = find_next_tls(tls_id)

        if not reachable:
            print("    No next TLS within limit")
            continue

        for target, distance in reachable:
            label = tls_to_group.get(target, "OTHER")
            print(
                f"    -> [{label}] {target}: "
                f"{distance:.0f} m"
            )

print("\nConnectivity inspection completed.")
