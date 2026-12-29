
from pathlib import Path
from collections import defaultdict, Counter
import gzip
import xml.etree.ElementTree as ET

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

GROUPS = {
    "J1": [
        "267758014", "267758238"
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
        "410985382", "410992738"
    ],
}

tls_to_group = {
    tls: group
    for group, ids in GROUPS.items()
    for tls in ids
}

def load_xml(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            return ET.parse(f).getroot()
    return ET.parse(path).getroot()

network_root = load_xml(NETWORK)
route_root = load_xml(ROUTES)

# Map each permitted edge-to-edge connection
# to its associated signal controller.
connection_tls = defaultdict(set)

for conn in network_root.findall("connection"):
    tls = conn.get("tl")
    if tls in tls_to_group:
        key = (
            conn.get("from"),
            conn.get("to")
        )
        connection_tls[key].add(tls)

# Support both inline routes and route references.
named_routes = {}

for route in route_root.findall("route"):
    route_id = route.get("id")
    if route_id and route.get("edges"):
        named_routes[route_id] = route.get("edges")

def get_edges(vehicle):
    inline = vehicle.find("route")
    if inline is not None:
        return inline.get("edges", "").split()

    route_id = vehicle.get("route")
    return named_routes.get(route_id, "").split()

def compress_groups(groups):
    result = []
    for group in groups:
        if not result or result[-1] != group:
            result.append(group)
    return result

def contains_sequence(sequence, expected):
    position = 0
    for group in sequence:
        if group == expected[position]:
            position += 1
            if position == len(expected):
                return True
    return False

total = 0
group_counts = Counter()
full_forward = []
full_backward = []

print("=" * 65)
print("MOSCOW CORRIDOR ROUTE VALIDATION")
print("=" * 65)

for vehicle in route_root.findall("vehicle"):
    edges = get_edges(vehicle)
    if len(edges) < 2:
        continue

    total += 1
    groups = []

    for edge_a, edge_b in zip(edges, edges[1:]):
        tls_set = connection_tls.get(
            (edge_a, edge_b), set()
        )

        for tls in sorted(tls_set):
            group = tls_to_group[tls]
            groups.append(group)

    sequence = compress_groups(groups)

    for group in set(sequence):
        group_counts[group] += 1

    vehicle_id = vehicle.get("id")

    if contains_sequence(sequence, ["J2", "J3", "J4"]):
        full_forward.append(vehicle_id)

    if contains_sequence(sequence, ["J4", "J3", "J2"]):
        full_backward.append(vehicle_id)

print("Valid routed vehicles examined:", total)

for group in GROUPS:
    print(
        f"Vehicles crossing {group}: "
        f"{group_counts[group]}"
    )

print()
print("J2 -> J3 -> J4:", len(full_forward))
print("J4 -> J3 -> J2:", len(full_backward))

print("\nForward examples:", full_forward[:5])
print("Backward examples:", full_backward[:5])

if not full_forward and not full_backward:
    print(
        "\nNOTE: No complete corridor trips found "
        "in this sample. This does not prove "
        "the corridor is disconnected."
    )

print("\nROUTE VALIDATION COMPLETED")
