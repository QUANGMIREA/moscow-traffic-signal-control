
from pathlib import Path
import csv
import sumolib

NET_FILE = Path(
    "2026-10-28-02-48-30/osm.net.xml.gz"
)

OUTPUT_FILE = Path(
    "03_SUMO_Network/validation/tls_roads.csv"
)

net = sumolib.net.readNet(str(NET_FILE))

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

records = []

for tls in sorted(
    net.getTrafficLights(),
    key=lambda t: t.getID()
):
    tls_id = tls.getID()

    nodes = [
        node for node in net.getNodes()
        if node.getTLSID() == tls_id
    ]

    if not nodes:
        print("No mapped nodes:", tls_id)
        continue

    roads = set()
    edge_ids = set()

    for node in nodes:
        connected_edges = (
            node.getIncoming() + node.getOutgoing()
        )

        for edge in connected_edges:
            if edge.getFunction() != "":
                continue

            edge_ids.add(edge.getID())

            name = edge.getName()
            if name:
                roads.add(name)

    x = sum(n.getCoord()[0] for n in nodes) / len(nodes)
    y = sum(n.getCoord()[1] for n in nodes) / len(nodes)

    lon, lat = net.convertXY2LonLat(x, y)

    records.append({
        "tls_id": tls_id,
        "latitude": round(lat, 6),
        "longitude": round(lon, 6),
        "junction_count": len(nodes),
        "roads": " | ".join(sorted(roads)),
        "edge_ids": " | ".join(sorted(edge_ids)),
    })

with OUTPUT_FILE.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=records[0].keys()
    )
    writer.writeheader()
    writer.writerows(records)

for row in records:
    print("=" * 65)
    print("TLS:", row["tls_id"])
    print("Roads:", row["roads"] or "(unnamed)")
    print(
        "Position:",
        row["latitude"],
        row["longitude"]
    )

print("=" * 65)
print("Total controllers:", len(records))
print("Saved:", OUTPUT_FILE)
