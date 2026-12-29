
import sumolib
from pathlib import Path

NET_FILE = Path(
    "2026-10-28-02-48-30/osm.net.xml.gz"
)

net = sumolib.net.readNet(str(NET_FILE))

print("=" * 78)
print("MOSCOW NETWORK - TRAFFIC LIGHT INSPECTION")
print("=" * 78)

records = []

for tls in net.getTrafficLights():
    tls_id = tls.getID()

    # Find network junctions controlled by this TLS.
    nodes = [
    node for node in net.getNodes()
    if node.getTLSID() == tls_id
    ]

    if not nodes:
        print(f"WARNING: No nodes mapped to {tls_id}")
        continue

    x = sum(node.getCoord()[0] for node in nodes) / len(nodes)
    y = sum(node.getCoord()[1] for node in nodes) / len(nodes)

    lon, lat = net.convertXY2LonLat(x, y)

    records.append({
        "id": tls_id,
        "nodes": len(nodes),
        "lon": lon,
        "lat": lat,
        "x": x,
        "y": y,
    })

for idx, row in enumerate(records, 1):
    print(
        f"{idx:02d} | "
        f"TLS: {row['id']} | "
        f"Junctions: {row['nodes']} | "
        f"Latitude: {row['lat']:.6f} | "
        f"Longitude: {row['lon']:.6f}"
    )

print("=" * 78)
print("Total TLS:", len(records))
