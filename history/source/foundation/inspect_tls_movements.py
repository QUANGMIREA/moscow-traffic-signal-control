
from pathlib import Path
from collections import defaultdict
import xml.etree.ElementTree as ET
import gzip
import csv

NET_FILE = Path(
    "2026-10-28-02-48-30/osm.net.xml.gz"
)
OUT_FILE = Path(
    "03_SUMO_Network/validation/tls_movements.csv"
)

TARGET_TLS = {
    "267758014",
    "267758238",
    "cluster_280136319_2845467946_392574215",
    "cluster_280136385_2845467963_392574209",
    "267758015",
    "267758016",
    "267758239",
    "267758240",
    "410985382",
    "410992738",
}

def load_xml(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            return ET.parse(f).getroot()
    return ET.parse(path).getroot()

root = load_xml(NET_FILE)

edge_names = {}
for edge in root.findall("edge"):
    edge_names[edge.get("id")] = edge.get("name", "")

connections = defaultdict(list)

for c in root.findall("connection"):
    tls_id = c.get("tl")
    if tls_id not in TARGET_TLS:
        continue

    from_id = c.get("from")
    to_id = c.get("to")

    connections[tls_id].append({
        "tls_id": tls_id,
        "link_index": int(c.get("linkIndex")),
        "from_edge": from_id,
        "from_lane": c.get("fromLane"),
        "from_road": edge_names.get(from_id, ""),
        "to_edge": to_id,
        "to_lane": c.get("toLane"),
        "to_road": edge_names.get(to_id, ""),
        "direction": c.get("dir", ""),
    })

rows = []

for tls_id in sorted(TARGET_TLS):
    print("\n" + "=" * 75)
    print("TLS:", tls_id)

    for r in sorted(
        connections[tls_id],
        key=lambda x: x["link_index"]
    ):
        rows.append(r)

        print(
            f"Link {r['link_index']:02d} | "
            f"{r['from_road'] or r['from_edge']} "
            f"-> {r['to_road'] or r['to_edge']} | "
            f"dir={r['direction']} | "
            f"lane={r['from_lane']}->{r['to_lane']}"
        )

OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

fields = [
    "tls_id", "link_index",
    "from_edge", "from_lane", "from_road",
    "to_edge", "to_lane", "to_road",
    "direction",
]

with OUT_FILE.open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("\nSaved:", OUT_FILE)
print("Total connection records:", len(rows))
