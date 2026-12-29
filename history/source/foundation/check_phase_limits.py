
from pathlib import Path
import gzip
import xml.etree.ElementTree as ET

root_dir = Path(__file__).resolve().parents[1]
net_file = root_dir / "2026-10-28-02-48-30" / "osm.net.xml.gz"

targets = [
    "267758238",
    "cluster_280136385_2845467963_392574209",
    "267758239",
]

with gzip.open(net_file, "rb") as source:
    root = ET.parse(source).getroot()

for tls_id in targets:
    print("\n" + "=" * 65)
    logic = next(
        (x for x in root.findall("tlLogic")
         if x.get("id") == tls_id),
        None,
    )

    if logic is None:
        print("Missing logic:", tls_id)
        continue

    print("TLS:", tls_id)
    print("Controller attributes:", logic.attrib)

    for i, phase in enumerate(logic.findall("phase")):
        print(
            "Phase", i,
            "| state:", phase.get("state"),
            "| duration:", phase.get("duration"),
            "| minDur:", phase.get("minDur", "not specified"),
            "| maxDur:", phase.get("maxDur", "not specified"),
            "| next:", phase.get("next", "not specified"),
        )
