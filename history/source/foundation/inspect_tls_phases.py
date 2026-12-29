
from pathlib import Path
from collections import defaultdict
import gzip
import xml.etree.ElementTree as ET

NET_FILE = Path(
    "2026-10-28-02-48-30/osm.net.xml.gz"
)

GROUPS = {
    "J1_Shvernika": [
        "267758014",
        "267758238",
    ],
    "J2_Vinokurova": [
        "cluster_280136319_2845467946_392574215",
        "cluster_280136385_2845467963_392574209",
    ],
    "J3_Dmitriya_Ulyanova": [
        "267758015",
        "267758016",
        "267758239",
        "267758240",
    ],
    "J4_Kedrova": [
        "410985382",
        "410992738",
    ],
}

with gzip.open(NET_FILE, "rb") as f:
    root = ET.parse(f).getroot()

logics = defaultdict(list)
links = defaultdict(list)

for logic in root.findall("tlLogic"):
    logics[logic.get("id")].append(logic)

for conn in root.findall("connection"):
    tls_id = conn.get("tl")
    if tls_id:
        links[tls_id].append(conn)

for group, ids in GROUPS.items():
    print("\n" + "=" * 70)
    print("INTERSECTION:", group)

    for tls_id in ids:
        print("\nTLS:", tls_id)

        controlled = links[tls_id]
        print("Controlled connections:", len(controlled))
        print(
            "Signal link indices:",
            sorted({
                c.get("linkIndex")
                for c in controlled
                if c.get("linkIndex") is not None
            }, key=int)
        )

        programs = logics[tls_id]
        print("Signal programs:", len(programs))

        if not programs:
            print("WARNING: No tlLogic definition found.")
            continue

        for logic in programs:
            phases = logic.findall("phase")

            print(
                "Program ID:",
                logic.get("programID")
            )
            print(
                "Controller type:",
                logic.get("type")
            )
            print("Number of phases:", len(phases))

            for index, phase in enumerate(phases):
                print(
                    f"  Phase {index}: "
                    f"duration={phase.get('duration')} "
                    f"state={phase.get('state')}"
                )

print("\nINSPECTION COMPLETED")
