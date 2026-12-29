
from pathlib import Path
from collections import Counter
import re
import sumolib

ROOT = Path(__file__).resolve().parents[1]

NETWORK = (
    ROOT / "2026-10-28-02-48-30"
    / "osm.net.xml.gz"
)

BASE = ROOT / "04_Experiments" / "demand_calibration"

SCALES = [4, 6, 8, 12]

net = sumolib.net.readNet(str(NETWORK))

pattern_lane = re.compile(r"lane='([^']+)'")
pattern_reason = re.compile(
    r"Teleporting vehicle.*?;\s*(.*?)(?:,\s*lane=|$)"
)

for scale in SCALES:
    log_file = BASE / f"scale_{scale}" / "run.log"

    print("\n" + "=" * 75)
    print("SCALE:", scale)

    if not log_file.exists():
        print("Missing:", log_file)
        continue

    content = log_file.read_text(
        encoding="utf-8",
        errors="replace"
    )

    lines = [
        line.strip()
        for line in content.splitlines()
        if "Teleporting vehicle" in line
    ]

    reasons = Counter()
    lanes = Counter()

    for line in lines:
        reason_match = pattern_reason.search(line)
        lane_match = pattern_lane.search(line)

        reason = (
            reason_match.group(1).strip()
            if reason_match else "unknown"
        )

        lane = (
            lane_match.group(1)
            if lane_match else "unknown"
        )

        reasons[reason] += 1
        lanes[lane] += 1

    print("Teleport warnings in log:", len(lines))

    print("\nREASONS")
    for reason, count in reasons.most_common():
        print(f"  {reason}: {count}")

    print("\nTOP 10 LANES")

    for lane_id, count in lanes.most_common(10):
        road_name = "(unknown)"

        try:
            edge_id = lane_id.rsplit("_", 1)[0]
            edge = net.getEdge(edge_id)
            road_name = edge.getName() or edge_id
        except (KeyError, ValueError):
            pass

        print(
            f"  {lane_id}: {count} warnings"
            f" | Road: {road_name}"
        )

    if lines:
        print("\nFIRST 3 WARNING EXAMPLES")
        for line in lines[:3]:
            print(" ", line)

print("\nTELEPORT DIAGNOSTICS COMPLETED")
