
from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]

TRIP_FILE = (
    ROOT / "04_Experiments"
    / "pilot_v1" / "tripinfo.xml"
)

ROUTE_FILE = (
    ROOT / "03_SUMO_Network"
    / "validation"
    / "moscow_test_routes.rou.xml"
)

SIM_END = 3600
INTERVAL = 900  # 15 minutes

trips = ET.parse(TRIP_FILE).getroot().findall("tripinfo")
route_root = ET.parse(ROUTE_FILE).getroot()

vehicles = route_root.findall("vehicle")

completed = []
unfinished = []
departures = Counter()

for trip in trips:
    depart = float(trip.get("depart", "-1"))
    arrival = float(trip.get("arrival", "-1"))

    if depart >= 0:
        bin_index = min(int(depart // INTERVAL), 3)
        departures[bin_index] += 1

    if arrival >= 0:
        completed.append(trip)
    else:
        unfinished.append(trip)

print("=" * 65)
print("PILOT V1 — DEMAND DIAGNOSTICS")
print("=" * 65)

print("Vehicle elements in route file:", len(vehicles))
print("TripInfo entries:", len(trips))
print("Completed:", len(completed))
print("Unfinished:", len(unfinished))

print("\nDEPARTURES BY 15-MINUTE INTERVAL")

for i in range(4):
    start = i * INTERVAL
    end = (i + 1) * INTERVAL

    print(
        f"{start:4d}–{end:4d} s: "
        f"{departures[i]:3d} vehicles"
    )

print("\nUNFINISHED VEHICLES")

for trip in sorted(
    unfinished,
    key=lambda x: float(x.get("depart", "-1"))
):
    depart = float(trip.get("depart", "-1"))
    duration = float(trip.get("duration", "-1"))

    print(
        f"ID={trip.get('id')} | "
        f"depart={depart:.1f} | "
        f"duration={duration:.1f} | "
        f"waiting={trip.get('waitingTime')} | "
        f"timeLoss={trip.get('timeLoss')}"
    )

print("\nUNFINISHED DEPARTURE CLASSIFICATION")

late = sum(
    float(t.get("depart", "-1")) >= 3300
    for t in unfinished
)
early = len(unfinished) - late

print("Departed in final 300 s:", late)
print("Departed before 3300 s:", early)

print("\nDIAGNOSTICS COMPLETED")
