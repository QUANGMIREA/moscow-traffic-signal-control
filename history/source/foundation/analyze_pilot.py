
from pathlib import Path
import xml.etree.ElementTree as ET
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "04_Experiments" / "pilot_v1"

TRIPINFO = RESULTS / "tripinfo.xml"
SUMMARY = RESULTS / "summary.xml"

if not TRIPINFO.exists() or not SUMMARY.exists():
    raise FileNotFoundError(
        "Run the SUMO pilot simulation first."
    )

trip_root = ET.parse(TRIPINFO).getroot()
summary_root = ET.parse(SUMMARY).getroot()

trips = trip_root.findall("tripinfo")
steps = summary_root.findall("step")

if not steps:
    raise RuntimeError("No summary steps were generated.")

completed = []
unfinished = []

for trip in trips:
    arrival = float(trip.get("arrival", "-1"))

    if arrival >= 0:
        completed.append(trip)
    else:
        unfinished.append(trip)

def average_metric(items, field):
    values = [
        float(item.get(field))
        for item in items
        if item.get(field) is not None
    ]
    return mean(values) if values else None

def fmt(value):
    return f"{value:.2f}" if value is not None else "N/A"

last = steps[-1]

print("=" * 65)
print("MOSCOW TRAFFIC DEMAND PILOT V1")
print("=" * 65)

print("Final simulation time:", last.get("time"))
print("Loaded vehicles:", last.get("loaded"))
print("Inserted vehicles:", last.get("inserted"))
print("Running vehicles:", last.get("running"))
print("Waiting for insertion:", last.get("waiting"))
print("Arrived vehicles:", last.get("ended"))

print()
print("Completed TripInfo entries:", len(completed))
print("Unfinished TripInfo entries:", len(unfinished))

print()
print(
    "Average waiting time (completed):",
    fmt(average_metric(completed, "waitingTime")),
    "s"
)
print(
    "Average travel time (completed):",
    fmt(average_metric(completed, "duration")),
    "s"
)
print(
    "Average time loss (completed):",
    fmt(average_metric(completed, "timeLoss")),
    "s"
)

print()
print("NOTE: Averages above include completed trips only.")
print("Check unfinished and undeparted vehicles separately.")
print("=" * 65)
