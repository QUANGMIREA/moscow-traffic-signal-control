
from pathlib import Path
import subprocess
import shutil
import xml.etree.ElementTree as ET
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]

NETWORK = ROOT / "2026-10-28-02-48-30" / "osm.net.xml.gz"
ROUTES = ROOT / "03_SUMO_Network" / "validation" / "moscow_test_routes.rou.xml"
OUTPUT = ROOT / "04_Experiments" / "demand_calibration"

SCALES = [4.5, 5.0, 5.5]
SEED = 123
DEMAND_END = 3600
SIM_END = 4200

SUMO = shutil.which("sumo")

if SUMO is None:
    raise RuntimeError("sumo not found in PATH")

for path in (NETWORK, ROUTES):
    if not path.is_file():
        raise FileNotFoundError(path)

OUTPUT.mkdir(parents=True, exist_ok=True)


def metrics_for_arrivals(trips, limit):
    completed = [
        trip for trip in trips
        if 0 <= float(trip.get("arrival", "-1")) <= limit
        and trip.get("vaporized", "false") != "true"
    ]

    def avg(name):
        values = [
            float(t.get(name))
            for t in completed
            if t.get(name) is not None
        ]
        return mean(values) if values else None

    return len(completed), avg("waitingTime"), avg("duration")


def fmt(value):
    return "N/A" if value is None else f"{value:.2f}"


print("=" * 78)
print("MOSCOW DEMAND CALIBRATION")
print("=" * 78)

for scale in SCALES:
    name = f"scale_{scale:g}"
    folder = OUTPUT / name
    folder.mkdir(parents=True, exist_ok=True)

    trip_path = folder / "tripinfo.xml"
    summary_path = folder / "summary.xml"
    stats_path = folder / "statistics.xml"
    log_path = folder / "run.log"

    command = [
        SUMO,
        "-n", str(NETWORK),
        "-r", str(ROUTES),
        "--begin", "0",
        "--end", str(SIM_END),
        "--scale", str(scale),
        "--seed", str(SEED),
        "--tripinfo-output", str(trip_path),
        "--tripinfo-output.write-unfinished", "true",
        "--tripinfo-output.write-undeparted", "true",
        "--summary-output", str(summary_path),
        "--summary-output.period", "60",
        "--statistic-output", str(stats_path),
        "--no-step-log", "true",
        "--duration-log.statistics", "true",
    ]

    print(f"\nRunning {name} ...")

    result = subprocess.run(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    log_path.write_text(result.stdout, encoding="utf-8")

    if result.returncode != 0:
        print("FAILED:", log_path)
        print(result.stdout[-1500:])
        continue

    trips = ET.parse(trip_path).getroot().findall("tripinfo")
    steps = ET.parse(summary_path).getroot().findall("step")

    at_3600 = max(
        (s for s in steps if float(s.get("time")) <= DEMAND_END),
        key=lambda s: float(s.get("time")),
    )

    final = steps[-1]

    count_3600, wait_3600, travel_3600 = (
        metrics_for_arrivals(trips, DEMAND_END)
    )
    count_4200, wait_4200, travel_4200 = (
        metrics_for_arrivals(trips, SIM_END)
    )

    stats = ET.parse(stats_path).getroot()
    teleport_node = stats.find("teleports")

    teleports = (
        teleport_node.get("total", "N/A")
        if teleport_node is not None
        else "N/A"
    )

    print("Scale:", scale)
    print("Inserted by 3600:", at_3600.get("inserted"))
    print("Running at 3600:", at_3600.get("running"))
    print("Waiting insertion at 3600:", at_3600.get("waiting"))
    print("Arrived by 3600:", count_3600)
    print("Arrived by 4200:", count_4200)
    print("Running at end:", final.get("running"))
    print("Waiting insertion at end:", final.get("waiting"))
    print("Teleports:", teleports)
    print("AWT by 3600:", fmt(wait_3600), "s")
    print("ATT by 3600:", fmt(travel_3600), "s")
    print("AWT by 4200:", fmt(wait_4200), "s")
    print("ATT by 4200:", fmt(travel_4200), "s")

    print("Saved:", folder)

print("\nCALIBRATION COMPLETED")
