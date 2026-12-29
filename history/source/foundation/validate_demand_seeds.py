
from pathlib import Path
from statistics import mean
import csv
import shutil
import subprocess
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

OUTPUT = (
    ROOT / "04_Experiments"
    / "demand_seed_validation"
)

SCALES = [4.0, 5.0, 5.25, 5.5]
SEEDS = [123, 456, 789]

DEMAND_END = 3600
SIM_END = 4200

SUMO = shutil.which("sumo")
if SUMO is None:
    raise RuntimeError("SUMO executable not found")

for path in [NETWORK, ROUTES]:
    if not path.exists():
        raise FileNotFoundError(path)

OUTPUT.mkdir(parents=True, exist_ok=True)

results = []

for scale in SCALES:
    for seed in SEEDS:
        name = f"scale_{scale:g}_seed_{seed}"
        folder = OUTPUT / name
        folder.mkdir(parents=True, exist_ok=True)

        trip_file = folder / "tripinfo.xml"
        summary_file = folder / "summary.xml"
        stats_file = folder / "statistics.xml"
        log_file = folder / "run.log"

        cmd = [
            SUMO,
            "-n", str(NETWORK),
            "-r", str(ROUTES),
            "--begin", "0",
            "--end", str(SIM_END),
            "--scale", str(scale),
            "--seed", str(seed),
            "--tripinfo-output", str(trip_file),
            "--tripinfo-output.write-unfinished", "true",
            "--tripinfo-output.write-undeparted", "true",
            "--summary-output", str(summary_file),
            "--summary-output.period", "60",
            "--statistic-output", str(stats_file),
            "--no-step-log", "true",
        ]

        print(f"Running {name} ...", flush=True)

        run = subprocess.run(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        log_file.write_text(
            run.stdout, encoding="utf-8"
        )

        if run.returncode != 0:
            print("FAILED:", name)
            print(run.stdout[-1200:])
            continue

        trips = ET.parse(trip_file).getroot()
        steps = ET.parse(summary_file).getroot().findall("step")
        stats = ET.parse(stats_file).getroot()

        demand_steps = [
            s for s in steps
            if float(s.get("time", "-1")) <= DEMAND_END
        ]

        at_3600 = max(
            demand_steps,
            key=lambda s: float(s.get("time"))
        )

        end = steps[-1]

        completed = [
            t for t in trips.findall("tripinfo")
            if float(t.get("arrival", "-1")) >= 0
        ]

        waiting_values = [
            float(t.get("waitingTime"))
            for t in completed
            if t.get("waitingTime") is not None
        ]

        teleports_node = stats.find("teleports")

        teleports = (
            int(teleports_node.get("total", "0"))
            if teleports_node is not None
            else 0
        )

        peak_halting = max(
            int(float(s.get("halting", "0")))
            for s in demand_steps
        )

        record = {
            "scale": scale,
            "seed": seed,
            "inserted_3600": int(
                at_3600.get("inserted", "0")
            ),
            "arrived_3600": int(
                at_3600.get("ended", "0")
            ),
            "running_3600": int(
                at_3600.get("running", "0")
            ),
            "waiting_3600": int(
                at_3600.get("waiting", "0")
            ),
            "arrived_4200": len(completed),
            "running_4200": int(
                end.get("running", "0")
            ),
            "waiting_4200": int(
                end.get("waiting", "0")
            ),
            "peak_halting": peak_halting,
            "teleports": teleports,
            "avg_wait_completed": round(
                mean(waiting_values), 2
            ) if waiting_values else None,
        }

        results.append(record)

        print(
            f"  arrived={record['arrived_4200']} | "
            f"running={record['running_4200']} | "
            f"waiting={record['waiting_4200']} | "
            f"teleports={teleports} | "
            f"AWT={record['avg_wait_completed']}"
        )

if results:
    csv_file = OUTPUT / "seed_validation_summary.csv"

    with csv_file.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 72)
    print("SUMMARY ACROSS SEEDS")
    print("=" * 72)

    for scale in SCALES:
        group = [
            r for r in results
            if r["scale"] == scale
        ]

        if not group:
            continue

        clean = sum(
            r["teleports"] == 0
            and r["running_4200"] == 0
            and r["waiting_4200"] == 0
            for r in group
        )

        print(
            f"Scale {scale:g}: "
            f"clean runs={clean}/{len(group)} | "
            f"teleports="
            f"{[r['teleports'] for r in group]} | "
            f"running at 4200="
            f"{[r['running_4200'] for r in group]}"
        )

    print("\nSaved:", csv_file)

print("\nSEED VALIDATION COMPLETED")
