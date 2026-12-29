"""Step 5.19c: diagnose Fixed-Time failure on VALIDATION only.

Place in tests/ alongside tune_baselines_validation.py, baseline_controllers.py,
      and multi_tls_parallel_env.py.

This script does not open any test-demand route, overwrite 5.19b outputs,
train an RL model, or certify a formal baseline. It tries a documented,
validation-only supplementary FT grid and a native SUMO signal-plan reference
on the difficult validation seed 62002.
"""
from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean

import sumolib
import traci

from tune_baselines_validation import (
    ROOT, validation_routes, evaluate_one, read_tripinfo,
    EXPECTED_TRIPS, SUMO_SEED, DEMAND_SCALE, EPISODE_SECONDS,
)

OUT = (ROOT / "04_Experiments" / "multi_agent_design"
       / "baseline_validation_v2_diagnostic")
TRIPS = OUT / "tripinfo"
NETWORK = ROOT / "2026-10-28-02-48-30" / "osm.net.xml.gz"

# Supplementary candidates: still satisfy 10 <= green <= 30, in 5s increments.
# All three validation seeds must be run; do not optimize only seed 62002.
EXTRA_SPLITS = ((10, 10), (10, 15), (15, 10), (10, 20), (20, 10))


def native_sumo_reference(route, seed=62002):
    """Diagnostic original network-actuated plans, NOT a matched FT baseline."""
    path = TRIPS / f"native_actuated_validation_{seed}.xml"
    cmd = [
        sumolib.checkBinary("sumo"),
        "-n", str(NETWORK), "-r", str(route),
        "--scale", str(DEMAND_SCALE), "--seed", str(SUMO_SEED),
        "--begin", "0", "--end", str(EPISODE_SECONDS),
        "--step-length", "1", "--no-step-log", "true",
        "--tripinfo-output", str(path),
    ]
    counters = {"departed": 0, "arrived": 0, "teleports": 0}
    started = False
    remaining = None
    try:
        traci.start(cmd)
        started = True
        for _ in range(EPISODE_SECONDS):
            traci.simulationStep()
            counters["departed"] += traci.simulation.getDepartedNumber()
            counters["arrived"] += traci.simulation.getArrivedNumber()
            counters["teleports"] += traci.simulation.getStartingTeleportNumber()
        remaining = int(traci.simulation.getMinExpectedNumber())
    finally:
        if started:
            traci.close()
    trips = read_tripinfo(path)
    if trips["completed_trips"] != counters["arrived"]:
        raise RuntimeError("Native tripinfo/TraCI arrival mismatch")
    return {"departed": counters["departed"],
            "arrived": counters["arrived"], "remaining": remaining,
            "teleports": counters["teleports"], **trips}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("=" * 98)
    print("STEP 5.19c — FIXED-TIME VALIDATION DIAGNOSTIC (NO TEST ROUTES)")
    print("=" * 98)
    routes = validation_routes()  # verifies manifest SHA-256; validation only
    OUT.mkdir(parents=True, exist_ok=True)
    TRIPS.mkdir(parents=True, exist_ok=True)

    print("\nNATIVE ORIGINAL SIGNALS — VALIDATION 62002 (diagnostic reference only)", flush=True)
    native = native_sumo_reference(routes[62002])
    print("  arrived={}/{} remaining={} teleport={} waiting={:.2f}s".format(
        native["arrived"], EXPECTED_TRIPS, native["remaining"],
        native["teleports"], native["mean_waiting_s"]), flush=True)

    rows = []
    for green0, green2 in EXTRA_SPLITS:
        config = {
            "config_id": f"FT_{green0}_{green2}",
            "family": "FIXED_TIME", "green0": green0,
            "green2": green2, "hysteresis": None,
        }
        print(f"\n{config['config_id']}", flush=True)
        for demand_seed, route in sorted(routes.items()):
            path = TRIPS / f"tripinfo_{config['config_id']}_validation_{demand_seed}.xml"
            record = evaluate_one(config, demand_seed, route, path)
            rows.append(record)
            print("  seed={} arrived={}/{} remaining={} teleports={} waiting={:.2f}s".format(
                demand_seed, record["arrived_4200"], EXPECTED_TRIPS,
                record["remaining_4200"], record["teleports_4200"],
                record["mean_waiting_s"]), flush=True)

    write_csv(OUT / "extra_ft_runs.csv", rows)
    report = []
    for green0, green2 in EXTRA_SPLITS:
        key = f"FT_{green0}_{green2}"
        subset = [r for r in rows if r["config_id"] == key]
        if len(subset) != len(routes):
            raise RuntimeError("Incomplete validation grid")
        eligible = all(
            r["arrived_4200"] == EXPECTED_TRIPS
            and r["remaining_4200"] == 0
            and r["teleports_4200"] == 0
            for r in subset
        )
        report.append({
            "config_id": key,
            "green0": green0, "green2": green2,
            "eligible": eligible,
            "min_arrivals": min(r["arrived_4200"] for r in subset),
            "max_remaining": max(r["remaining_4200"] for r in subset),
            "total_teleports": sum(r["teleports_4200"] for r in subset),
            "mean_completed_trip_waiting_s": mean(r["mean_waiting_s"] for r in subset),
            "mean_completed_trip_travel_s": mean(r["mean_travel_s"] for r in subset),
        })
    write_csv(OUT / "extra_ft_summary.csv", report)
    print("\nSUPPLEMENTARY FIXED-TIME VALIDATION SUMMARY")
    for r in report:
        print("{} | {} | min_arrivals={} remaining={} teleports={} wait={:.2f}s".format(
            r["config_id"], "ELIGIBLE" if r["eligible"] else "INELIGIBLE",
            r["min_arrivals"], r["max_remaining"], r["total_teleports"],
            r["mean_completed_trip_waiting_s"]))
    valid = [r for r in report if r["eligible"]]
    if valid:
        best = min(valid, key=lambda r: (
            r["mean_completed_trip_waiting_s"],
            r["mean_completed_trip_travel_s"], r["config_id"]))
        print("ELIGIBLE SUPPLEMENTARY FT CANDIDATE:", best["config_id"])
    else:
        print("NO ELIGIBLE SUPPLEMENTARY FIXED-TIME CONFIGURATION")
    print("\nSaved:", OUT / "extra_ft_runs.csv")
    print("Saved:", OUT / "extra_ft_summary.csv")
    print("NOTE: adaptive validation extension, NOT pre-registered final test selection.")
    print("STEP 5.19c DIAGNOSTIC COMPLETED")


if __name__ == "__main__":
    main()
