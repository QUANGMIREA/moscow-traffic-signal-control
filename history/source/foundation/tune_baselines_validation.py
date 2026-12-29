r"""Step 5.19b: Tune Fixed-Time and signed-phase-pressure baselines on VALIDATION ONLY.

Run (Windows CMD, from project root):
    .\.venv\Scripts\python.exe tests\tune_baselines_validation.py

Prerequisites (in tests/): multi_tls_parallel_env.py, baseline_controllers.py.
Generates per-run tripinfo XML, validation_runs.csv, validation_summary.csv,
selected_baselines_validation.json. Does NOT touch test split.

Selection here uses a PROVISIONAL completed-trip 0..4200 metric, since final
warm-up/cohort protocol has not yet been frozen. Do not call this final testing.
"""

from __future__ import annotations

from collections import Counter
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean
import csv
import json
import math
import xml.etree.ElementTree as ET

import traci

from baseline_controllers import AGENTS, FixedTime, SignedPhasePressure
from multi_tls_parallel_env import MoscowTLSParallelEnv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "03_SUMO_Network" / "demand_splits_v1"
MANIFEST = DATA / "demand_manifest.csv"
MOVEMENTS = (
    ROOT / "04_Experiments" / "multi_agent_design"
    / "pressure_audit" / "green_phase_movements.csv"
)
OUT = ROOT / "04_Experiments" / "multi_agent_design" / "baseline_validation_v1"
TRIPS_DIR = OUT / "tripinfo"

# Predeclared configuration grid (do NOT tune using held-out test routes).
FIXED_TIME_GRID = [(15, 15), (20, 20), (25, 25), (15, 25), (25, 15)]
MP_HYSTERESIS_GRID = [0.0, 0.05, 0.10, 0.20]
VALIDATION_DEMAND_SEEDS = (62001, 62002, 62003)
SUMO_SEED = 2028
DEMAND_SCALE = 4.0
EPISODE_SECONDS = 4200
MEASUREMENT_END = 3600
DECISION_INTERVAL = 5
MIN_GREEN = 10
MAX_GREEN = 30
EXPECTED_TRIPS = 1312  # Original 328 vehicles scaled by 4.


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validation_routes():
    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)
    with MANIFEST.open(newline="", encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))
    routes = {}
    for row in manifest:
        # Deliberately refuse to open any train or test route here.
        if row["split"] != "validation":
            continue
        seed = int(row["demand_seed"])
        if seed not in VALIDATION_DEMAND_SEEDS:
            raise RuntimeError(f"Unexpected validation demand seed: {seed}")
        if seed in routes:
            raise RuntimeError(f"Duplicate validation seed: {seed}")
        path = (ROOT / row["route_file"]).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if digest(path) != row["sha256"]:
            raise RuntimeError(f"Validation route SHA256 mismatch: {path}")
        routes[seed] = path
    if set(routes) != set(VALIDATION_DEMAND_SEEDS):
        raise RuntimeError(f"Missing validation routes: {set(VALIDATION_DEMAND_SEEDS) - set(routes)}")
    return routes


def configurations():
    configs = []
    for p0, p2 in FIXED_TIME_GRID:
        configs.append({
            "family": "FIXED_TIME",
            "config_id": f"FT_{p0}_{p2}",
            "green0": p0,
            "green2": p2,
            "hysteresis": None,
        })
    for h in MP_HYSTERESIS_GRID:
        configs.append({
            "family": "SIGNED_PHASE_MP",
            "config_id": f"MP_H{h:.2f}".replace(".", "p"),
            "green0": None,
            "green2": None,
            "hysteresis": h,
        })
    assert len(configs) == len({c["config_id"] for c in configs})
    return configs


def controller_for(config):
    if config["family"] == "FIXED_TIME":
        return FixedTime(config["green0"], config["green2"])
    if config["family"] == "SIGNED_PHASE_MP":
        return SignedPhasePressure(MOVEMENTS, hysteresis=config["hysteresis"])
    raise ValueError(config["family"])


def read_tripinfo(path):
    root = ET.parse(path).getroot()
    trips = root.findall("tripinfo")

    def metric(attr):
        vals = [float(trip.attrib[attr]) for trip in trips if attr in trip.attrib]
        return mean(vals) if vals else float("nan")

    return {
        "completed_trips": len(trips),
        "mean_travel_s": metric("duration"),
        "mean_waiting_s": metric("waitingTime"),
        "mean_time_loss_s": metric("timeLoss"),
        "mean_depart_delay_s": metric("departDelay"),
    }


def evaluate_one(config, demand_seed, route, tripinfo_path):
    env = MoscowTLSParallelEnv(
        route_file=route,
        tripinfo_output=tripinfo_path,
        episode_seconds=EPISODE_SECONDS,
        decision_interval=DECISION_INTERVAL,
        min_green=MIN_GREEN,
        max_green=MAX_GREEN,
        demand_scale=DEMAND_SCALE,
        include_neighbor_obs=False,
        pressure_beta=0.0,
        enforce_action_masks=True,
    )
    controller = controller_for(config)
    counters = Counter()
    action_switches = Counter()
    rejected = Counter()
    forced_mid_interval = Counter()
    arrived_3600 = None
    expected_3600 = None
    expected_4200 = None
    steps = 0
    try:
        env.reset(seed=SUMO_SEED)
        if hasattr(controller, "initialize"):
            controller.initialize(env)
        while env.agents:
            actions = {}
            for agent in AGENTS:
                mask = env.action_masks(agent)
                action = int(controller.action(env, agent))
                if not bool(mask[action]):
                    raise RuntimeError(f"Invalid action {action} for {agent}: {mask}")
                actions[agent] = action
                action_switches[agent] += action
            _, rewards, terminations, truncations, infos = env.step(actions)
            steps += 1
            counts = infos[AGENTS[0]]["traffic_counts"]
            counters["departed"] += counts["departed"]
            counters["arrived"] += counts["arrived"]
            counters["teleports"] += counts["teleports"]
            for agent in AGENTS:
                rejected[agent] = int(infos[agent]["rejected_switches"])
                forced_mid_interval[agent] += sum(
                    event == "forced_max_green" for event in infos[agent]["outcomes"][1:]
                )
                if not math.isfinite(float(rewards[agent])):
                    raise RuntimeError(f"Nonfinite reward: {agent}")
            if any(terminations.values()):
                raise RuntimeError("Unexpected early termination")
            now = int(infos[AGENTS[0]]["sim_time"])
            if now == MEASUREMENT_END:
                arrived_3600 = counters["arrived"]
                expected_3600 = int(traci.simulation.getMinExpectedNumber())
        expected_4200 = int(traci.simulation.getMinExpectedNumber())
        if steps != EPISODE_SECONDS // DECISION_INTERVAL or not all(truncations.values()):
            raise RuntimeError(f"Unexpected episode length/termination: {steps}")
    finally:
        env.close()

    if any(rejected.values()) or any(forced_mid_interval.values()):
        raise RuntimeError(f"Mask violation: rejected={rejected} forced_mid={forced_mid_interval}")

    trip_metrics = read_tripinfo(tripinfo_path)
    row = {
        "config_id": config["config_id"],
        "family": config["family"],
        "green0": config["green0"],
        "green2": config["green2"],
        "hysteresis": config["hysteresis"],
        "demand_split": "validation",
        "demand_seed": demand_seed,
        "route_sha256": digest(route),
        "sumo_seed": SUMO_SEED,
        "departed_4200": counters["departed"],
        "arrived_3600": arrived_3600,
        "arrived_4200": counters["arrived"],
        "remaining_3600": expected_3600,
        "remaining_4200": expected_4200,
        "teleports_4200": counters["teleports"],
        "switch_requests_A2": action_switches["A2"],
        "switch_requests_A3": action_switches["A3"],
        "switch_requests_A4": action_switches["A4"],
        **trip_metrics,
    }
    if row["completed_trips"] != row["arrived_4200"]:
        raise RuntimeError(f"Tripinfo and TraCI mismatch: {row['config_id']} {demand_seed}")
    if row["departed_4200"] > EXPECTED_TRIPS or row["arrived_4200"] > EXPECTED_TRIPS:
        raise RuntimeError(f"Unexpected trip count: {row['config_id']} {demand_seed}")
    return row


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, configs):
    summary = []
    for config in configs:
        subset = [r for r in rows if r["config_id"] == config["config_id"]]
        if len(subset) != len(VALIDATION_DEMAND_SEEDS):
            raise RuntimeError("Incomplete validation grid")
        summary.append({
            "config_id": config["config_id"],
            "family": config["family"],
            "green0": config["green0"],
            "green2": config["green2"],
            "hysteresis": config["hysteresis"],
            "mean_waiting_s": mean(r["mean_waiting_s"] for r in subset),
            "mean_travel_s": mean(r["mean_travel_s"] for r in subset),
            "mean_time_loss_s": mean(r["mean_time_loss_s"] for r in subset),
            "mean_arrived_3600": mean(r["arrived_3600"] for r in subset),
            "min_arrived_4200": min(r["arrived_4200"] for r in subset),
            "max_remaining_4200": max(r["remaining_4200"] for r in subset),
            "total_teleports": sum(r["teleports_4200"] for r in subset),
            "complete_all_runs": all(
                r["arrived_4200"] == EXPECTED_TRIPS
                and r["remaining_4200"] == 0
                and r["teleports_4200"] == 0
                for r in subset
            ),
        })
    return summary


def choose_family(summary, family):
    candidates = [r for r in summary if r["family"] == family]
    clean = [r for r in candidates if r["complete_all_runs"]]
    if not clean:
        return None
    # Predeclared tie-breakers; never use test outcomes.
    return min(clean, key=lambda r: (
        r["mean_waiting_s"], r["mean_travel_s"], r["config_id"]
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run ONE Fixed-Time config on ONE validation route; no selection")
    args = parser.parse_args()
    print("=" * 100)
    print("STEP 5.19b — BASELINE VALIDATION GRID (VALIDATION SPLIT ONLY)")
    print("=" * 100)
    routes = validation_routes()
    configs = configurations()
    if args.smoke:
        configs = [next(c for c in configs if c["config_id"] == "FT_20_20")]
        routes = {62001: routes[62001]}
    OUT.mkdir(parents=True, exist_ok=True)
    TRIPS_DIR.mkdir(parents=True, exist_ok=True)
    print("Validation seeds:", sorted(routes), "| SUMO seed:", SUMO_SEED)
    print("Configurations:", len(configs), "| Runs:", len(configs) * len(routes))
    print("Primary selection metric (provisional): completed-trip mean waitingTime, 0-4200 s")
    print("Eligibility: 1312/1312 arrivals, 0 remaining, 0 teleports in ALL validation runs")
    print("No held-out test route is opened by this script.\n")
    if args.smoke:
        print("SMOKE MODE: FT_20_20 × validation 62001; no tuning or model selection.\n")
    rows = []
    for config in configs:
        print(f"\n{config['config_id']} ({config['family']})", flush=True)
        for demand_seed in sorted(routes):
            route = routes[demand_seed]
            trip_path = TRIPS_DIR / f"tripinfo_{config['config_id']}_validation_{demand_seed}.xml"
            result = evaluate_one(config, demand_seed, route, trip_path)
            rows.append(result)
            print(
                f"  seed={demand_seed} | arrivals={result['arrived_4200']}/{EXPECTED_TRIPS}"
                f" | remaining={result['remaining_4200']} | teleport={result['teleports_4200']}"
                f" | waiting={result['mean_waiting_s']:.3f}s"
                f" | travel={result['mean_travel_s']:.3f}s", flush=True,
            )
    if args.smoke:
        out = OUT / "validation_smoke_run.csv"
        write_csv(out, rows)
        print("\nSaved:", out)
        print("STEP 5.19b VALIDATION SMOKE COMPLETED (NO PARAMETER SELECTION)")
        return
    write_csv(OUT / "validation_runs.csv", rows)
    summary = summarize(rows, configs)
    write_csv(OUT / "validation_summary.csv", summary)
    print("\n" + "=" * 100)
    print("MEAN VALIDATION RESULTS (provisional metric)")
    print("=" * 100)
    for result in sorted(summary, key=lambda r: (r["family"], r["mean_waiting_s"])):
        clean = "ELIGIBLE" if result["complete_all_runs"] else "INELIGIBLE"
        print(f"{result['config_id']:<14} | {clean:<10} | wait={result['mean_waiting_s']:.3f}s"
              f" | travel={result['mean_travel_s']:.3f}s | teleports={result['total_teleports']}")
    selected = {}
    for family in ("FIXED_TIME", "SIGNED_PHASE_MP"):
        winner = choose_family(summary, family)
        selected[family] = winner
        if winner is None:
            print(f"NO ELIGIBLE VALIDATION CONFIGURATION FOR {family}")
        else:
            print(f"SELECTED {family}: {winner['config_id']}"
                  f" | wait={winner['mean_waiting_s']:.3f}s")
    report = {
        "status": "VALIDATION_ONLY_PROVISIONAL_NOT_FORMAL_TEST",
        "route_split": "validation",
        "validation_demand_seeds": list(VALIDATION_DEMAND_SEEDS),
        "sumo_seed": SUMO_SEED,
        "demand_scale": DEMAND_SCALE,
        "episode_seconds": EPISODE_SECONDS,
        "measurement_end_seconds": MEASUREMENT_END,
        "measurement_cohort": "ALL_COMPLETED_TRIPS_0_TO_4200_PROVISIONAL",
        "eligibility_rule": "All 1312 trips complete, no remaining vehicles, zero teleport for each validation route",
        "selection_rule": "Within each family: min mean waitingTime, ties mean travelTime then config_id",
        "fixed_time_grid": FIXED_TIME_GRID,
        "signed_phase_mp_hysteresis_grid": MP_HYSTERESIS_GRID,
        "selected": selected,
        "caveats": [
            "Synthesized bootstrap demand splits, not independently observed OD demand",
            "Signed-phase pressure is unit-weight lane-density proxy, not calibrated theoretical Max-Pressure",
            "Final warm-up/cohort protocol is not yet frozen: this selection is provisional",
            "Only one SUMO seed (2028) per validation realization",
            "No held-out test routes were opened or scored",
        ],
        "sha256": {
            "manifest": digest(MANIFEST),
            "baseline_controllers_py": digest(Path(__file__).with_name("baseline_controllers.py")),
            "multi_tls_parallel_env_py": digest(Path(__file__).with_name("multi_tls_parallel_env.py")),
            "pressure_movement_csv": digest(MOVEMENTS),
        },
    }
    out = OUT / "selected_baselines_validation.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved:", OUT / "validation_runs.csv")
    print("Saved:", OUT / "validation_summary.csv")
    print("Saved:", out)
    print("STEP 5.19b VALIDATION GRID COMPLETED")


if __name__ == "__main__":
    main()
