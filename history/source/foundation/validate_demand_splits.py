"""Step 5.18 quality assurance: validate generated route splits, run train+val only.

Does NOT inspect the final test simulations. Uses the original actuated network
controller; this QA is for scenario health, not a PPO policy evaluation.
"""
from pathlib import Path
from hashlib import sha256
import csv
import xml.etree.ElementTree as ET
import sumolib
import traci

ROOT = Path(__file__).resolve().parents[1]
NETWORK = ROOT / "2026-10-28-02-48-30" / "osm.net.xml.gz"
DATA = ROOT / "03_SUMO_Network" / "demand_splits_v1"
MANIFEST = DATA / "demand_manifest.csv"
QA_DIR = DATA / "qa"
SIM_END = 4200
SCALE = 4.0
SUMO_SEED = 2028  # fixed simulator seed, separate from route-generation seeds


def sha(path):
    hasher = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def audit_manifest():
    if not MANIFEST.exists():
        raise FileNotFoundError(f"Run generate_demand_splits.py first: {MANIFEST}")
    with MANIFEST.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 16:
        raise RuntimeError(f"Expected 16 split files, found {len(rows)}")
    for record in rows:
        path = ROOT / record["route_file"]
        if not path.exists() or sha(path) != record["sha256"]:
            raise RuntimeError(f"Missing or changed route file: {path}")
        root = ET.parse(path).getroot()
        vehicles = [elem for elem in root if elem.tag == "vehicle"]
        times = [float(v.attrib["depart"]) for v in vehicles]
        expected = int(record["vehicles_before_scale"])
        if len(vehicles) != expected or times != sorted(times):
            raise RuntimeError(f"Wrong count or departure sorting: {path}")
        if len(set(v.get("id") for v in vehicles)) != len(vehicles):
            raise RuntimeError(f"Duplicate IDs: {path}")
        if not all(0 <= t < 3600 for t in times):
            raise RuntimeError(f"Departure outside [0,3600): {path}")
    splits = {split: sum(r["split"] == split for r in rows) for split in ("train", "validation", "test")}
    if splits != {"train": 8, "validation": 3, "test": 5}:
        raise RuntimeError(f"Unexpected split allocation: {splits}")
    print(f"PASS: {len(rows)} route files, SHA256, unique IDs, depart times, vehicle counts")
    print(f"PASS: allocation {splits}")
    return rows


def run_one(record):
    path = ROOT / record["route_file"]
    cmd = [
        sumolib.checkBinary("sumo"),
        "-n", str(NETWORK),
        "-r", str(path),
        "--scale", str(SCALE),
        "--seed", str(SUMO_SEED),
        "--begin", "0", "--end", str(SIM_END),
        "--step-length", "1", "--no-step-log", "true",
        "--log", str(QA_DIR / f"{record['split']}_{record['demand_seed']}.log"),
    ]
    arrived = 0
    departed = 0
    teleports = 0
    remaining = None
    traci.start(cmd)
    try:
        for _ in range(SIM_END):
            traci.simulationStep()
            arrived += traci.simulation.getArrivedNumber()
            departed += traci.simulation.getDepartedNumber()
            teleports += traci.simulation.getStartingTeleportNumber()
        remaining = traci.simulation.getMinExpectedNumber()
    finally:
        traci.close()
    expected = int(record["expected_vehicles_at_scale4"])
    result = {
        "split": record["split"],
        "demand_seed": record["demand_seed"],
        "sumo_seed": SUMO_SEED,
        "expected_vehicles": expected,
        "departed": departed,
        "arrived": arrived,
        "remaining_4200": remaining,
        "teleport_starts": teleports,
        "all_arrived_no_teleport": (arrived == expected and remaining == 0 and teleports == 0),
    }
    print(f"{result['split']:<10} demand_seed={result['demand_seed']} "
          f"departed={departed} arrived={arrived}/{expected} "
          f"remaining={remaining} teleports={teleports}")
    return result


def main():
    print("=" * 88)
    print("STEP 5.18 - DEMAND SPLIT QUALITY ASSURANCE")
    print("=" * 88)
    records = audit_manifest()
    if not NETWORK.is_file():
        raise FileNotFoundError(NETWORK)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    # Do not run the final test split for model selection or early diagnostics.
    selected = [next(r for r in records if r["split"] == split)
                for split in ("train", "validation")]
    results = [run_one(r) for r in selected]
    out = QA_DIR / "train_validation_sumo_qa.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print("Saved:", out)
    if all(r["all_arrived_no_teleport"] for r in results):
        print("PASS: train and validation example scenarios fully clear without teleports")
    else:
        print("WARNING: some sample scenarios have unfinished vehicles or teleports")
        print("Do not filter or replace scenarios after inspecting test-set performance.")
    print("STEP 5.18 DEMAND QA COMPLETED")


if __name__ == "__main__":
    main()
