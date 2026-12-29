"""STEP 5.23 — V2 source/demand isolation audit BEFORE formal protocol freeze.

Windows CMD from .:
  .\\.venv\\Scripts\\python.exe tests\\v2_integrity_preflight.py --self-test
  .\\.venv\\Scripts\\python.exe tests\\v2_integrity_preflight.py --audit
  .\\.venv\\Scripts\\python.exe tests\\v2_integrity_preflight.py --snapshot

Uses the Python standard library only. It never opens 620xx/730xx routes, models,
TripInfo or other evaluation outputs; it never runs SUMO or SB3. Snapshot is
an immutable-by-convention *pre-freeze audit*, not a formal V2 protocol freeze.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
SPLITS = ROOT / "03_SUMO_Network" / "demand_splits_v1"
MANIFEST = SPLITS / "demand_manifest.csv"
MOVEMENTS = ROOT / "04_Experiments" / "multi_agent_design" / "pressure_audit" / "green_phase_movements.csv"
OUTPUT = ROOT / "04_Experiments" / "multi_agent_design" / "formal_preflight" / "v2_integrity_preflight_NOT_FROZEN_v1.json"
TRAIN = tuple(range(51001, 51007))
DEV = (51007, 51008)
VARIANTS = ("PPO-Q", "PPO-QN", "PPO-QP", "PPO-QPN")
SEEDS = (11, 22, 33, 44, 55)
SOURCES = (
    "v2_downstream_core.py", "v2_downstream_env.py", "v2_maskable_experiment.py",
    "v2_development_eval.py", "test_v2_offline_integration.py",
    "multi_tls_parallel_env.py", "shared_masked_vec_env.py", "action_mask_rules.py",
    "build_policy_independent_cohorts.py",
)


def need(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_manifest(path: Path) -> dict[int, dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    need(len(rows) == len({(r.get("split"), r.get("demand_seed")) for r in rows}),
         "Duplicate split/seed in manifest")
    out = {}
    for row in rows:
        if row.get("split") == "train":
            seed = int(row["demand_seed"])
            need(seed not in out, f"Duplicate train seed {seed}")
            out[seed] = row
    return out


def verify_demands(root: Path, splits: Path, manifest: Path):
    items = parse_manifest(manifest)
    verified = {}
    for seed in TRAIN + DEV:
        need(seed in items, f"Missing TRAIN manifest seed {seed}")
        r = items[seed]
        name = f"moscow_train_demand_seed{seed}.rou.xml"
        path = (splits / "train" / name).resolve()
        expected = (root / r["route_file"]).resolve()
        need(path == expected and path.is_file(), f"Unexpected train path for {seed}")
        need(int(r["expected_vehicles_at_scale4"]) == 1312,
             f"Expected fleet != 1312 for {seed}")
        value = digest(path)
        need(value == r["sha256"], f"SHA256 mismatch demand {seed}")
        verified[str(seed)] = {"sha256": value, "role": "train" if seed in TRAIN else "reserved_dev"}
    return verified


def verify_movement(path: Path):
    need(path.is_file(), f"Missing movement audit CSV: {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        need(set((reader.fieldnames or [])) >= {"agent", "incoming_lane", "outgoing_lane"},
             "Invalid movement CSV fields")
        rows = list(reader)
    counts = {}
    outgoing = {}
    for agent in ("A2", "A3", "A4"):
        movements = [(r["incoming_lane"].strip(), r["outgoing_lane"].strip())
                     for r in rows if r["agent"].strip() == agent]
        need(all(x and y for x, y in movements), f"Blank movement {agent}")
        need(len(set(movements)) == 7, f"Movement count != 7 for {agent}")
        counts[agent] = len(set(movements))
        outgoing[agent] = sorted({y for _, y in movements})
    return {"sha256": digest(path), "movements_per_agent": counts,
            "unique_outgoing_lanes_per_agent": {k: len(v) for k, v in outgoing.items()}}


def _static_literal(node):
    """Only a small allowlisted literal form, never evaluate arbitrary code."""
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "tuple" and len(node.args) == 1
            and not node.keywords and isinstance(node.args[0], ast.Call)):
        inner = node.args[0]
        if (isinstance(inner.func, ast.Name) and inner.func.id == "range"
                and not inner.keywords and 1 <= len(inner.args) <= 3):
            return tuple(range(*(ast.literal_eval(arg) for arg in inner.args)))
    return ast.literal_eval(node)


def assignment_table(path: Path) -> dict[str, object]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
    vals = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    try:
                        vals[t.id] = _static_literal(node.value)
                    except (ValueError, TypeError, KeyError):
                        pass
    return vals


def verify_sources(tests: Path):
    files = {}
    for name in SOURCES:
        f = tests / name
        need(f.is_file(), f"Missing V2/V1 dependency: tests\\{name}")
        ast.parse(f.read_text(encoding="utf-8"), filename=name)
        files[name] = digest(f)
    v = assignment_table(tests / "v2_maskable_experiment.py")
    need(tuple(v.get("V2_TRAIN_SEEDS", ())) == TRAIN,
         "V2 train seeds changed from 51001..51006")
    need(tuple(v.get("RESERVED_V2_DEV_SEEDS", ())) == DEV,
         "V2 reserved dev seeds changed from 51007/51008")
    need(tuple(v.get("SEEDS", ())) == SEEDS, "Training seeds changed")
    need(tuple(v.get("VARIANTS", ())) == VARIANTS, "Factorial variants changed")
    need(v.get("FULL_TIMESTEPS") == 57600, "Exploratory budget changed")
    need(v.get("N_STEPS") == 256, "Rollout size changed")
    need(v.get("EXPECTED_POLICY_PARAMETERS") == 13251,
         "Expected V2 parameter count changed")
    need(v.get("EXPLORATORY_PRESSURE_BETA") == 0.1,
         "Exploratory beta changed (this is not a selected formal beta)")
    env = assignment_table(tests / "v2_downstream_env.py")
    need(env.get("LOCAL_V1_DIM") == 18 and env.get("DOWNSTREAM_DIM") == 4,
         "V2 18+4 observation prefix changed")
    core = assignment_table(tests / "v2_downstream_core.py")
    need(core.get("BLOCKED_OCCUPANCY_FRACTION") == 0.8,
         "Downstream occupancy threshold changed")
    return files


def package_versions():
    names = ("numpy", "opencv-python", "opencv-python-headless", "opencv-contrib-python",
             "stable-baselines3", "sb3-contrib", "torch", "gymnasium", "pettingzoo", "traci")
    result = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def environment_note():
    # No import cv2: importing it may print a NumPy ABI traceback despite SB3 continuing.
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "python_no_user_site": os.environ.get("PYTHONNOUSERSITE"),
        "user_site_visible": not sys.flags.no_user_site,
        "packages": package_versions(),
        "cv2_numpy_abi_warning_seen_in_windows_smoke": True,
        "cv2_fix_applied": False,
    }


def build(root=ROOT, tests=TESTS, splits=SPLITS, manifest=MANIFEST, movement=MOVEMENTS):
    return {
        "status": "V2_SOURCE_DEMAND_PREFLIGHT_ONLY_NOT_FORMAL_PROTOCOL_FREEZE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_scope": "3 TLS controllers, 2 physical intersections",
        "factorial_arms": list(VARIANTS),
        "common_observation": "36D = 18D V1 local + 4D immediate downstream + 14D neighbor/padding",
        "demand_files_verified": verify_demands(root, splits, manifest),
        "demand_manifest_sha256": digest(manifest),
        "movement_topology": verify_movement(movement),
        "sources_sha256": verify_sources(tests),
        "runtime": environment_note(),
        "candidate_design_not_frozen": {
            "training_seed_candidates": list(SEEDS),
            "variant_count": len(VARIANTS),
            "candidate_model_count": len(VARIANTS) * len(SEEDS),
            "agent_transitions_per_model_exploratory": 57600,
            "pressure_beta": 0.1,
            "pressure_beta_status": "EXPLORATORY_POST_HOC_DESIGN_VALUE_NOT_SELECTED_BY_V1",
            "reserved_development_demand_seeds": list(DEV),
            "formal_validation_plan": "UNDECIDED; 620xx already inspected in V1",
            "heldout_test_seeds": "73001..73005 NOT OPENED",
        },
        "scientific_status": {
            "v1_common_beta_selection": "NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT",
            "v2_smoke_pass": "USER_REPORTED_NOT_AUTOMATICALLY_PROVEN_BY_THIS_PREFLIGHT",
            "v2_checkpoint_training": "NOT_STARTING_OR_CHECKING",
            "formal_protocol_freeze": False,
            "heldout_test_opened": False,
        },
    }


def self_test():
    with TemporaryDirectory() as d:
        p = Path(d)
        m = p / "manifest.csv"
        train_dir = p / "train"
        train_dir.mkdir()
        rows = []
        for seed in TRAIN + DEV:
            f = train_dir / f"moscow_train_demand_seed{seed}.rou.xml"
            f.write_text(f'<routes><vType id="{seed}"/></routes>', encoding="utf-8")
            rows.append({"split":"train", "demand_seed":str(seed),
                         "route_file":f"train/moscow_train_demand_seed{seed}.rou.xml",
                         "sha256": digest(f), "expected_vehicles_at_scale4": "1312"})
        with m.open("w", encoding="utf-8", newline="") as h:
            wr = csv.DictWriter(h, fieldnames=list(rows[0]))
            wr.writeheader(); wr.writerows(rows)
        got = verify_demands(p, p, m)
        need(len(got) == 8 and got["51007"]["role"] == "reserved_dev", "Route audit failed")
        rows[0]["sha256"] = "f" * 64
        with m.open("w", encoding="utf-8", newline="") as h:
            wr=csv.DictWriter(h, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
        try:
            verify_demands(p, p, m)
        except RuntimeError as exc:
            need("SHA256 mismatch" in str(exc), "Wrong negative-case failure")
        else:
            raise AssertionError("Corrupt manifest digest incorrectly accepted")
    need(set(TRAIN).isdisjoint(DEV) and not set(TRAIN+DEV).intersection(range(62001,62004)),
         "Demand split isolation failed")
    need(not set(TRAIN+DEV).intersection(range(73001,73006)), "Test isolation failed")
    print("PASS: 6 train + 2 reserved development routes, SHA256 positive/negative cases")
    print("PASS: separation from 620xx previous validation and 730xx held-out test")
    print("PASS: self-test reads NO project files and writes NO project outputs")
    print("STEP 5.23 V2 PREFLIGHT SELF-TEST COMPLETED")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--audit", action="store_true")
    group.add_argument("--snapshot", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    result = build()
    print("="*90)
    print("STEP 5.23 — V2 INTEGRITY PREFLIGHT (NOT A FORMAL PROTOCOL FREEZE)")
    print("="*90)
    print("PASS: 9 V2/V1 dependency Python files syntax + SHA256 recorded")
    print("PASS: 7 movements per TLS and movement topology SHA256 recorded")
    print("PASS: 6 TRAIN routes 51001..51006 + 2 RESERVED DEV routes 51007..51008 verified")
    print("PASS: 36D observation, 2x2 arms, 13,251 params, diagnostic beta=0.10 consistent")
    print("WARNING: diagnostic beta=0.10 is NOT a selected formal beta")
    print("WARNING: V1 62001..62003 validation already inspected; NOT fresh V2 holdout")
    print("Validation 620xx and held-out TEST 730xx routes/outcomes accessed: NO")
    if args.audit:
        print("AUDIT: read-only, no snapshot created, no SUMO or model training")
    else:
        need(not OUTPUT.exists(), f"Refusing to overwrite preflight snapshot: {OUTPUT}")
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("Saved pre-freeze audit snapshot:", OUTPUT)
        print("This snapshot does NOT freeze the formal V2 experiment")
    print("STEP 5.23 V2 INTEGRITY PREFLIGHT COMPLETED")


if __name__ == "__main__":
    main()
