r"""Step 5.16: read-only preflight of the Moscow 4-variant PPO pilot.

Copy to PROJECT_ROOT/tests/preflight_formal_experiment.py, then run:
    .\.venv\Scripts\python.exe tests\preflight_formal_experiment.py

Does NOT run SUMO, retrain models, or modify pilot checkpoints/results.
It creates only a diagnostic report and a DRAFT protocol in
04_Experiments/multi_agent_design/formal_preflight/.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "04_Experiments" / "multi_agent_design"
OUT = BASE / "formal_preflight"

FILES = {
    "network": ROOT / "2026-10-28-02-48-30" / "osm.net.xml.gz",
    "routes_pilot": ROOT / "03_SUMO_Network" / "validation" / "moscow_test_routes.rou.xml",
    "signal_program": BASE / "multi_tls_smoke.add.xml",
    "environment_source": ROOT / "tests" / "multi_tls_parallel_env.py",
    "sb3_seed_wrapper": ROOT / "tests" / "seeded_sb3_wrapper.py",
    "pressure_movements": BASE / "pressure_audit" / "green_phase_movements.csv",
    "neighbor_topology": BASE / "lane_level_neighbor_audit.csv",
}

CHECKPOINTS = {
    "PPO-Q": (BASE / "shared_ppo_q_pilot" / "shared_ppo_q_smoke.zip", 18, 0.0),
    "PPO-QN": (BASE / "shared_ppo_qn_pilot" / "shared_ppo_qn_smoke.zip", 32, 0.0),
    "PPO-QP": (BASE / "shared_ppo_qp_pilot" / "shared_ppo_qp_smoke.zip", 18, 0.1),
    "PPO-QPN": (BASE / "shared_ppo_qpn_pilot" / "shared_ppo_qpn_smoke.zip", 32, 0.1),
}

EXPECTED_TLS = {"A2": "267758239", "A3": "267758240", "A4": "410985382"}
EXPECTED_STATES = {
    "A2": ["GGGrrrr", "yyyrrrr", "rrrGGGG", "rrryyyy"],
    "A3": ["GGGrrrr", "yyyrrrr", "rrrGGGG", "rrryyyy"],
    "A4": ["GGGrrrr", "Gyyrrrr", "GrrGGGg", "Grryyyy"],
}
NEIGHBORS_PILOT = {"A2": ["A3", "A4"], "A3": ["A2"], "A4": ["A3"]}

# A proposal to discuss and freeze, not an already approved final-test split.
PLAN_DRAFT = {
    "status": "DRAFT_NOT_FROZEN",
    "stage": "formal_preflight_after_four_variant_pilot",
    "network_scope": "3 controlled TLS (A2, A3, A4), 2 physical intersections (J3 and J4)",
    "agents": EXPECTED_TLS,
    "upstream_neighbors": NEIGHBORS_PILOT,
    "variants": {
        "PPO-Q": {"neighbor": False, "beta": 0.0},
        "PPO-QN": {"neighbor": True, "beta": 0.0},
        "PPO-QP": {"neighbor": False, "beta": "VALIDATION_SELECTED"},
        "PPO-QPN": {"neighbor": True, "beta": "SAME_AS_PPO_QP"},
    },
    "time_step_s": 1,
    "decision_interval_s": 5,
    "min_green_s": 10,
    "max_green_s": 30,
    "pilot_training_timesteps": 6144,
    "formal_training_timesteps": "TO_BE_BENCHMARKED_AND_FROZEN",
    "pilot_pressure_beta": 0.1,
    "candidate_training_seeds": [11, 22, 33, 44, 55],
    "candidate_validation_demand_ids": [201, 202, 203, 204, 205],
    "candidate_heldout_test_demand_ids": [301, 302, 303, 304, 305],
    "pilot_simulation_seeds_ALREADY_USED_FOR_DEVELOPMENT": [123, 456, 789, 2027],
    "pilot_model_training_seed_ALREADY_USED_FOR_DEVELOPMENT": 42,
    "demand_split_warning": (
        "Different SUMO --seed values applied to the SAME route file do NOT "
        "constitute distinct OD/turning-route demand realizations. Generate and "
        "archive separate route files with checksums before a final study."
    ),
    "warmup_s": "PENDING_PROTOCOL_ALIGNMENT (v1.1 proposes 300)",
    "measurement_s": 3600,
    "clearing_s": 600,
    "primary_vehicle_cohort": "PENDING_DEFINE_BY_SCHEDULED_DEPARTURE",
    "primary_metric": "PENDING_PREDECLARE_WITH_NONCOMPLETION_RULE",
    "baseline_controllers": ["Fixed-Time", "Max-Pressure"],
    "seed_lists_are_proposals_not_final_approval": True,
}

BLOCKERS = [
    {
        "id": "ACTION_VALIDITY",
        "detail": (
            "Current PPO uses ordinary Discrete(2); rejected early switches and "
            "forced max-green switches can mismatch sampled actions and executed "
            "actions. Design/verify consistent action-mask or decision semantics "
            "before formal training; do not claim already fixed."
        ),
    },
    {
        "id": "DEMAND_SPLITS",
        "detail": (
            "Only one fixed pilot route file is established here. Multiple SUMO "
            "random seeds are not independent OD route-demand realizations. "
            "Build separately generated, versioned train/validation/test route files."
        ),
    },
    {
        "id": "BASELINES",
        "detail": (
            "KEEP_ONLY and ALWAYS_SWITCH are pilot heuristics, not the protocol's "
            "tuned Fixed-Time and signed-phase Max-Pressure controllers."
        ),
    },
    {
        "id": "METRIC_WINDOWS_AND_COHORT",
        "detail": (
            "Pilot measures 0-3600 s and clears to 4200 s; protocol proposes "
            "300 s warm-up and a predeclared vehicle cohort. Freeze observation "
            "window, tripinfo inclusion and treatment of unfinished vehicles."
        ),
    },
    {
        "id": "LOCAL_OBSERVATION_DEFINITION",
        "detail": (
            "Current 18D local state is queues + lane mask + phase + green timer "
            "+ agent ID, whereas protocol v1.1 provisionally lists total/upstream/downstream "
            "lane counts. Explicitly reconcile and freeze the local-state definition; "
            "ensure neighbor features are genuinely additional information."
        ),
    },
    {
        "id": "SCOPE_AND_REWARD_VALIDATION",
        "detail": (
            "Three TLS control two physical intersections (protocol originally "
            "targets 3-5); decide/document scope. Beta=0.1 is pilot-only; validate "
            "a common beta for QP and QPN without looking at final test results."
        ),
    },
]


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def version(name: str):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def sumo_version():
    try:
        import sumolib
        cmd = [sumolib.checkBinary("sumo"), "--version"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        output = result.stdout.strip() or result.stderr.strip()
        return output.splitlines()[0] if output else "UNKNOWN"
    except Exception as exc:
        return f"UNAVAILABLE: {type(exc).__name__}: {exc}"


def check_program():
    path = FILES["signal_program"]
    if not path.is_file():
        return {"status": "MISSING", "detail": str(path)}
    root = ET.parse(path).getroot()
    outcomes = {}
    ok = True
    for agent, tls in EXPECTED_TLS.items():
        logic = next((element for element in root.findall("tlLogic")
                      if element.get("id") == tls and element.get("programID") == "rl_multi_smoke"), None)
        actual = [p.get("state") for p in logic.findall("phase")] if logic is not None else []
        good = actual == EXPECTED_STATES[agent]
        outcomes[agent] = {"tls": tls, "match": good, "states": actual}
        ok = ok and good
    return {"status": "PASS" if ok else "FAIL", "agents": outcomes}


def check_movement_csv():
    path = FILES["pressure_movements"]
    if not path.is_file():
        return {"status": "MISSING", "detail": str(path)}
    data = {agent: set() for agent in EXPECTED_TLS}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            agent = row.get("agent")
            if agent in data:
                data[agent].add((row["incoming_lane"], row["outgoing_lane"]))
    counts = {agent: len(v) for agent, v in data.items()}
    return {"status": "PASS" if all(n == 7 for n in counts.values()) else "FAIL",
            "unique_movement_counts": counts}


def audit_models():
    results = {}
    any_fail = False
    for name, (path, expected_dim, expected_beta) in CHECKPOINTS.items():
        entry = {
            "path": str(path.relative_to(ROOT)),
            "exists": path.is_file(),
            "expected_observation_dim": expected_dim,
            "expected_pilot_beta": expected_beta,
        }
        if not path.is_file():
            entry["status"] = "MISSING"
            any_fail = True
            results[name] = entry
            continue
        entry["sha256"] = sha256_file(path)
        metadata_path = path.parent / "training_metadata.json"
        if metadata_path.exists():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                entry["training_metadata"] = {
                    "train_seed": metadata.get("train_seed"),
                    "total_timesteps": metadata.get("total_timesteps"),
                    "observation_dim": metadata.get("observation_dim"),
                    "include_neighbor_obs": metadata.get("include_neighbor_obs"),
                    "pressure_beta": metadata.get("pressure_beta"),
                }
                entry["training_metadata_sha256"] = sha256_file(metadata_path)
            except Exception as exc:
                entry["metadata_read_error"] = str(exc)
        else:
            entry["metadata_note"] = "NOT_FOUND; historical training provenance incomplete"

        try:
            model = PPO.load(str(path), device="cpu")
            observed_dim = tuple(model.observation_space.shape)
            action_n = getattr(model.action_space, "n", None)
            entry["model"] = {
                "observation_shape": observed_dim,
                "action_n": int(action_n) if action_n is not None else None,
                "n_steps": int(model.n_steps),
                "batch_size": int(model.batch_size),
                "n_epochs": int(model.n_epochs),
                "gamma": float(model.gamma),
                "gae_lambda": float(model.gae_lambda),
                "parameter_count": int(sum(p.numel() for p in model.policy.parameters())),
            }
            good = observed_dim == (expected_dim,) and action_n == 2
            m = entry.get("training_metadata")
            if m is not None:
                good = good and m["observation_dim"] in (None, expected_dim)
                good = good and m["pressure_beta"] in (None, expected_beta)
            entry["status"] = "PASS" if good else "FAIL"
        except Exception as exc:
            entry["status"] = "FAIL"
            entry["model_error"] = f"{type(exc).__name__}: {exc}"
        any_fail = any_fail or entry["status"] != "PASS"
        results[name] = entry
    return results, any_fail


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 89)
    print("STEP 5.16 — FOUR-VARIANT FORMAL EXPERIMENT PREFLIGHT")
    print("=" * 89)

    file_report = {}
    missing = []
    for name, path in FILES.items():
        exists = path.is_file()
        file_report[name] = {
            "path": str(path.relative_to(ROOT)),
            "exists": exists,
            "sha256": sha256_file(path) if exists else None,
        }
        if not exists:
            missing.append(name)
        print(f"{'PASS' if exists else 'MISSING':<8} FILE  {name}: {path.name}")

    phase = check_program()
    movements = check_movement_csv()
    print(f"{phase['status']:<8} SIGNAL PROGRAM: A2/A3/A4 phase-state match")
    print(f"{movements['status']:<8} MOVEMENTS: {movements.get('unique_movement_counts', {})}")

    models, model_fail = audit_models()
    for name, result in models.items():
        dim = result.get("model", {}).get("observation_shape")
        params = result.get("model", {}).get("parameter_count")
        print(f"{result['status']:<8} MODEL {name:<7} obs={dim} params={params}")

    software = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "sumo": sumo_version(),
        "stable-baselines3": version("stable-baselines3"),
        "gymnasium": version("gymnasium"),
        "pettingzoo": version("pettingzoo"),
        "supersuit": version("supersuit"),
        "torch": version("torch"),
        "numpy": version("numpy"),
    }

    report = {
        "report_generated_utc": datetime.now(timezone.utc).isoformat(),
        "report_kind": "READ_ONLY_PREFLIGHT; NOT FINAL PROTOCOL APPROVAL",
        "software": software,
        "file_fingerprints": file_report,
        "signal_program": phase,
        "pressure_movement_audit": movements,
        "checkpoints": models,
        "formal_protocol_blockers": BLOCKERS,
        "proposed_plan": PLAN_DRAFT,
        "historical_training_source_hash_warning": (
            "Current code checksums are captured now, but historical training-time "
            "source checksums were not recorded in all pilot checkpoint metadata. "
            "Do not claim that historical source and current source are identical."
        ),
    }
    json_path = OUT / "pilot_preflight_report.json"
    draft_path = OUT / "formal_protocol_DRAFT.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    draft_path.write_text(json.dumps(PLAN_DRAFT, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nBLOCKERS BEFORE FORMAL TRAINING (DO NOT MARK PASS):")
    for item in BLOCKERS:
        print(f"  - {item['id']}: {item['detail']}")
    print("\nSaved:", json_path)
    print("Saved:", draft_path)

    pilot_ok = not missing and phase["status"] == "PASS" and movements["status"] == "PASS" and not model_fail
    if pilot_ok:
        print("PILOT ARTIFACT CHECK: PASS")
    else:
        print("PILOT ARTIFACT CHECK: REQUIRES REVIEW")
    print("FORMAL EXPERIMENT STATUS: NOT YET FROZEN")
    print("STEP 5.16 PREFLIGHT COMPLETED")


if __name__ == "__main__":
    main()
