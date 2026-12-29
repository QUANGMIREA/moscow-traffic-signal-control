"""Step 5.19a -- smoke-test FIXED TIME and signed phase-pressure baselines.

Run from project root:
    .\\.venv\\Scripts\\python.exe tests\\test_baseline_controllers.py

Uses only the TRAIN demand_seed 51001, SUMO seed 2028, 600 seconds.
Never accesses held-out test routes or evaluates models for selection.
"""

from pathlib import Path
from collections import Counter
from hashlib import sha256
import csv
import json

import numpy as np
import traci

from multi_tls_parallel_env import MoscowTLSParallelEnv
from baseline_controllers import FixedTime, SignedPhasePressure, AGENTS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "03_SUMO_Network" / "demand_splits_v1"
MANIFEST = DATA / "demand_manifest.csv"
MOVEMENTS = ROOT / "04_Experiments" / "multi_agent_design" / "pressure_audit" / "green_phase_movements.csv"
OUTPUT = ROOT / "04_Experiments" / "multi_agent_design" / "baseline_pilot"
SUMO_SEED = 2028
DURATION = 600


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def training_route():
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    item = next((r for r in rows if r["split"] == "train" and r["demand_seed"] == "51001"), None)
    if item is None:
        raise RuntimeError("TRAIN seed 51001 not found in manifest")
    route = ROOT / item["route_file"]
    if not route.is_file() or digest(route) != item["sha256"]:
        raise RuntimeError("TRAIN route missing or SHA256 mismatch")
    return route


def run(policy_name, policy, route):
    env = MoscowTLSParallelEnv(
        route_file=route,
        episode_seconds=DURATION,
        decision_interval=5,
        min_green=10,
        max_green=30,
        demand_scale=4.0,
        include_neighbor_obs=False,
        pressure_beta=0.0,
        enforce_action_masks=True,
    )
    mask_types = {a: Counter() for a in AGENTS}
    events = {a: Counter() for a in AGENTS}
    reward_sum = {a: 0.0 for a in AGENTS}
    arrival = departure = teleport = 0
    steps = 0
    try:
        _, _ = env.reset(seed=SUMO_SEED)
        if hasattr(policy, "initialize"):
            policy.initialize(env)
        while env.agents:
            actions = {}
            for agent in AGENTS:
                mask = env.action_masks(agent)
                mask_types[agent][str(tuple(bool(x) for x in mask))] += 1
                decision = policy.action(env, agent)
                assert bool(mask[decision]), (agent, decision, mask)
                actions[agent] = decision
            _, rewards, terminations, truncations, info = env.step(actions)
            steps += 1
            counts = info["A2"]["traffic_counts"]
            departure += counts["departed"]
            arrival += counts["arrived"]
            teleport += counts["teleports"]
            for a in AGENTS:
                reward_sum[a] += float(rewards[a])
                events[a].update(info[a]["outcomes"])
                assert np.isfinite(rewards[a])
                assert info[a]["rejected_switches"] == 0, (a, info[a])
                assert "forced_max_green" not in info[a]["outcomes"][1:], (a, info[a])
            assert not any(terminations.values())
        remaining = int(traci.simulation.getMinExpectedNumber())
        assert steps == DURATION // 5
        assert all(truncations.values())
        print(f"{policy_name} | ticks={steps} | departed={departure} | arrived={arrival} | remaining={remaining} | teleports={teleport}")
        for a in AGENTS:
            print(f"  {a} | reward={reward_sum[a]:.5f} | masks={dict(mask_types[a])} | accepted={info[a]['accepted_switches']} | forced={info[a]['forced_switches']} | rejected={info[a]['rejected_switches']}")
            assert events[a]["rejected_min_green"] == 0
        return {
            "controller": policy_name,
            "demand_split": "train", "demand_seed": 51001, "sumo_seed": SUMO_SEED,
            "time_seconds": DURATION, "departed": departure, "arrived": arrival,
            "remaining": remaining, "teleports": teleport,
            "per_agent_queue_reward": reward_sum,
            "per_agent_masks": {a: dict(mask_types[a]) for a in AGENTS},
            "per_agent_events": {a: dict(events[a]) for a in AGENTS},
        }
    finally:
        env.close()


def main():
    print("=" * 92)
    print("STEP 5.19a — BASELINE CONTROLLER SMOKE TEST (TRAIN ONLY)")
    print("=" * 92)
    route = training_route()
    print("Route:", route)
    print("SHA256:", digest(route))
    print("Policy rules: shared phase program, same action masks, min=10s, max=30s")
    print("Note: MP uses unit-weight SIGNED PHASE pressure, NOT PPO's absolute pressure reward")
    checks = [
        ("FIXED_TIME_20_20", FixedTime(20, 20)),
        ("SIGNED_PHASE_MP_0", SignedPhasePressure(MOVEMENTS, hysteresis=0.0)),
    ]
    results = [run(name, policy, route) for name, policy in checks]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out = OUTPUT / "baseline_smoke_train51001.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", out)
    print("PASS: two baseline controllers obey masked phase-manager actions")
    print("PASS: one SUMO instance and the same train route for both controllers")
    print("STEP 5.19a BASELINE SMOKE TEST COMPLETED")


if __name__ == "__main__":
    main()
