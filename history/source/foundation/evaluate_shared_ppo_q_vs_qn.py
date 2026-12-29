"""Paired 3-seed network evaluation of PPO-Q vs PPO-QN and two heuristics.

Place in PROJECT_ROOT/tests/. Loads saved models; never retrains or overwrites them.
Scores rewards during 0-3600 s and network tripinfo through 4200 s.
"""
from pathlib import Path
from statistics import mean
import csv
import xml.etree.ElementTree as ET

import numpy as np
import traci
from stable_baselines3 import PPO
from multi_tls_parallel_env import MoscowTLSParallelEnv

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "04_Experiments" / "multi_agent_design"
Q_MODEL = BASE / "shared_ppo_q_pilot" / "shared_ppo_q_smoke.zip"
QN_MODEL = BASE / "shared_ppo_qn_pilot" / "shared_ppo_qn_smoke.zip"
OUT = BASE / "shared_ppo_qn_pilot" / "network_evaluation"
OUT.mkdir(parents=True, exist_ok=True)

AGENTS = ("A2", "A3", "A4")
SEEDS = (123, 456, 789)
POLICIES = ("KEEP_ONLY", "ALWAYS_SWITCH", "SHARED_PPO_Q", "SHARED_PPO_QN")
DEMAND_END = 3600
SIM_END = 4200


def tripinfo_summary(path):
    trips = ET.parse(path).getroot().findall("tripinfo")

    def avg(attribute):
        values = [float(t.get(attribute)) for t in trips if t.get(attribute) is not None]
        return mean(values) if values else float("nan")

    return {
        "completed_trips": len(trips),
        "mean_duration_s": avg("duration"),
        "mean_waiting_s": avg("waitingTime"),
        "mean_time_loss_s": avg("timeLoss"),
        "mean_depart_delay_s": avg("departDelay"),
    }


def evaluate(policy, seed, models):
    neighbor_mode = policy == "SHARED_PPO_QN"
    trip_path = OUT / f"tripinfo_{policy}_seed{seed}.xml"
    env = MoscowTLSParallelEnv(
        episode_seconds=SIM_END,
        decision_interval=5,
        demand_scale=4.0,
        min_green=10,
        max_green=30,
        include_neighbor_obs=neighbor_mode,
        tripinfo_output=trip_path,
    )

    reward_3600 = {a: 0.0 for a in AGENTS}
    requested = {a: 0 for a in AGENTS}
    counts_total = {"departed": 0, "arrived": 0, "teleports": 0}
    arrived_3600 = None
    remaining_3600 = None
    steps = 0

    try:
        observations, _ = env.reset(seed=seed)
        expected_dim = 32 if neighbor_mode else 18
        assert all(observations[a].shape == (expected_dim,) for a in AGENTS)

        while env.agents:
            if policy == "KEEP_ONLY":
                actions = {a: 0 for a in AGENTS}
            elif policy == "ALWAYS_SWITCH":
                actions = {a: 1 for a in AGENTS}
            else:
                # One shared policy processes all three agents in a batch.
                batch_obs = np.stack([observations[a] for a in AGENTS])
                output, _ = models[policy].predict(batch_obs, deterministic=True)
                actions = {a: int(output[i]) for i, a in enumerate(AGENTS)}

            for agent in AGENTS:
                requested[agent] += actions[agent]

            observations, rewards, terminations, truncations, infos = env.step(actions)
            steps += 1
            if any(terminations.values()):
                raise RuntimeError(f"Unexpected termination for {policy} seed={seed}")

            counts = infos["A2"]["traffic_counts"]
            for key in counts_total:
                counts_total[key] += counts[key]

            now = int(infos["A2"]["sim_time"])
            if now <= DEMAND_END:
                for agent in AGENTS:
                    if not np.isfinite(rewards[agent]):
                        raise RuntimeError(f"Nonfinite reward {policy} {agent} seed={seed}")
                    reward_3600[agent] += float(rewards[agent])
            if now == DEMAND_END:
                arrived_3600 = counts_total["arrived"]
                remaining_3600 = traci.simulation.getMinExpectedNumber()

        remaining_4200 = traci.simulation.getMinExpectedNumber()
        if steps != SIM_END // 5:
            raise RuntimeError(f"Unexpected episode length: {steps}")
        if arrived_3600 is None:
            raise RuntimeError("Missing 3600-second checkpoint")

        row = {
            "policy": policy,
            "seed": seed,
            "arrived_3600": arrived_3600,
            "arrived_4200": counts_total["arrived"],
            "departed_4200": counts_total["departed"],
            "remaining_3600": remaining_3600,
            "remaining_4200": remaining_4200,
            "teleports_4200": counts_total["teleports"],
        }
        for agent in AGENTS:
            row[f"{agent}_reward_3600"] = round(reward_3600[agent], 6)
            row[f"{agent}_requested_4200"] = requested[agent]
            row[f"{agent}_accepted_4200"] = infos[agent]["accepted_switches"]
            row[f"{agent}_forced_4200"] = infos[agent]["forced_switches"]

    finally:
        env.close()

    row.update(tripinfo_summary(trip_path))
    if row["completed_trips"] != row["arrived_4200"]:
        raise RuntimeError(
            f"Tripinfo/TraCI arrival mismatch for {policy}, seed={seed}: "
            f"{row['completed_trips']} != {row['arrived_4200']}"
        )
    return row


def main():
    for path in (Q_MODEL, QN_MODEL):
        if not path.is_file():
            raise FileNotFoundError(f"Missing trained PPO model: {path}")

    models = {
        "SHARED_PPO_Q": PPO.load(str(Q_MODEL), device="cpu"),
        "SHARED_PPO_QN": PPO.load(str(QN_MODEL), device="cpu"),
    }
    assert models["SHARED_PPO_Q"].observation_space.shape == (18,)
    assert models["SHARED_PPO_QN"].observation_space.shape == (32,)

    rows = []
    print("=" * 100)
    print("SHARED PPO-Q vs PPO-QN NETWORK EVALUATION")
    print("=" * 100)
    for seed in SEEDS:
        print(f"\nSEED {seed}", flush=True)
        for policy in POLICIES:
            row = evaluate(policy, seed, models)
            rows.append(row)
            print(
                f"{policy:<15} | arrived={row['arrived_4200']:>4}"
                f" | remaining={row['remaining_4200']:>3}"
                f" | teleports={row['teleports_4200']:>3}"
                f" | travel={row['mean_duration_s']:>7.2f}s"
                f" | waiting={row['mean_waiting_s']:>7.2f}s"
                f" | timeLoss={row['mean_time_loss_s']:>7.2f}s",
                flush=True,
            )

    csv_path = OUT / "shared_q_vs_qn_network_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nMEAN ACROSS SEEDS")
    for policy in POLICIES:
        subset = [r for r in rows if r["policy"] == policy]
        print(
            f"{policy:<15} | travel={mean(r['mean_duration_s'] for r in subset):.3f}s"
            f" | waiting={mean(r['mean_waiting_s'] for r in subset):.3f}s"
            f" | timeLoss={mean(r['mean_time_loss_s'] for r in subset):.3f}s"
        )

    print("\nSaved:", csv_path)
    print("SHARED Q vs QN EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
