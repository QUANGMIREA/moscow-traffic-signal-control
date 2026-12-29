
from pathlib import Path
from collections import Counter
from statistics import mean
import csv
import xml.etree.ElementTree as ET

import numpy as np
import traci
from stable_baselines3 import PPO

from multi_tls_parallel_env import MoscowTLSParallelEnv


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT / "04_Experiments"
    / "multi_agent_design"
    / "shared_ppo_q_pilot"
    / "network_evaluation"
)

MODEL_PATH = (
    OUTPUT.parent / "shared_ppo_q_smoke.zip"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

AGENTS = ["A2", "A3", "A4"]
SEEDS = [123, 456, 789]

POLICIES = [
    "KEEP_ONLY",
    "ALWAYS_SWITCH",
    "SHARED_PPO_Q",
]

DEMAND_SCALE = 4.0
DEMAND_END = 3600
SIM_END = 4200

model = PPO.load(str(MODEL_PATH), device="cpu")


def read_tripinfo(path):
    root = ET.parse(path).getroot()
    trips = root.findall("tripinfo")

    def average(field):
        values = [
            float(t.attrib[field])
            for t in trips
            if field in t.attrib
        ]
        return mean(values) if values else float("nan")

    return {
        "completed_trips": len(trips),
        "mean_duration_s": average("duration"),
        "mean_waiting_s": average("waitingTime"),
        "mean_time_loss_s": average("timeLoss"),
        "mean_depart_delay_s": average("departDelay"),
    }


def evaluate(policy, seed):
    trip_path = OUTPUT / (
        f"tripinfo_{policy}_seed{seed}.xml"
    )

    env = MoscowTLSParallelEnv(
        episode_seconds=SIM_END,
        decision_interval=5,
        demand_scale=DEMAND_SCALE,
        tripinfo_output=trip_path,
    )

    reward_3600 = Counter()
    action_switches = Counter()
    totals = Counter()

    arrived_3600 = None
    remaining_3600 = None
    remaining_4200 = None

    steps = 0

    try:
        observations, _ = env.reset(seed=seed)

        while env.agents:
            actions = {}

            for agent in AGENTS:
                if policy == "KEEP_ONLY":
                    action = 0

                elif policy == "ALWAYS_SWITCH":
                    action = 1

                elif policy == "SHARED_PPO_Q":
                    prediction, _ = model.predict(
                        observations[agent],
                        deterministic=True,
                    )
                    action = int(prediction)

                else:
                    raise ValueError(policy)

                actions[agent] = action

                if action == 1:
                    action_switches[agent] += 1

            (
                observations,
                rewards,
                terminations,
                truncations,
                infos,
            ) = env.step(actions)

            steps += 1

            # All agents use the same SUMO instance.
            # Read network counts from ONE info entry.
            counts = infos["A2"]["traffic_counts"]
            totals.update(counts)

            now = int(infos["A2"]["sim_time"])

            if now <= DEMAND_END:
                for agent in AGENTS:
                    if not np.isfinite(rewards[agent]):
                        raise RuntimeError(
                            f"Non-finite reward: {agent}"
                        )

                    reward_3600[agent] += float(
                        rewards[agent]
                    )

            if now == DEMAND_END:
                arrived_3600 = totals["arrived"]
                remaining_3600 = (
                    traci.simulation.getMinExpectedNumber()
                )

            if any(terminations.values()):
                raise RuntimeError(
                    "Unexpected early termination"
                )

        remaining_4200 = (
            traci.simulation.getMinExpectedNumber()
        )

        if steps != SIM_END // 5:
            raise RuntimeError(
                f"Unexpected RL steps: {steps}"
            )

        results = {
            "policy": policy,
            "seed": seed,
            "arrived_3600": arrived_3600,
            "arrived_4200": totals["arrived"],
            "departed_4200": totals["departed"],
            "remaining_3600": remaining_3600,
            "remaining_4200": remaining_4200,
            "teleports_4200": totals["teleports"],
        }

        for agent in AGENTS:
            results[f"{agent}_reward_3600"] = round(
                reward_3600[agent], 5
            )
            results[f"{agent}_switch_requests_4200"] = (
                action_switches[agent]
            )
            results[f"{agent}_accepted_4200"] = (
                infos[agent]["accepted_switches"]
            )
            results[f"{agent}_forced_4200"] = (
                infos[agent]["forced_switches"]
            )

    finally:
        env.close()

    metrics = read_tripinfo(trip_path)
    results.update(metrics)

    if (
        results["completed_trips"]
        != results["arrived_4200"]
    ):
        raise RuntimeError(
            f"Tripinfo/TraCI arrival mismatch: "
            f"{policy}, seed={seed}"
        )

    return results


rows = []

print("=" * 100)
print("SHARED PPO-Q NETWORK EVALUATION")
print("=" * 100)

for seed in SEEDS:
    print(f"\nSEED {seed}", flush=True)

    for policy in POLICIES:
        row = evaluate(policy, seed)
        rows.append(row)

        print(
            f"{policy:<14}"
            f" | arrived={row['arrived_4200']:>4}"
            f" | remaining={row['remaining_4200']:>4}"
            f" | teleports={row['teleports_4200']:>3}"
            f" | travel={row['mean_duration_s']:>7.2f}s"
            f" | waiting={row['mean_waiting_s']:>7.2f}s"
            f" | timeLoss={row['mean_time_loss_s']:>7.2f}s",
            flush=True,
        )

csv_path = OUTPUT / "shared_network_summary.csv"

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8-sig",
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nSaved:", csv_path)
print("SHARED NETWORK EVALUATION COMPLETED")
