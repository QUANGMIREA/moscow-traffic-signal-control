from seeded_sb3_wrapper import SeededSB3VecEnvWrapper
from pathlib import Path
from collections import Counter
import csv

import numpy as np
import torch
import supersuit as ss

from stable_baselines3 import PPO

from multi_tls_parallel_env import MoscowTLSParallelEnv


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT / "04_Experiments"
    / "multi_agent_design"
    / "shared_ppo_q_pilot"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

TRAIN_SEED = 42
EVAL_SEED = 123

EPISODE_SECONDS = 3600
DEMAND_SCALE = 4.0
DECISION_INTERVAL = 5

# Integration smoke training, not convergence study.
TOTAL_TIMESTEPS = 6144

AGENTS = ["A2", "A3", "A4"]

torch.set_num_threads(1)

print("=" * 80)
print("PARAMETER-SHARING PPO-Q PILOT")
print("=" * 80)

# --------------------------------------------------
# 1. Build a shared-policy vector environment
# --------------------------------------------------

parallel_env = MoscowTLSParallelEnv(
    episode_seconds=EPISODE_SECONDS,
    decision_interval=DECISION_INTERVAL,
    demand_scale=DEMAND_SCALE,
)


# PettingZoo ParallelEnv -> Gymnasium-style VecEnv
vec_env = ss.pettingzoo_env_to_vec_env_v1(
    parallel_env
)

# One SUMO instance, containing three agent slots.
gym_vec_env = ss.concat_vec_envs_v1(
    vec_env,
    num_vec_envs=1,
    num_cpus=0,
    base_class="gymnasium",
)

# Add SB3 compatibility and reproducible seeding.
vec_env = SeededSB3VecEnvWrapper(
    gym_vec_env
)


if vec_env.num_envs != len(AGENTS):
    raise RuntimeError(
        "Wrong number of vector agent slots"
    )

print("Shared policy agents:", AGENTS)
print("VecEnv size:", vec_env.num_envs)
print("Observation:", vec_env.observation_space)
print("Action:", vec_env.action_space)

# --------------------------------------------------
# 2. Train ONE PPO model on all three agents
# --------------------------------------------------

model = PPO(
    policy="MlpPolicy",
    env=vec_env,
    learning_rate=3e-4,
    n_steps=256,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    policy_kwargs={
        "net_arch": {
            "pi": [64, 64],
            "vf": [64, 64],
        },
        "activation_fn": torch.nn.Tanh,
    },
    seed=TRAIN_SEED,
    device="cpu",
    verbose=1,
)

model_path = OUTPUT / "shared_ppo_q_smoke.zip"

try:
    print("\nSHARED PPO TRAINING STARTED")

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=False,
    )

    model.save(str(model_path))

    print("\nMODEL SAVED:", model_path)

finally:
    vec_env.close()

# --------------------------------------------------
# 3. Evaluate the trained model against
#    two simple diagnostic control rules.
# --------------------------------------------------

def evaluate(policy_name, seed):
    env = MoscowTLSParallelEnv(
        episode_seconds=EPISODE_SECONDS,
        decision_interval=DECISION_INTERVAL,
        demand_scale=DEMAND_SCALE,
    )

    reward_totals = {
        agent: 0.0 for agent in AGENTS
    }

    switch_counts = Counter()
    steps = 0

    try:
        observations, _ = env.reset(seed=seed)

        while env.agents:
            actions = {}

            for agent in AGENTS:
                if policy_name == "KEEP_ONLY":
                    action = 0

                elif policy_name == "ALWAYS_SWITCH":
                    action = 1

                elif policy_name == "SHARED_PPO_Q":
                    predicted, _ = model.predict(
                        observations[agent],
                        deterministic=True,
                    )
                    action = int(predicted)

                else:
                    raise ValueError(policy_name)

                actions[agent] = action

                if action == 1:
                    switch_counts[agent] += 1

            (
                observations,
                rewards,
                terminations,
                truncations,
                infos,
            ) = env.step(actions)

            steps += 1

            for agent in AGENTS:
                if not np.isfinite(rewards[agent]):
                    raise RuntimeError(
                        f"Non-finite reward: {agent}"
                    )

                reward_totals[agent] += float(
                    rewards[agent]
                )

            if any(terminations.values()):
                raise RuntimeError(
                    "Unexpected early termination"
                )

        if steps != 720:
            raise RuntimeError(
                f"Expected 720 decisions, got {steps}"
            )

        results = []

        for agent in AGENTS:
            results.append({
                "policy": policy_name,
                "seed": seed,
                "agent": agent,
                "total_reward": round(
                    reward_totals[agent], 6
                ),
                "mean_reward": round(
                    reward_totals[agent] / steps,
                    6,
                ),
                "requested_switches":
                    switch_counts[agent],
                "accepted_switches":
                    infos[agent]["accepted_switches"],
                "forced_switches":
                    infos[agent]["forced_switches"],
                "phase_transitions":
                    infos[agent]["transitions"],
            })

        return results

    finally:
        env.close()


print("\n" + "=" * 80)
print("SHARED PPO-Q EVALUATION")
print("=" * 80)

rows = []

for policy in [
    "KEEP_ONLY",
    "ALWAYS_SWITCH",
    "SHARED_PPO_Q",
]:
    policy_results = evaluate(
        policy,
        EVAL_SEED,
    )

    rows.extend(policy_results)

    print(f"\n{policy}")

    for row in policy_results:
        print(
            f"  {row['agent']} "
            f"| reward={row['total_reward']:>10.5f}"
            f" | switch={row['requested_switches']:>3}"
            f" | accepted={row['accepted_switches']:>3}"
            f" | forced={row['forced_switches']:>3}"
        )

csv_path = OUTPUT / "shared_ppo_q_evaluation.csv"

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8-sig",
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(rows[0]),
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nSaved:", csv_path)
print("PARAMETER-SHARING PPO-Q PILOT COMPLETED")
