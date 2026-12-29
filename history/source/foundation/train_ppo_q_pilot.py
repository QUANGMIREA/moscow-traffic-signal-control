
from pathlib import Path
import csv

import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from single_tls_env import SingleTLSEnv


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT / "04_Experiments"
    / "ppo_q_single_tls_pilot"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

TRAIN_SEED = 42
EVAL_SEEDS = [123, 456, 789]

EPISODE_SECONDS = 3600
DECISION_INTERVAL = 5
DEMAND_SCALE = 4.0

# Integration test only, not a converged model.
TOTAL_TIMESTEPS = 4096

torch.set_num_threads(1)

print("=" * 72)
print("PPO-Q SINGLE TLS PILOT")
print("=" * 72)

print("Controlled TLS: 267758239")
print("Demand scale:", DEMAND_SCALE)
print("Episode seconds:", EPISODE_SECONDS)
print("Training RL steps:", TOTAL_TIMESTEPS)

# --------------------------------------------------
# 1. TRAIN
# --------------------------------------------------

train_env = Monitor(
    SingleTLSEnv(
        episode_seconds=EPISODE_SECONDS,
        decision_interval=DECISION_INTERVAL,
        demand_scale=DEMAND_SCALE,
    ),
    filename=str(OUTPUT / "train_monitor.csv"),
)

model = PPO(
    policy="MlpPolicy",
    env=train_env,
    learning_rate=3e-4,
    n_steps=512,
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

try:
    print("\nTRAINING STARTED")

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=False,
    )

    model_path = OUTPUT / "ppo_q_smoke.zip"
    model.save(str(model_path))

    print("\nMODEL SAVED:", model_path)

finally:
    # Close the training SUMO process before
    # starting any evaluation SUMO process.
    train_env.close()


# --------------------------------------------------
# 2. EVALUATE SEQUENTIALLY
# --------------------------------------------------

def evaluate_one(policy_name, seed):
    env = SingleTLSEnv(
        episode_seconds=EPISODE_SECONDS,
        decision_interval=DECISION_INTERVAL,
        demand_scale=DEMAND_SCALE,
    )

    total_reward = 0.0
    steps = 0
    action_0 = 0
    action_1 = 0

    try:
        obs, info = env.reset(seed=seed)

        while True:
            if policy_name == "PPO_Q":
                action, _ = model.predict(
                    obs, deterministic=True
                )
                action = int(action)

            elif policy_name == "KEEP_ONLY":
                action = 0

            else:
                raise ValueError(policy_name)

            if action == 0:
                action_0 += 1
            else:
                action_1 += 1

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if not np.isfinite(reward):
                raise RuntimeError("Non-finite reward")

            total_reward += float(reward)
            steps += 1

            if terminated or truncated:
                break

        return {
            "policy": policy_name,
            "seed": seed,
            "rl_steps": steps,
            "total_reward": round(total_reward, 5),
            "mean_reward_per_step": round(
                total_reward / steps, 6
            ),
            "keep_actions": action_0,
            "switch_actions": action_1,
            "phase_transitions": info[
                "transition_count"
            ],
        }

    finally:
        env.close()


results = []

print("\n" + "=" * 72)
print("EVALUATION — SAME DEMAND AND SUMO SEEDS")
print("=" * 72)

for seed in EVAL_SEEDS:
    for policy in ["KEEP_ONLY", "PPO_Q"]:
        result = evaluate_one(policy, seed)
        results.append(result)

        print(
            f"Policy={policy:<9} | "
            f"seed={seed} | "
            f"reward={result['total_reward']:>10.5f} | "
            f"switch={result['switch_actions']:>3} | "
            f"transitions={result['phase_transitions']}"
        )

output_csv = OUTPUT / "pilot_policy_comparison.csv"

with output_csv.open(
    "w",
    encoding="utf-8-sig",
    newline="",
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0]),
    )

    writer.writeheader()
    writer.writerows(results)

print("\nSaved:", output_csv)
print("PPO-Q PILOT COMPLETED")
