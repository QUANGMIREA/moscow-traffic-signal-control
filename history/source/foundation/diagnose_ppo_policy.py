
from pathlib import Path
from collections import Counter
import csv

from stable_baselines3 import PPO
from single_tls_env import SingleTLSEnv

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT / "04_Experiments"
    / "ppo_q_single_tls_pilot"
)

MODEL_FILE = OUTPUT / "ppo_q_smoke.zip"

if not MODEL_FILE.exists():
    raise FileNotFoundError(MODEL_FILE)

model = PPO.load(str(MODEL_FILE), device="cpu")

SEEDS = [123, 456, 789]
POLICIES = [
    "KEEP_ONLY",
    "ALWAYS_SWITCH",
    "PPO_Q",
]

results = []

def run_policy(policy_name, seed):
    env = SingleTLSEnv(
        episode_seconds=3600,
        decision_interval=5,
        demand_scale=4.0,
    )

    actions = Counter()
    outcomes = Counter()

    total_reward = 0.0
    steps = 0

    try:
        obs, info = env.reset(seed=seed)

        while True:
            if policy_name == "KEEP_ONLY":
                action = 0

            elif policy_name == "ALWAYS_SWITCH":
                action = 1

            elif policy_name == "PPO_Q":
                predicted, _ = model.predict(
                    obs, deterministic=True
                )
                action = int(predicted)

            else:
                raise ValueError(policy_name)

            actions[action] += 1

            (
                obs,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action)

            total_reward += float(reward)
            steps += 1

            # Results from every simulated second.
            outcomes.update(
                info["control_outcomes"]
            )

            if terminated or truncated:
                break

        if steps != 720:
            raise RuntimeError(
                f"Expected 720 steps, got {steps}"
            )

        return {
            "policy": policy_name,
            "seed": seed,
            "total_reward": round(
                total_reward, 6
            ),
            "keep_actions": actions[0],
            "switch_actions": actions[1],
            "accepted_switches": outcomes[
                "agent_switch"
            ],
            "rejected_min_green": outcomes[
                "rejected_min_green"
            ],
            "yellow_auto_steps": outcomes[
                "yellow_auto"
            ],
            "forced_max_green": outcomes[
                "forced_max_green"
            ],
            "phase_transitions": info[
                "transition_count"
            ],
        }

    finally:
        env.close()


print("=" * 85)
print("PPO-Q POLICY DIAGNOSTICS")
print("=" * 85)

for seed in SEEDS:
    print(f"\nSEED {seed}")

    for policy in POLICIES:
        row = run_policy(policy, seed)
        results.append(row)

        print(
            f"{policy:<14}"
            f" reward={row['total_reward']:>10.5f}"
            f" | keep={row['keep_actions']:>3}"
            f" | switch={row['switch_actions']:>3}"
            f" | accepted={row['accepted_switches']:>3}"
            f" | rejected={row['rejected_min_green']:>3}"
            f" | forced={row['forced_max_green']:>3}"
            f" | transitions={row['phase_transitions']:>3}"
        )

OUTPUT.mkdir(parents=True, exist_ok=True)

path = OUTPUT / "policy_diagnostics.csv"

with path.open(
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

print("\nSaved:", path)
print("POLICY DIAGNOSTICS COMPLETED")
