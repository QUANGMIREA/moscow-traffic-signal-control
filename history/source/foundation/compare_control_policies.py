
from pathlib import Path
from collections import defaultdict, Counter
import csv

import traci
from stable_baselines3 import PPO

from single_tls_env import SingleTLSEnv


ROOT = Path(__file__).resolve().parents[1]

MOVEMENTS = (
    ROOT / "03_SUMO_Network"
    / "validation"
    / "tls_lane_movements.csv"
)

OUTPUT = (
    ROOT / "04_Experiments"
    / "ppo_q_single_tls_pilot"
)

MODEL = OUTPUT / "ppo_q_smoke.zip"

SEEDS = [123, 456, 789]
POLICIES = [
    "KEEP_ONLY",
    "SWITCH_AT_20",
    "ALWAYS_SWITCH",
    "PPO_Q",
]

if not MOVEMENTS.is_file():
    raise FileNotFoundError(MOVEMENTS)

if not MODEL.is_file():
    raise FileNotFoundError(MODEL)

# Unique incoming lanes for each physical junction.
junction_lanes = defaultdict(set)

with MOVEMENTS.open(
    "r", encoding="utf-8-sig", newline=""
) as f:
    for row in csv.DictReader(f):
        junction_lanes[row["junction"]].add(
            row["incoming_lane"]
        )

if set(junction_lanes) != {"J1", "J2", "J3", "J4"}:
    raise RuntimeError(
        "Unexpected junction mapping"
    )

model = PPO.load(str(MODEL), device="cpu")


def evaluate(policy_name, seed):
    env = SingleTLSEnv(
        episode_seconds=3600,
        decision_interval=5,
        demand_scale=4.0,
    )

    outcome_counts = Counter()
    traffic_counts = Counter()
    queue_sums = defaultdict(float)

    actions = Counter()
    reward_sum = 0.0
    steps = 0

    try:
        obs, _ = env.reset(seed=seed)

        available = set(traci.lane.getIDList())

        for junction, lanes in junction_lanes.items():
            missing = lanes - available
            if missing:
                raise RuntimeError(
                    f"{junction} missing lanes: {missing}"
                )

        while True:
            if policy_name == "KEEP_ONLY":
                action = 0

            elif policy_name == "ALWAYS_SWITCH":
                action = 1

            elif policy_name == "SWITCH_AT_20":
                action = int(
                    env.manager.phase() in (0, 2)
                    and env.manager.elapsed_green() >= 20
                )

            elif policy_name == "PPO_Q":
                predicted, _ = model.predict(
                    obs, deterministic=True
                )
                action = int(predicted)

            else:
                raise ValueError(policy_name)

            actions[action] += 1

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            steps += 1
            reward_sum += float(reward)

            outcome_counts.update(
                info["control_outcomes"]
            )

            traffic_counts.update(
                info["traffic_counts"]
            )

            # Snapshot every 5 simulated seconds.
            # Each incoming lane is counted once.
            for junction, lanes in junction_lanes.items():
                queue_sums[junction] += sum(
                    traci.lane.getLastStepHaltingNumber(lane)
                    for lane in lanes
                )

            if terminated or truncated:
                break

        if steps != 720:
            raise RuntimeError(
                f"Expected 720 decisions; got {steps}"
            )

        row = {
            "policy": policy_name,
            "seed": seed,
            "reward": round(reward_sum, 5),
            "keep_actions": actions[0],
            "switch_actions": actions[1],
            "accepted_switches": outcome_counts[
                "agent_switch"
            ],
            "forced_switches": outcome_counts[
                "forced_max_green"
            ],
            "phase_transitions": info[
                "transition_count"
            ],
            "departed_3600": traffic_counts[
                "departed"
            ],
            "arrived_3600": traffic_counts[
                "arrived"
            ],
            "teleport_started_3600": traffic_counts[
                "teleport_started"
            ],
            "remaining_expected_3600": (
                traci.simulation.getMinExpectedNumber()
            ),
        }

        for junction in ("J1", "J2", "J3", "J4"):
            row[f"{junction}_mean_halt"] = round(
                queue_sums[junction] / steps, 5
            )

            row[f"{junction}_mean_halt_per_lane"] = round(
                queue_sums[junction]
                / steps
                / len(junction_lanes[junction]),
                5,
            )

        row["corridor_mean_halt"] = round(
            sum(queue_sums.values()) / steps,
            5,
        )

        return row

    finally:
        env.close()


results = []

print("=" * 95)
print("CONTROL POLICY COMPARISON")
print("=" * 95)

for seed in SEEDS:
    print(f"\nSEED {seed}", flush=True)

    for policy in POLICIES:
        row = evaluate(policy, seed)
        results.append(row)

        print(
            f"{policy:<14}"
            f" reward={row['reward']:>10.5f}"
            f" | corridorQ={row['corridor_mean_halt']:.3f}"
            f" | J3Q={row['J3_mean_halt']:.3f}"
            f" | arrived={row['arrived_3600']:>4}"
            f" | teleports={row['teleport_started_3600']:>3}"
            f" | switches={row['accepted_switches']:>3}",
            flush=True,
        )

OUTPUT.mkdir(parents=True, exist_ok=True)

path = OUTPUT / "control_policy_comparison.csv"

with path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )
    writer.writeheader()
    writer.writerows(results)

print("\nSaved:", path)
print("CONTROL POLICY COMPARISON COMPLETED")
