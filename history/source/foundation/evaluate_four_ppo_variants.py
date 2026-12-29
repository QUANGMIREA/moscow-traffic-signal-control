"""Evaluate 4 PPO pilot variants (+ 2 heuristics) on identical SUMO seeds.

Place in PROJECT_ROOT/tests/. No model retraining or overwriting.
All evaluations use pressure_beta=0.1 ONLY to compute the same queue/pressure
DIAGNOSTIC metrics; policies are controlled solely by their observations and
saved checkpoint weights. Network metrics come from completed tripinfo at 4200s.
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
OUT = BASE / "four_variant_pilot" / "network_evaluation"

MODEL_PATHS = {
    "PPO-Q": BASE / "shared_ppo_q_pilot" / "shared_ppo_q_smoke.zip",
    "PPO-QN": BASE / "shared_ppo_qn_pilot" / "shared_ppo_qn_smoke.zip",
    "PPO-QP": BASE / "shared_ppo_qp_pilot" / "shared_ppo_qp_smoke.zip",
    "PPO-QPN": BASE / "shared_ppo_qpn_pilot" / "shared_ppo_qpn_smoke.zip",
}
ALL_POLICIES = ("KEEP_ONLY", "ALWAYS_SWITCH", *MODEL_PATHS.keys())
AGENTS = ("A2", "A3", "A4")
SEEDS = (123, 456, 789)
EPISODE_SECONDS = 4200
DEMAND_END = 3600
DECISION_INTERVAL = 5
EVAL_BETA_FOR_DIAGNOSTICS = 0.1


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
    include_neighbor_obs = policy in ("PPO-QN", "PPO-QPN")
    # Same environment diagnostic settings across ALL policies.
    # This does NOT retrain Q/QN or change the saved policy's decisions.
    trip_path = OUT / f"tripinfo_{policy}_seed{seed}.xml"
    env = MoscowTLSParallelEnv(
        episode_seconds=EPISODE_SECONDS,
        decision_interval=DECISION_INTERVAL,
        demand_scale=4.0,
        min_green=10,
        max_green=30,
        include_neighbor_obs=include_neighbor_obs,
        pressure_beta=EVAL_BETA_FOR_DIAGNOSTICS,
        tripinfo_output=trip_path,
    )

    queue_sum = {a: 0.0 for a in AGENTS}
    pressure_sum = {a: 0.0 for a in AGENTS}
    requested_switches = {a: 0 for a in AGENTS}
    counts_total = {"departed": 0, "arrived": 0, "teleports": 0}
    arrived_3600 = None
    remaining_3600 = None
    num_training_period_decisions = 0
    steps = 0

    try:
        observations, _ = env.reset(seed=seed)
        dim = 32 if include_neighbor_obs else 18
        if not all(observations[a].shape == (dim,) for a in AGENTS):
            raise RuntimeError(f"Bad observation shape: {policy}, seed={seed}")

        while env.agents:
            if policy == "KEEP_ONLY":
                actions = {a: 0 for a in AGENTS}
            elif policy == "ALWAYS_SWITCH":
                actions = {a: 1 for a in AGENTS}
            else:
                batch = np.stack([observations[a] for a in AGENTS])
                output, _ = models[policy].predict(batch, deterministic=True)
                actions = {a: int(output[i]) for i, a in enumerate(AGENTS)}

            for a in AGENTS:
                requested_switches[a] += actions[a]

            observations, rewards, terminations, truncations, infos = env.step(actions)
            steps += 1
            if any(terminations.values()):
                raise RuntimeError(f"Unexpected termination: {policy}, seed {seed}")

            counts = infos["A2"]["traffic_counts"]
            for key in counts_total:
                counts_total[key] += counts[key]

            now = int(infos["A2"]["sim_time"])
            if now <= DEMAND_END:
                num_training_period_decisions += 1
                for a in AGENTS:
                    if not np.isfinite(rewards[a]):
                        raise RuntimeError(f"Nonfinite reward: {policy}, {a}, seed={seed}")
                    queue_sum[a] += infos[a]["mean_queue_component"]
                    pressure_sum[a] += infos[a]["mean_pressure_component"]

            if now == DEMAND_END:
                arrived_3600 = counts_total["arrived"]
                remaining_3600 = traci.simulation.getMinExpectedNumber()

        remaining_4200 = traci.simulation.getMinExpectedNumber()
        if steps != EPISODE_SECONDS // DECISION_INTERVAL:
            raise RuntimeError(f"Unexpected number of decisions: {steps}")
        if arrived_3600 is None or num_training_period_decisions != DEMAND_END // DECISION_INTERVAL:
            raise RuntimeError("Missing evaluation checkpoint t=3600")

        row = {
            "policy": policy,
            "seed": seed,
            "arrived_3600": arrived_3600,
            "arrived_4200": counts_total["arrived"],
            "departed_4200": counts_total["departed"],
            "remaining_3600": remaining_3600,
            "remaining_4200": remaining_4200,
            "teleports_4200": counts_total["teleports"],
            "pressure_beta_diagnostic": EVAL_BETA_FOR_DIAGNOSTICS,
        }
        for a in AGENTS:
            row[f"{a}_mean_queue_3600"] = round(queue_sum[a] / num_training_period_decisions, 8)
            row[f"{a}_mean_pressure_3600"] = round(pressure_sum[a] / num_training_period_decisions, 8)
            row[f"{a}_requested_switches_4200"] = requested_switches[a]
            row[f"{a}_accepted_switches_4200"] = infos[a]["accepted_switches"]
            row[f"{a}_forced_switches_4200"] = infos[a]["forced_switches"]
    finally:
        env.close()

    row.update(tripinfo_summary(trip_path))
    if row["completed_trips"] != row["arrived_4200"]:
        raise RuntimeError(
            f"Tripinfo/TraCI mismatch for {policy}, seed {seed}: "
            f"{row['completed_trips']} versus {row['arrived_4200']}"
        )
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    missing = [str(p) for p in MODEL_PATHS.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing checkpoints:\n" + "\n".join(missing))
    models = {name: PPO.load(str(path), device="cpu") for name, path in MODEL_PATHS.items()}
    for name, model in models.items():
        expected_dim = 32 if name in ("PPO-QN", "PPO-QPN") else 18
        if model.observation_space.shape != (expected_dim,):
            raise RuntimeError(f"{name} checkpoint expects {model.observation_space.shape}")

    print("=" * 105)
    print("FOUR VARIANT PPO NETWORK EVALUATION (PILOT)")
    print("=" * 105)
    print("Shared queue/pressure diagnostic: beta=0.1 for every policy; compare tripinfo and queue across policies.")
    rows = []
    for seed in SEEDS:
        print(f"\nSEED {seed}", flush=True)
        for policy in ALL_POLICIES:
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

    csv_path = OUT / "four_variant_network_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    means = {}
    print("\nMEAN ACROSS 3 EVALUATION SEEDS")
    for policy in ALL_POLICIES:
        subset = [r for r in rows if r["policy"] == policy]
        means[policy] = {
            "mean_travel_s": mean(r["mean_duration_s"] for r in subset),
            "mean_waiting_s": mean(r["mean_waiting_s"] for r in subset),
            "mean_time_loss_s": mean(r["mean_time_loss_s"] for r in subset),
            "mean_completed_trips": mean(r["completed_trips"] for r in subset),
            "mean_remaining_4200": mean(r["remaining_4200"] for r in subset),
            "mean_teleports_4200": mean(r["teleports_4200"] for r in subset),
        }
        m = means[policy]
        print(
            f"{policy:<15} | travel={m['mean_travel_s']:.3f}s"
            f" | waiting={m['mean_waiting_s']:.3f}s"
            f" | timeLoss={m['mean_time_loss_s']:.3f}s"
        )

    means_path = OUT / "four_variant_network_means.csv"
    with means_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["policy", *next(iter(means.values())).keys()])
        writer.writeheader()
        for name, values in means.items():
            writer.writerow({"policy": name, **values})

    # Paired factorial contrasts at the same evaluation seeds.
    by_seed = {(r["seed"], r["policy"]): r for r in rows}
    contrasts = []
    print("\nPAIRED WAITING-TIME CONTRASTS (negative = first policy better)")
    for seed in SEEDS:
        w = {p: by_seed[(seed, p)]["mean_waiting_s"] for p in MODEL_PATHS}
        neighbor_at_queue = w["PPO-QN"] - w["PPO-Q"]
        pressure_at_local = w["PPO-QP"] - w["PPO-Q"]
        neighbor_at_pressure = w["PPO-QPN"] - w["PPO-QP"]
        interaction = neighbor_at_pressure - neighbor_at_queue
        contrasts.append({
            "seed": seed,
            "neighbor_effect_at_queue_s": neighbor_at_queue,
            "pressure_effect_at_local_s": pressure_at_local,
            "neighbor_effect_at_pressure_s": neighbor_at_pressure,
            "factorial_interaction_s": interaction,
        })
        print(
            f"seed={seed}: QN-Q={neighbor_at_queue:+.3f}s"
            f" | QP-Q={pressure_at_local:+.3f}s"
            f" | QPN-QP={neighbor_at_pressure:+.3f}s"
            f" | interaction={interaction:+.3f}s"
        )
    contrast_path = OUT / "paired_factorial_contrasts.csv"
    with contrast_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(contrasts[0]))
        writer.writeheader()
        writer.writerows(contrasts)

    print("\nSaved:", csv_path)
    print("Saved:", means_path)
    print("Saved:", contrast_path)
    print("Note: one training seed per model and 6144 steps; these contrasts are pilot diagnostics, not significance tests.")
    print("FOUR VARIANT PPO EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
