"""Profile queue and PressLight-inspired pressure for the three TLS.

Place this file in tests/ next to multi_tls_parallel_env.py.
Diagnostic only: does not change reward, environment or model.
"""

from collections import defaultdict
from pathlib import Path
from statistics import fmean
import csv

import numpy as np
import traci

from multi_tls_parallel_env import MoscowTLSParallelEnv, TLS

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "04_Experiments" / "multi_agent_design" / "pressure_audit"
MOVEMENT_CSV = AUDIT_DIR / "green_phase_movements.csv"
SAMPLE_SEED = 2027  # Pilot profiling seed, not a final test seed.
EPISODE_SECONDS = 3600


def load_unique_movements(path):
    if not path.is_file():
        raise FileNotFoundError(f"First run audit_pressure_links.py: {path}")

    all_rows = defaultdict(list)
    by_agent = defaultdict(set)
    phase_counts = defaultdict(lambda: defaultdict(int))
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            agent = row["agent"]
            if agent not in TLS:
                continue
            pair = (row["incoming_lane"], row["outgoing_lane"])
            if not all(pair):
                raise RuntimeError(f"Empty movement lane: {row}")
            all_rows[agent].append(pair)
            by_agent[agent].add(pair)
            phase_counts[agent][int(row["phase"])] += 1

    for agent in TLS:
        if not by_agent[agent]:
            raise RuntimeError(f"No audited movements for {agent}")
    return all_rows, {a: sorted(by_agent[a]) for a in TLS}, phase_counts


def pressure_snapshot(agent, movements, lane_capacity):
    """P=abs(sum(n_in/C_in-n_out/C_out)) / number of unique movements."""
    signed = []
    for incoming, outgoing in movements:
        upstream = (
            traci.lane.getLastStepVehicleNumber(incoming)
            / lane_capacity[incoming]
        )
        downstream = (
            traci.lane.getLastStepVehicleNumber(outgoing)
            / lane_capacity[outgoing]
        )
        signed.append(float(upstream - downstream))

    signed_sum = sum(signed)
    sum_abs = sum(abs(x) for x in signed)
    count = len(signed)
    pressure = abs(signed_sum) / count
    movement_abs_mean = sum_abs / count
    cancellation = 1.0 - abs(signed_sum) / sum_abs if sum_abs else 0.0
    return pressure, movement_abs_mean, signed_sum, cancellation


def main():
    all_rows, movements, phase_counts = load_unique_movements(MOVEMENT_CSV)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 92)
    print("PRESSURE COMPONENT PROFILE — DIAGNOSTIC ONLY")
    print("=" * 92)
    for agent in TLS:
        duplicates = len(all_rows[agent]) - len(movements[agent])
        internal_out = sum(out.startswith(":") for _, out in movements[agent])
        print(
            f"{agent}: audit_rows={len(all_rows[agent])} "
            f"unique_movements={len(movements[agent])} "
            f"repeated_across_phases={duplicates} "
            f"internal_downstream={internal_out} "
            f"phase_counts={dict(sorted(phase_counts[agent].items()))}"
        )

    env = MoscowTLSParallelEnv(
        episode_seconds=EPISODE_SECONDS,
        decision_interval=5,
        demand_scale=4.0,
        include_neighbor_obs=False,
    )

    samples = []
    try:
        env.reset(seed=SAMPLE_SEED)

        all_lanes = {
            lane for agent in TLS for movement in movements[agent] for lane in movement
        }
        lane_capacity = {
            lane: max(1.0, traci.lane.getLength(lane) / 7.5)
            for lane in all_lanes
        }

        while env.agents:
            # Fixed diagnostic controller; not a PPO-QP policy.
            _, _, _, _, infos = env.step({agent: 1 for agent in TLS})
            now = float(infos["A2"]["sim_time"])

            for agent in TLS:
                pressure, mean_abs, signed, cancellation = pressure_snapshot(
                    agent, movements[agent], lane_capacity
                )
                samples.append({
                    "seed": SAMPLE_SEED,
                    "time_s": now,
                    "agent": agent,
                    "phase": infos[agent]["phase"],
                    "queue_qnorm": env._qnorm(agent),
                    "pressure_abs_sum_mean": pressure,
                    "movement_abs_mean": mean_abs,
                    "signed_pressure_sum": signed,
                    "cancellation_fraction": cancellation,
                })
    finally:
        env.close()

    output = AUDIT_DIR / f"pressure_component_samples_seed{SAMPLE_SEED}.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)

    print("\nSUMMARY — sampled every 5 seconds over 3600 seconds")
    for agent in TLS:
        subset = [row for row in samples if row["agent"] == agent]
        qs = np.array([r["queue_qnorm"] for r in subset], dtype=float)
        ps = np.array([r["pressure_abs_sum_mean"] for r in subset], dtype=float)
        abs_means = np.array([r["movement_abs_mean"] for r in subset], dtype=float)
        cancels = np.array([r["cancellation_fraction"] for r in subset], dtype=float)
        ratio = float(ps.mean() / qs.mean()) if qs.mean() > 0 else float("nan")
        print(
            f"{agent} | meanQ={qs.mean():.5f} | meanP={ps.mean():.5f} "
            f"| P/Q={ratio:.3f} | p95_P={np.percentile(ps, 95):.5f} "
            f"| mean_abs_w={abs_means.mean():.5f} "
            f"| mean_cancellation={cancels.mean():.1%}"
        )

    print("\nNote: n=total lane vehicle count; q=halted lane vehicle count.")
    print("Capacity proxy=max(1, lane_length/7.5), NOT calibrated storage capacity.")
    print("A4 movements are deduplicated across phases; transitions stay in sampling.")
    print("Saved:", output)
    print("PRESSURE PROFILE COMPLETED")


if __name__ == "__main__":
    main()
