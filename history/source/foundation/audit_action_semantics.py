r"""Step 5.17: Audit requested vs effective signal-control actions.

Read-only with respect to the environment and saved PPO checkpoints.
Place this file in PROJECT_ROOT/tests/ and execute from the project root:
    .\.venv\Scripts\python.exe tests\audit_action_semantics.py

Counts are over 0..3600 seconds of one previously used DIAGNOSTIC seed.
No training, no replacement of the original policy and no held-out test claims.
"""
from collections import Counter
from pathlib import Path
import csv

import numpy as np
import traci
from stable_baselines3 import PPO

from multi_tls_parallel_env import MoscowTLSParallelEnv

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "04_Experiments" / "multi_agent_design"
OUT = BASE / "formal_preflight"
OUT.mkdir(parents=True, exist_ok=True)

AGENTS = ("A2", "A3", "A4")
DIAGNOSTIC_SEED = 2027
EPISODE_SECONDS = 3600
DECISION_INTERVAL = 5

CHECKPOINTS = {
    "PPO-Q": BASE / "shared_ppo_q_pilot" / "shared_ppo_q_smoke.zip",
    "PPO-QN": BASE / "shared_ppo_qn_pilot" / "shared_ppo_qn_smoke.zip",
    "PPO-QP": BASE / "shared_ppo_qp_pilot" / "shared_ppo_qp_smoke.zip",
    "PPO-QPN": BASE / "shared_ppo_qpn_pilot" / "shared_ppo_qpn_smoke.zip",
}


def classify_pre_decision(env, agent):
    """Classify the phase at the EXACT time that a PPO action is sampled."""
    tracker = env.tracker[agent]
    phase = tracker["phase"]
    now = float(traci.simulation.getTime())
    if phase in (1, 3):
        return "transition", phase, None
    if phase not in (0, 2):
        raise RuntimeError(f"{agent}: unsupported phase {phase}")
    green_since = tracker["green_since"]
    if green_since is None:
        raise RuntimeError(f"{agent}: missing green_since")
    elapsed = now - green_since
    if elapsed >= env.max_green:
        return "max_green_forced", phase, elapsed
    if elapsed < env.min_green:
        return "min_green_locked", phase, elapsed
    return "free_choice", phase, elapsed


def expected_first_outcome(category, action):
    if category == "transition":
        return "transition_auto"
    if category == "max_green_forced":
        return "forced_max_green"
    if category == "min_green_locked":
        return "rejected_min_green" if action == 1 else "keep"
    if category == "free_choice":
        return "accepted_switch" if action == 1 else "keep"
    raise RuntimeError(category)


def audit_one_policy(policy, checkpoint):
    needs_neighbor = policy in ("PPO-QN", "PPO-QPN")
    beta = 0.1 if policy in ("PPO-QP", "PPO-QPN") else 0.0
    model = PPO.load(str(checkpoint), device="cpu")
    expected_size = 32 if needs_neighbor else 18
    if model.observation_space.shape != (expected_size,):
        raise RuntimeError(f"{policy}: unexpected model observation dimensions")

    env = MoscowTLSParallelEnv(
        episode_seconds=EPISODE_SECONDS,
        decision_interval=DECISION_INTERVAL,
        demand_scale=4.0,
        min_green=10,
        max_green=30,
        include_neighbor_obs=needs_neighbor,
        pressure_beta=beta,
    )
    counters = {a: Counter() for a in AGENTS}
    events = []
    step_num = 0
    try:
        observations, _ = env.reset(seed=DIAGNOSTIC_SEED)
        while env.agents:
            # One policy, three simultaneous agent decisions.
            batch = np.stack([observations[a] for a in AGENTS])
            predicted, _ = model.predict(batch, deterministic=True)
            actions = {a: int(predicted[i]) for i, a in enumerate(AGENTS)}

            prepared = {}
            for agent in AGENTS:
                category, phase, green_elapsed = classify_pre_decision(env, agent)
                action = actions[agent]
                if action not in (0, 1):
                    raise RuntimeError(f"{policy} {agent}: invalid action {action}")
                prepared[agent] = (category, phase, green_elapsed)
                counts = counters[agent]
                counts["decision_count"] += 1
                counts[f"state_{category}"] += 1
                counts[f"requested_{action}"] += 1
                if category == "free_choice":
                    counts[f"free_choice_action_{action}"] += 1
                elif action == 1:
                    counts[f"ineffective_request_{category}"] += 1

            observations, rewards, terminations, truncations, infos = env.step(actions)
            step_num += 1
            if any(terminations.values()):
                raise RuntimeError(f"{policy}: unexpected early termination")

            for agent in AGENTS:
                category, phase, green_elapsed = prepared[agent]
                outcomes = infos[agent]["outcomes"]
                if len(outcomes) != DECISION_INTERVAL:
                    raise RuntimeError(f"{policy}/{agent}: unexpected outcomes length")
                expected = expected_first_outcome(category, actions[agent])
                if outcomes[0] != expected:
                    raise AssertionError(
                        f"{policy}/{agent} step={step_num}: "
                        f"expected {expected}, got {outcomes[0]}"
                    )
                counts = counters[agent]
                counts[f"first_{outcomes[0]}"] += 1
                counts["forced_mid_interval"] += sum(
                    event == "forced_max_green" for event in outcomes[1:]
                )
                counts["transition_mid_interval"] += sum(
                    event == "transition_auto" for event in outcomes[1:]
                )
                counts["accepted_at_decision"] += int(outcomes[0] == "accepted_switch")
                if not np.isfinite(rewards[agent]):
                    raise RuntimeError(f"{policy}/{agent}: nonfinite reward")

                events.append({
                    "policy": policy,
                    "seed": DIAGNOSTIC_SEED,
                    "agent": agent,
                    "decision_number": step_num,
                    "sim_time_start_s": int(infos[agent]["sim_time"]) - DECISION_INTERVAL,
                    "phase_before": phase,
                    "green_elapsed_before_s": (
                        "" if green_elapsed is None else round(green_elapsed, 3)
                    ),
                    "decision_state": category,
                    "requested_action": actions[agent],
                    "first_second_outcome": outcomes[0],
                    "forced_mid_interval": sum(
                        event == "forced_max_green" for event in outcomes[1:]
                    ),
                })

        if step_num != EPISODE_SECONDS // DECISION_INTERVAL:
            raise RuntimeError(f"{policy}: wrong number of decisions {step_num}")

        summary = []
        for agent in AGENTS:
            c = counters[agent]
            # The tracked cumulative counters must match the per-decision audit.
            if c["accepted_at_decision"] != infos[agent]["accepted_switches"]:
                raise AssertionError(f"{policy}/{agent}: accepted count mismatch")
            total_forced = c["first_forced_max_green"] + c["forced_mid_interval"]
            if total_forced != infos[agent]["forced_switches"]:
                raise AssertionError(f"{policy}/{agent}: forced count mismatch")
            if c["first_rejected_min_green"] != infos[agent]["rejected_switches"]:
                raise AssertionError(f"{policy}/{agent}: rejected count mismatch")

            row = {
                "policy": policy,
                "seed": DIAGNOSTIC_SEED,
                "agent": agent,
                "decision_count": c["decision_count"],
                "free_choice": c["state_free_choice"],
                "min_green_locked": c["state_min_green_locked"],
                "transition": c["state_transition"],
                "max_green_forced_start": c["state_max_green_forced"],
                "requests_switch": c["requested_1"],
                "switch_at_free_choice": c["free_choice_action_1"],
                "keep_at_free_choice": c["free_choice_action_0"],
                "rejected_min_green": c["first_rejected_min_green"],
                "switch_ignored_transition": c["ineffective_request_transition"],
                "switch_ignored_forced_start": c["ineffective_request_max_green_forced"],
                "forced_within_interval": c["forced_mid_interval"],
                "accepted_switches": infos[agent]["accepted_switches"],
                "total_forced_switches": infos[agent]["forced_switches"],
                "percentage_free_choice": round(100.0 * c["state_free_choice"] / c["decision_count"], 2),
                "percentage_switch_rejected_min_green": round(
                    100.0 * c["first_rejected_min_green"] / max(1, c["requested_1"]), 2
                ),
            }
            summary.append(row)
        return summary, events
    finally:
        env.close()


def save_csv(path, rows):
    if not rows:
        raise RuntimeError(f"No rows for {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("=" * 100)
    print("STEP 5.17 — ACTION SEMANTICS AUDIT (DIAGNOSTIC ONLY)")
    print("=" * 100)
    print("No policy training, no action masking, and no modifications to SUMO signal logic.")
    missing = [str(p) for p in CHECKPOINTS.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing checkpoints:\n" + "\n".join(missing))
    all_summary, all_events = [], []
    for policy, checkpoint in CHECKPOINTS.items():
        summary, events = audit_one_policy(policy, checkpoint)
        all_summary.extend(summary)
        all_events.extend(events)
        print(f"\n{policy} | diagnostic seed={DIAGNOSTIC_SEED}", flush=True)
        for r in summary:
            print(
                f"  {r['agent']} | free={r['free_choice']:>3}/{r['decision_count']} "
                f"({r['percentage_free_choice']:>5.1f}%) | "
                f"switch_req={r['requests_switch']:>3} | "
                f"accepted={r['accepted_switches']:>3} | "
                f"rejected_min={r['rejected_min_green']:>3} | "
                f"ignored_yellow={r['switch_ignored_transition']:>3} | "
                f"forced={r['total_forced_switches']:>3}",
                flush=True,
            )
    summary_path = OUT / "action_semantics_summary_seed2027.csv"
    events_path = OUT / "action_semantics_events_seed2027.csv"
    save_csv(summary_path, all_summary)
    save_csv(events_path, all_events)
    print("\nPASS: outcome categories match sampled decision-time actions")
    print("PASS: cumulative accepted/rejected/forced counters match the audit")
    print("Saved:", summary_path)
    print("Saved:", events_path)
    print("ACTION SEMANTICS AUDIT COMPLETED")


if __name__ == "__main__":
    main()
