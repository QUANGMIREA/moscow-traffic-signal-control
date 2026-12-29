"""Smoke-test the QP reward against the original Q reward.

Place this file beside multi_tls_parallel_env.py in PROJECT_ROOT/tests/.
Run from Windows CMD: python tests/test_pressure_reward.py
"""
import numpy as np

from multi_tls_parallel_env import (
    MoscowTLSParallelEnv,
    movement_pressure,
)

AGENTS = ("A2", "A3", "A4")
SEED = 123
EPISODE_SECONDS = 600
BETA = 0.1


def action_schedule(step):
    return {
        "A2": int(step % 4 == 0),
        "A3": int(step % 6 == 0),
        "A4": int(step % 8 == 0),
    }


def run_episode(beta):
    env = MoscowTLSParallelEnv(
        episode_seconds=EPISODE_SECONDS,
        decision_interval=5,
        demand_scale=4.0,
        include_neighbor_obs=False,
        pressure_beta=beta,
    )
    trace = []
    try:
        observations, _ = env.reset(seed=SEED)
        step = 0
        while env.agents:
            actions = action_schedule(step)
            observations, rewards, terminations, truncations, infos = env.step(actions)
            step += 1
            assert not any(terminations.values())
            snapshot = {}
            for agent in AGENTS:
                info = infos[agent]
                queue = info["mean_queue_component"]
                pressure = info["mean_pressure_component"]
                expected_reward = -(queue + beta * pressure)
                if not np.isclose(rewards[agent], expected_reward, atol=1e-10):
                    raise AssertionError(
                        f"{agent} beta={beta}: reward mismatch "
                        f"{rewards[agent]} != {expected_reward}"
                    )
                snapshot[agent] = {
                    "obs": observations[agent].copy(),
                    "reward": float(rewards[agent]),
                    "q": float(queue),
                    "p": float(pressure),
                    "phase": int(info["phase"]),
                    "accepted": int(info["accepted_switches"]),
                    "forced": int(info["forced_switches"]),
                }
            trace.append(snapshot)
        assert step == 120, step
        assert all(truncations.values())
        return trace
    finally:
        env.close()


def main():
    print("=" * 85)
    print("PPO-QP REWARD REGRESSION TEST")
    print("=" * 85)

    # Synthetic check: the negative and positive pressures cancel.
    moves = (("u1", "d1"), ("u2", "d2"))
    capacities = {lane: 10.0 for lane in ("u1", "d1", "u2", "d2")}
    counts = {"u1": 8, "d1": 0, "u2": 0, "d2": 8}
    assert movement_pressure(moves, counts, capacities) == 0.0
    counts["u2"] = 10
    assert np.isclose(movement_pressure(moves, counts, capacities), 0.5)
    print("PASS: signed sum, absolute value OUTSIDE sum, movement normalization")

    # Two independent SIMULATIONS, identical seeds and action schedules.
    # beta=0 must preserve exactly the old queue-based baseline.
    q_trace = run_episode(0.0)
    qp_trace = run_episode(BETA)
    positive_pressure_count = {agent: 0 for agent in AGENTS}
    for step, (q_snapshot, qp_snapshot) in enumerate(zip(q_trace, qp_trace), 1):
        for agent in AGENTS:
            a = q_snapshot[agent]
            b = qp_snapshot[agent]
            if not np.array_equal(a["obs"], b["obs"]):
                raise AssertionError(f"Observation changed, step={step}, agent={agent}")
            for field in ("q", "phase", "accepted", "forced"):
                if a[field] != b[field]:
                    raise AssertionError(f"Trajectories differ: {field}, {step}, {agent}")
            if a["p"] != 0.0:
                raise AssertionError("beta=0 unexpectedly computes pressure")
            if not np.isclose(a["reward"], -a["q"], atol=1e-12):
                raise AssertionError("beta=0 differs from original Q reward")
            if b["p"] > 0:
                positive_pressure_count[agent] += 1
            if not np.isclose(
                b["reward"] - a["reward"], -BETA * b["p"], atol=1e-10
            ):
                raise AssertionError(f"Wrong pressure contribution: {step}, {agent}")

    assert all(n > 0 for n in positive_pressure_count.values())
    print("PASS: beta=0 reproduces PPO-Q reward")
    print("PASS: pressure does not modify phases, actions or observations")
    print("PASS: beta=0.1 adds precisely -beta * pressure per decision")
    print("PASS: all agents experience nonzero pressure")
    for agent in AGENTS:
        sum_q = sum(s[agent]["reward"] for s in q_trace)
        sum_qp = sum(s[agent]["reward"] for s in qp_trace)
        print(
            f"{agent} | Q_reward={sum_q:.5f} | QP_reward={sum_qp:.5f} "
            f"| positive_pressure_steps={positive_pressure_count[agent]}"
        )
    print("PPO-QP REWARD REGRESSION TEST COMPLETED")


if __name__ == "__main__":
    main()
