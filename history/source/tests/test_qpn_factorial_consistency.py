"""Check that enabling neighbor observation and pressure reward are orthogonal.

Copy next to multi_tls_parallel_env.py under PROJECT_ROOT/tests/.
For identical actions and seed, four factorial variants must share the
same SUMO trajectory and queue reward, while QP/QPN add exactly -beta*P.
"""
from collections import defaultdict

import numpy as np
from multi_tls_parallel_env import MoscowTLSParallelEnv

AGENTS = ("A2", "A3", "A4")
VARIANTS = {
    "Q": (False, 0.0),
    "QN": (True, 0.0),
    "QP": (False, 0.1),
    "QPN": (True, 0.1),
}
SEED = 123
STEPS = 120


def run_case(name, use_neighbors, beta):
    env = MoscowTLSParallelEnv(
        episode_seconds=STEPS * 5,
        decision_interval=5,
        demand_scale=4.0,
        min_green=10,
        max_green=30,
        include_neighbor_obs=use_neighbors,
        pressure_beta=beta,
    )
    rows = defaultdict(list)
    try:
        obs, _ = env.reset(seed=SEED)
        expected_dim = 32 if use_neighbors else 18
        assert all(obs[a].shape == (expected_dim,) for a in AGENTS)
        for t in range(STEPS):
            actions = {
                "A2": int(t % 4 == 0),
                "A3": int(t % 6 == 0),
                "A4": int(t % 8 == 0),
            }
            obs, reward, terminated, truncated, info = env.step(actions)
            assert not any(terminated.values())
            for a in AGENTS:
                assert obs[a].shape == (expected_dim,)
                assert np.all(np.isfinite(obs[a]))
                assert np.isfinite(reward[a])
                rows[a].append({
                    "reward": float(reward[a]),
                    "q": float(info[a]["mean_queue_component"]),
                    "p": float(info[a]["mean_pressure_component"]),
                    "phase": int(info[a]["phase"]),
                    "accepted": int(info[a]["accepted_switches"]),
                    "forced": int(info[a]["forced_switches"]),
                    "local_obs": obs[a][:18].copy(),
                })
            if t == STEPS - 1:
                assert all(truncated.values())
        assert not env.agents
        return rows
    finally:
        env.close()


def main():
    print("=" * 79)
    print("FOUR-VARIANT FACTORIAL CONSISTENCY TEST")
    print("=" * 79)
    data = {}
    for variant, (neighbor, beta) in VARIANTS.items():
        data[variant] = run_case(variant, neighbor, beta)
        print(f"{variant}: COMPLETE | neighbor={neighbor} | beta={beta}", flush=True)

    for a in AGENTS:
        for i in range(STEPS):
            base = data["Q"][a][i]
            for name in VARIANTS:
                case = data[name][a][i]
                assert case["phase"] == base["phase"], (name, a, i, "phase")
                assert case["accepted"] == base["accepted"], (name, a, i, "accepted")
                assert case["forced"] == base["forced"], (name, a, i, "forced")
                assert np.allclose(case["local_obs"], base["local_obs"], atol=1e-7), (name, a, i, "local obs")
                assert np.isclose(case["q"], base["q"], atol=1e-8), (name, a, i, "queue")
            assert np.isclose(data["Q"][a][i]["reward"], data["QN"][a][i]["reward"], atol=1e-8)
            assert np.isclose(data["QP"][a][i]["reward"], data["QPN"][a][i]["reward"], atol=1e-8)
            assert np.isclose(
                data["QP"][a][i]["reward"],
                data["Q"][a][i]["reward"] - 0.1 * data["QP"][a][i]["p"],
                atol=1e-8,
            ), (a, i, "pressure reward")
        totals = {name: sum(d["reward"] for d in data[name][a]) for name in VARIANTS}
        print(f"{a}: " + " | ".join(f"{k}={v:.5f}" for k, v in totals.items()))

    print("PASS: same SUMO trajectory and local observations")
    print("PASS: Q equals QN; QP equals QPN for identical actions")
    print("PASS: pressure effect exactly -beta*P")
    print("FOUR-VARIANT FACTORIAL TEST COMPLETED")


if __name__ == "__main__":
    main()
