r"""STEP 5.20e: equal-capacity 32D observation ablation, TRAIN-only smoke.

Place beside `multi_tls_parallel_env.py` and `shared_masked_vec_env.py` in tests/.
Run: .\.venv\Scripts\python.exe tests\test_common_observation_layout.py

This is an integration regression test, NOT model training or model evaluation.
It uses TRAIN demand 51001 and SUMO seed 2028, no test routes.
Four independent SUMO episodes take identical masked control actions, so
queue and pressure reward components can be compared on matched trajectories.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from multi_tls_parallel_env import MoscowTLSParallelEnv
from shared_masked_vec_env import SharedMaskedSUMOVecEnv

ROOT = Path(__file__).resolve().parents[1]
TRAIN_ROUTE = (
    ROOT / "03_SUMO_Network" / "demand_splits_v1" / "train"
    / "moscow_train_demand_seed51001.rou.xml"
)
SEED = 2028
BETA_DIAGNOSTIC_ONLY = 0.1
AGENTS = ("A2", "A3", "A4")
TICKS = 120
VARIANTS = {
    "PPO-Q":   (False, 0.0),
    "PPO-QN":  (True,  0.0),
    "PPO-QP":  (False, BETA_DIAGNOSTIC_ONLY),
    "PPO-QPN": (True,  BETA_DIAGNOSTIC_ONLY),
}


def new_env(neighbor: bool, beta: float, pad: bool = True):
    return MoscowTLSParallelEnv(
        episode_seconds=TICKS * 5,
        decision_interval=5,
        demand_scale=4.0,
        min_green=10,
        max_green=30,
        route_file=TRAIN_ROUTE,
        include_neighbor_obs=neighbor,
        pressure_beta=beta,
        enforce_action_masks=True,
        pad_local_to_32=pad,
    )


def select_actions(masks: dict, tick: int) -> dict:
    """Deterministic eligible actions; independent of observation/reward."""
    chosen = {}
    for i, agent in enumerate(AGENTS):
        valid = np.asarray(masks[agent], dtype=np.bool_)
        assert valid.shape == (2,) and valid.any()
        # Switch when mandatory, otherwise alternate action deterministically.
        action = 1 if valid[1] and (not valid[0] or (tick + i) % 3 != 0) else 0
        assert bool(valid[action])
        chosen[agent] = action
    return chosen


def run_variant(label: str, neighbor: bool, beta: float):
    result = []
    env = new_env(neighbor, beta)
    assert tuple(env.possible_agents) == AGENTS
    try:
        obs, _ = env.reset(seed=SEED)
        for tick in range(TICKS):
            masks = {a: env.action_masks(a) for a in AGENTS}
            actions = select_actions(masks, tick)
            pre_obs = {a: obs[a].copy() for a in AGENTS}
            obs, reward, terminated, truncated, infos = env.step(actions)
            row = {
                "actions": tuple(actions[a] for a in AGENTS),
                "masks": tuple(tuple(masks[a]) for a in AGENTS),
                "obs": pre_obs,
                "reward": {a: float(reward[a]) for a in AGENTS},
                "info": infos,
            }
            for a in AGENTS:
                assert pre_obs[a].shape == (32,), (label, a, pre_obs[a].shape)
                assert np.isfinite(pre_obs[a]).all()
                assert np.isfinite(row["reward"][a])
                assert not terminated[a]
                assert bool(truncated[a]) == (tick == TICKS - 1)
                if not neighbor:
                    np.testing.assert_array_equal(pre_obs[a][18:], np.zeros(14, np.float32))
                else:
                    # Every active neighbor slot has an explicit validity bit.
                    expected_slots = 2 if a == "A2" else 1
                    validity = [pre_obs[a][24], pre_obs[a][31]]
                    assert validity == ([1.0] * expected_slots + [0.0] * (2 - expected_slots)), (a, validity)
            result.append(row)
        print(f"{label:7s} | 120 decision ticks | obs=32 | masks/phase valid")
        return result
    finally:
        env.close()


def check_equal_parameter_counts():
    torch.set_num_threads(1)
    counts = {}
    for label, (neighbor, beta) in VARIANTS.items():
        vec = SharedMaskedSUMOVecEnv(new_env(neighbor, beta))
        try:
            model = MaskablePPO(
                "MlpPolicy", vec,
                policy_kwargs={
                    "net_arch": dict(pi=[64, 64], vf=[64, 64]),
                    "activation_fn": torch.nn.Tanh,
                },
                learning_rate=3e-4,
                n_steps=64,
                batch_size=64,
                n_epochs=2,
                seed=42,
                device="cpu",
                verbose=0,
            )
            counts[label] = sum(p.numel() for p in model.policy.parameters())
            assert tuple(model.observation_space.shape) == (32,)
            assert int(model.action_space.n) == 2
        finally:
            vec.close()
    assert len(set(counts.values())) == 1, counts
    print("PASS: identical 32D MaskablePPO MlpPolicy parameter counts", counts)


def check_trajectory_and_reward(records):
    reference = records["PPO-Q"]
    pressure_positive = 0
    for tick in range(TICKS):
        ref = reference[tick]
        for label, rows in records.items():
            cur = rows[tick]
            assert cur["actions"] == ref["actions"]
            assert cur["masks"] == ref["masks"]
            for agent in AGENTS:
                np.testing.assert_allclose(
                    cur["obs"][agent][:18], ref["obs"][agent][:18], rtol=0, atol=1e-6,
                    err_msg=f"local obs mismatch: {label} {agent} tick={tick}",
                )
                assert cur["info"][agent]["phase"] == ref["info"][agent]["phase"]
                assert cur["info"][agent]["traffic_counts"] == ref["info"][agent]["traffic_counts"]
                assert cur["info"][agent]["rejected_switches"] == 0
        for agent in AGENTS:
            np.testing.assert_allclose(records["PPO-Q"][tick]["reward"][agent],
                                       records["PPO-QN"][tick]["reward"][agent], atol=1e-7)
            np.testing.assert_allclose(records["PPO-QP"][tick]["reward"][agent],
                                       records["PPO-QPN"][tick]["reward"][agent], atol=1e-7)
            np.testing.assert_allclose(
                records["PPO-QP"][tick]["reward"][agent]
                - records["PPO-Q"][tick]["reward"][agent],
                -BETA_DIAGNOSTIC_ONLY * records["PPO-QP"][tick]["info"][agent]["mean_pressure_component"],
                atol=1e-6,
            )
            np.testing.assert_array_equal(records["PPO-Q"][tick]["obs"][agent][18:],
                                          records["PPO-QP"][tick]["obs"][agent][18:])
            np.testing.assert_allclose(records["PPO-QN"][tick]["obs"][agent][18:],
                                       records["PPO-QPN"][tick]["obs"][agent][18:], atol=1e-7)
            pressure_positive += int(records["PPO-QP"][tick]["info"][agent]["mean_pressure_component"] > 0.0)
    assert pressure_positive > 0, "Training-demand diagnostic produced no positive pressure"
    print("PASS: 4 variants share identical local features, actions, masks and SUMO trajectories")
    print("PASS: Q=QN rewards; QP=QPN rewards; QP-Q=-0.1*pressure on matched steps")
    print("PASS: non-neighbor tail is exactly zero; neighbor tail contains actual slot flags")
    print("Positive-pressure agent-ticks (diagnostic only):", pressure_positive)


def check_backward_compatibility():
    legacy_q = MoscowTLSParallelEnv(route_file=TRAIN_ROUTE, include_neighbor_obs=False)
    legacy_qn = MoscowTLSParallelEnv(route_file=TRAIN_ROUTE, include_neighbor_obs=True)
    assert legacy_q.obs_size == 18
    assert legacy_qn.obs_size == 32
    assert new_env(False, 0).obs_size == 32
    assert new_env(True, 0).obs_size == 32
    print("PASS: legacy defaults remain 18D Q / 32D QN; padded mode is explicit opt-in")


def main():
    print("=" * 94)
    print("STEP 5.20e — COMMON 32D OBSERVATION / CAPACITY ABLATION REGRESSION (TRAIN ONLY)")
    print("=" * 94)
    if not TRAIN_ROUTE.is_file():
        raise FileNotFoundError(TRAIN_ROUTE)
    check_backward_compatibility()
    check_equal_parameter_counts()
    records = {name: run_variant(name, neighbor, beta)
               for name, (neighbor, beta) in VARIANTS.items()}
    check_trajectory_and_reward(records)
    print("Held-out test routes accessed: NO")
    print("Pressure beta=0.1: DIAGNOSTIC ONLY; formal beta still pending validation")
    print("Formal protocol freeze: NOT YET")
    print("STEP 5.20e COMMON OBSERVATION REGRESSION COMPLETED")


if __name__ == "__main__":
    main()
