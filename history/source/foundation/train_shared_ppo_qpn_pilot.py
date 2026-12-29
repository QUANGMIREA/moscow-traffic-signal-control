"""Train shared PPO-QPN: neighbor observation (32) + queue/pressure reward.

Copy to PROJECT_ROOT/tests/. Keeps all PPO-QN and PPO-QP pilot hyperparameters.
Requires pressure-enhanced multi_tls_parallel_env.py and seeded_sb3_wrapper.py.
"""
from pathlib import Path
import json

import supersuit as ss
import torch
from stable_baselines3 import PPO

from multi_tls_parallel_env import MoscowTLSParallelEnv, TLS, UPSTREAM_NEIGHBORS
from seeded_sb3_wrapper import SeededSB3VecEnvWrapper

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "04_Experiments" / "multi_agent_design" / "shared_ppo_qpn_pilot"
TRAIN_SEED = 42
TOTAL_TIMESTEPS = 6144
EPISODE_SECONDS = 3600
DECISION_INTERVAL = 5
DEMAND_SCALE = 4.0
BETA = 0.1  # Diagnostic pilot only; NOT validated as optimal.
AGENTS = tuple(TLS)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    parallel_env = MoscowTLSParallelEnv(
        episode_seconds=EPISODE_SECONDS,
        decision_interval=DECISION_INTERVAL,
        demand_scale=DEMAND_SCALE,
        min_green=10,
        max_green=30,
        include_neighbor_obs=True,
        pressure_beta=BETA,
    )
    pz_vec = ss.pettingzoo_env_to_vec_env_v1(parallel_env)
    gym_vec = ss.concat_vec_envs_v1(
        pz_vec,
        num_vec_envs=1,
        num_cpus=0,
        base_class="gymnasium",
    )
    vec_env = SeededSB3VecEnvWrapper(gym_vec)
    try:
        assert vec_env.num_envs == len(AGENTS), vec_env.num_envs
        assert vec_env.observation_space.shape == (32,), vec_env.observation_space
        assert vec_env.action_space.n == 2, vec_env.action_space
        assert all(len(parallel_env.pressure_movements[a]) == 7 for a in AGENTS)
        print("=" * 80)
        print("PARAMETER-SHARING PPO-QPN PILOT")
        print("=" * 80)
        print("Agents:", AGENTS)
        print("Upstream neighbors:", UPSTREAM_NEIGHBORS)
        print("Observation:", vec_env.observation_space)
        print("Reward: -Qnorm - beta * abs(sum(signed movement pressures))/M")
        print("Pressure beta:", BETA)
        print("Pressure movements:", {a: len(parallel_env.pressure_movements[a]) for a in AGENTS})
        print("Train seed:", TRAIN_SEED)
        print("Timesteps:", TOTAL_TIMESTEPS)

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
                "net_arch": {"pi": [64, 64], "vf": [64, 64]},
                "activation_fn": torch.nn.Tanh,
            },
            seed=TRAIN_SEED,
            device="cpu",
            verbose=1,
        )
        parameter_count = sum(p.numel() for p in model.policy.parameters())
        print("Policy parameter count:", parameter_count)
        print("\nSHARED PPO-QPN TRAINING STARTED", flush=True)
        model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=False)

        model_path = OUT / "shared_ppo_qpn_smoke.zip"
        model.save(str(model_path))
        metadata = {
            "variant": "PPO-QPN",
            "model_path": str(model_path),
            "train_seed": TRAIN_SEED,
            "total_timesteps": TOTAL_TIMESTEPS,
            "episode_seconds": EPISODE_SECONDS,
            "decision_interval": DECISION_INTERVAL,
            "demand_scale": DEMAND_SCALE,
            "agents": list(AGENTS),
            "observation_dim": 32,
            "include_neighbor_obs": True,
            "upstream_neighbors": UPSTREAM_NEIGHBORS,
            "pressure_beta": BETA,
            "reward": "-Qnorm - beta * abs(sum(n_up/C_up - n_down/C_down))/M",
            "pressure_capacity_proxy": "max(1, lane_length_m/7.5)",
            "unique_movement_counts": {
                a: len(parallel_env.pressure_movements[a]) for a in AGENTS
            },
            "policy_parameters": parameter_count,
            "policy_kwargs": {
                "net_arch": {"pi": [64, 64], "vf": [64, 64]},
                "activation_fn": "Tanh",
            },
            "learning_rate": 3e-4,
            "n_steps": 256,
            "batch_size": 64,
            "n_epochs": 10,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "note": "Smoke training only. Not a scientific convergence or held-out test.",
        }
        metadata_file = OUT / "training_metadata.json"
        metadata_file.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\nMODEL SAVED:", model_path)
        print("METADATA SAVED:", metadata_file)
        print("SHARED PPO-QPN PILOT COMPLETED")
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
