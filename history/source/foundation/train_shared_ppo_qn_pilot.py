"""Pilot parameter-sharing PPO-QN (queue reward + upstream-neighbor observation).

Place this file in PROJECT_ROOT/tests/ beside multi_tls_parallel_env.py and
seeded_sb3_wrapper.py. Run from project root on Windows.
"""
from pathlib import Path
import json

import supersuit as ss
import torch
from stable_baselines3 import PPO

from multi_tls_parallel_env import MoscowTLSParallelEnv, UPSTREAM_NEIGHBORS
from seeded_sb3_wrapper import SeededSB3VecEnvWrapper


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "04_Experiments" / "multi_agent_design" / "shared_ppo_qn_pilot"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_SEED = 42
TOTAL_TIMESTEPS = 6144
EPISODE_SECONDS = 3600
DECISION_INTERVAL = 5
DEMAND_SCALE = 4.0
AGENTS = ["A2", "A3", "A4"]


def main():
    torch.set_num_threads(1)
    env = MoscowTLSParallelEnv(
        episode_seconds=EPISODE_SECONDS,
        decision_interval=DECISION_INTERVAL,
        demand_scale=DEMAND_SCALE,
        min_green=10,
        max_green=30,
        include_neighbor_obs=True,
    )
    # One SUMO simulation: the three vector slots are its three TLS agents.
    pz_vec = ss.pettingzoo_env_to_vec_env_v1(env)
    gym_vec = ss.concat_vec_envs_v1(
        pz_vec,
        num_vec_envs=1,
        num_cpus=0,
        base_class="gymnasium",
    )
    vec_env = SeededSB3VecEnvWrapper(gym_vec)

    try:
        assert vec_env.num_envs == len(AGENTS), vec_env.num_envs
        assert vec_env.observation_space.shape == (32,)
        assert vec_env.action_space.n == 2

        print("=" * 80)
        print("PARAMETER-SHARING PPO-QN PILOT")
        print("=" * 80)
        print("Agents:", AGENTS)
        print("Upstream neighbors:", UPSTREAM_NEIGHBORS)
        print("VecEnv size:", vec_env.num_envs)
        print("Observation:", vec_env.observation_space)
        print("Action:", vec_env.action_space)
        print("Train seed:", TRAIN_SEED)
        print("Training timesteps:", TOTAL_TIMESTEPS)

        # Same PPO hyperparameters used in the PPO-Q pilot.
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
        parameters = sum(p.numel() for p in model.policy.parameters())
        print("Policy parameter count:", parameters, flush=True)
        print("\nSHARED PPO-QN TRAINING STARTED", flush=True)
        model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=False)

        model_path = OUT / "shared_ppo_qn_smoke.zip"
        model.save(str(model_path))
        metadata = {
            "variant": "PPO-QN",
            "model_path": str(model_path),
            "train_seed": TRAIN_SEED,
            "total_timesteps": TOTAL_TIMESTEPS,
            "episode_seconds": EPISODE_SECONDS,
            "decision_interval": DECISION_INTERVAL,
            "demand_scale": DEMAND_SCALE,
            "agents": AGENTS,
            "observation_dim": 32,
            "include_neighbor_obs": True,
            "upstream_neighbors": UPSTREAM_NEIGHBORS,
            "reward": "per-agent -mean(halting_count / max(1, lane_length/7.5))",
            "policy_parameters": parameters,
            "policy_kwargs": {"net_arch": {"pi": [64, 64], "vf": [64, 64]}, "activation_fn": "Tanh"},
            "learning_rate": 3e-4,
            "n_steps": 256,
            "batch_size": 64,
            "n_epochs": 10,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
        }
        metadata_file = OUT / "training_metadata.json"
        metadata_file.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("\nMODEL SAVED:", model_path)
        print("METADATA SAVED:", metadata_file)
        print("SHARED PPO-QN PILOT COMPLETED")
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
