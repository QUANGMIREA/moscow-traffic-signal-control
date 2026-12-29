"""Shared PPO-QP pilot: local obs (18) + queue/pressure reward.

Place next to multi_tls_parallel_env.py and seeded_sb3_wrapper.py in tests/.
Run from the project root under the existing Windows virtual environment.
"""
from pathlib import Path
import json

import supersuit as ss
import torch
from stable_baselines3 import PPO

from multi_tls_parallel_env import MoscowTLSParallelEnv, TLS
from seeded_sb3_wrapper import SeededSB3VecEnvWrapper

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "04_Experiments" / "multi_agent_design" / "shared_ppo_qp_pilot"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_SEED = 42
TOTAL_TIMESTEPS = 6144
EPISODE_SECONDS = 3600
DECISION_INTERVAL = 5
DEMAND_SCALE = 4.0
BETA = 0.1  # Pilot ONLY; do not claim this is validation-optimal.
AGENTS = tuple(TLS)


def main():
    torch.set_num_threads(1)
    env = MoscowTLSParallelEnv(
        episode_seconds=EPISODE_SECONDS,
        decision_interval=DECISION_INTERVAL,
        demand_scale=DEMAND_SCALE,
        min_green=10,
        max_green=30,
        include_neighbor_obs=False,
        pressure_beta=BETA,
    )

    # SuperSuit: 3 agent slots sharing ONE SUMO instance.
    pz_vec = ss.pettingzoo_env_to_vec_env_v1(env)
    gym_vec = ss.concat_vec_envs_v1(
        pz_vec,
        num_vec_envs=1,
        num_cpus=0,
        base_class="gymnasium",
    )
    vec_env = SeededSB3VecEnvWrapper(gym_vec)

    try:
        assert vec_env.num_envs == len(AGENTS)
        assert vec_env.observation_space.shape == (18,)
        assert vec_env.action_space.n == 2

        print("=" * 80)
        print("PARAMETER-SHARING PPO-QP PILOT")
        print("=" * 80)
        print("Agents:", AGENTS)
        print("Observation:", vec_env.observation_space)
        print("Reward: -Qnorm - beta * abs(sum(signed movement pressures))/M")
        print("Beta:", BETA)
        print("Unique movements:", {a: len(env.pressure_movements[a]) for a in AGENTS})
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
        print("\nSHARED PPO-QP TRAINING STARTED", flush=True)
        model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=False)

        model_path = OUT / "shared_ppo_qp_smoke.zip"
        model.save(str(model_path))

        metadata = {
            "variant": "PPO-QP",
            "model_path": str(model_path),
            "train_seed": TRAIN_SEED,
            "total_timesteps": TOTAL_TIMESTEPS,
            "episode_seconds": EPISODE_SECONDS,
            "decision_interval": DECISION_INTERVAL,
            "demand_scale": DEMAND_SCALE,
            "agents": list(AGENTS),
            "observation_dim": 18,
            "include_neighbor_obs": False,
            "pressure_beta": BETA,
            "reward": "-Qnorm - beta * abs(sum(n_up/C_up - n_down/C_down))/M",
            "pressure_capacity_proxy": "max(1, lane_length_m / 7.5)",
            "unique_movement_counts": {
                a: len(env.pressure_movements[a]) for a in AGENTS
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
            "note": "Diagnostic-only pilot. beta is provisional, not optimized on a final held-out test.",
        }
        metadata_file = OUT / "training_metadata.json"
        metadata_file.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("\nMODEL SAVED:", model_path)
        print("METADATA SAVED:", metadata_file)
        print("SHARED PPO-QP PILOT COMPLETED")
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
