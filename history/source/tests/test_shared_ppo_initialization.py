
import numpy as np
import supersuit as ss

from stable_baselines3 import PPO

from multi_tls_parallel_env import MoscowTLSParallelEnv
from seeded_sb3_wrapper import SeededSB3VecEnvWrapper


parallel_env = MoscowTLSParallelEnv(
    episode_seconds=600,
    decision_interval=5,
    demand_scale=4.0,
)

gym_vec = ss.pettingzoo_env_to_vec_env_v1(
    parallel_env
)

gym_vec = ss.concat_vec_envs_v1(
    gym_vec,
    num_vec_envs=1,
    num_cpus=0,
    base_class="gymnasium",
)

env = SeededSB3VecEnvWrapper(gym_vec)

try:
    print("=" * 72)
    print("SHARED PPO INITIALIZATION TEST")
    print("=" * 72)

    # This previously failed at env.seed(42).
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=32,
        batch_size=32,
        seed=42,
        device="cpu",
        verbose=0,
    )

    print("PASS: PPO initialized with seed=42")

    observations = env.reset()

    print("Vector slots:", env.num_envs)
    print("Observation shape:", observations.shape)

    assert env.num_envs == 3
    assert observations.shape == (3, 18)
    assert np.all(np.isfinite(observations))

    for step in range(5):
        actions, _ = model.predict(
            observations,
            deterministic=False,
        )

        observations, rewards, dones, infos = (
            env.step(actions)
        )

        assert observations.shape == (3, 18)
        assert rewards.shape == (3,)
        assert np.all(np.isfinite(rewards))

        print(
            f"Step {step + 1} | "
            f"actions={actions.tolist()} | "
            f"rewards={np.round(rewards, 4).tolist()}"
        )

    print("\nPASS: seeded reset")
    print("PASS: batched PPO actions")
    print("PASS: shared SUMO stepping")
    print("SHARED PPO INITIALIZATION TEST COMPLETED")

finally:
    env.close()
