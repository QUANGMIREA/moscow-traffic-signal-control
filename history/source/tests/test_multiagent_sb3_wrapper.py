
import numpy as np
import supersuit as ss

from multi_tls_parallel_env import MoscowTLSParallelEnv


env = MoscowTLSParallelEnv(
    episode_seconds=600,
    decision_interval=5,
    demand_scale=4.0,
)

# One SUMO instance containing three agents.
vec_env = ss.pettingzoo_env_to_vec_env_v1(env)

# Convert to Stable-Baselines3 VecEnv.
# One copy only: do not start parallel SUMO processes.
vec_env = ss.concat_vec_envs_v1(
    vec_env,
    num_vec_envs=1,
    num_cpus=0,
    base_class="stable_baselines3",
)

try:
    observations = vec_env.reset()

    print("=" * 75)
    print("PARAMETER-SHARING VECTOR ENV TEST")
    print("=" * 75)

    print("Vector environments:", vec_env.num_envs)
    print("Observation shape:", observations.shape)
    print("Observation dtype:", observations.dtype)
    print("Observation space:", vec_env.observation_space)
    print("Action space:", vec_env.action_space)

    assert vec_env.num_envs == 3
    assert observations.shape == (3, 18)
    assert np.all(np.isfinite(observations))

    for step in range(10):
        # Order: A2, A3, A4.
        # Each receives a different action sequence.
        actions = np.asarray(
            [
                int(step % 2 == 0),
                int(step % 3 == 0),
                int(step % 4 == 0),
            ],
            dtype=np.int64,
        )

        observations, rewards, dones, infos = (
            vec_env.step(actions)
        )

        assert observations.shape == (3, 18)
        assert rewards.shape == (3,)
        assert dones.shape == (3,)
        assert len(infos) == 3

        assert np.all(np.isfinite(observations))
        assert np.all(np.isfinite(rewards))

        print(
            f"Step={step + 1:02d} "
            f"| actions={actions.tolist()} "
            f"| rewards={np.round(rewards, 4).tolist()} "
            f"| t={infos[0]['sim_time']:.0f}s"
        )

    print("\nPASS: vector size = 3 agents")
    print("PASS: batched observations (3,18)")
    print("PASS: independent action batch")
    print("PASS: three separate rewards")
    print("PASS: SB3-compatible VecEnv interface")
    print("VECTOR ENV TEST COMPLETED")

finally:
    vec_env.close()
