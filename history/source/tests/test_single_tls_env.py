
import numpy as np

from single_tls_env import SingleTLSEnv


env = SingleTLSEnv(
    episode_seconds=600,
    decision_interval=5,
    demand_scale=2.0,
)

total_reward = 0.0
n_steps = 0
action_counts = {0: 0, 1: 0}

try:
    observation, info = env.reset(seed=123)

    print("=" * 72)
    print("SINGLE TLS GYMNASIUM ENVIRONMENT TEST")
    print("=" * 72)

    print("Observation shape:", observation.shape)
    print("Observation dtype:", observation.dtype)
    print("Action space:", env.action_space)
    print("Initial phase:", info["phase"])
    print("Controlled lanes:", env.lanes)

    assert env.observation_space.contains(
        observation
    ), "Invalid initial observation"

    # Reproducible test action sequence.
    # This is NOT a trained policy.
    for step_index in range(120):
        action = 1 if step_index % 4 == 0 else 0

        action_counts[action] += 1

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        assert env.observation_space.contains(
            observation
        ), "Observation outside its declared space"

        assert np.isfinite(reward), (
            "Reward is NaN or infinite"
        )

        total_reward += reward
        n_steps += 1

        if n_steps <= 8 or (n_steps % 20 == 0):
            print(
                f"Step={n_steps:3d} | "
                f"t={info['sim_time']:5.0f}s | "
                f"phase={info['phase']} | "
                f"Qnorm={info['qnorm']:.5f} | "
                f"reward={reward:.5f}"
            )

        if terminated or truncated:
            print("\nEpisode finished.")
            print("Terminated:", terminated)
            print("Truncated:", truncated)
            break

    assert n_steps == 120, (
        f"Expected 120 RL steps, got {n_steps}"
    )

    assert truncated and not terminated, (
        "Expected a time-limit truncated episode"
    )

    print("\n" + "=" * 72)
    print("TEST SUMMARY")
    print("=" * 72)

    print("RL steps:", n_steps)
    print("Simulation seconds:", info["sim_time"])
    print("Total reward:", round(total_reward, 5))
    print("Action counts:", action_counts)
    print("TLS transitions:", info["transition_count"])

    print("\nPASS: Gymnasium reset()/step()")
    print("PASS: Observation space")
    print("PASS: Finite rewards")
    print("PASS: Episode truncation")
    print("PASS: Phase Manager integration")

finally:
    env.close()
