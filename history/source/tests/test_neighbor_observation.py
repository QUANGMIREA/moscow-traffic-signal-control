
import numpy as np

from multi_tls_parallel_env import (
    MoscowTLSParallelEnv,
    UPSTREAM_NEIGHBORS,
    MAX_NEIGHBORS,
    NEIGHBOR_FEATURES,
)


AGENTS = ["A2", "A3", "A4"]

env = MoscowTLSParallelEnv(
    episode_seconds=600,
    decision_interval=5,
    demand_scale=4.0,
    include_neighbor_obs=True,
)


def validate_observations(observations):
    for agent in AGENTS:
        obs = observations[agent]

        assert obs.shape == (32,)
        assert obs.dtype == np.float32
        assert env.observation_space(
            agent
        ).contains(obs)

        neighbors = UPSTREAM_NEIGHBORS[agent]

        for slot in range(MAX_NEIGHBORS):
            start = 18 + slot * NEIGHBOR_FEATURES
            block = obs[
                start:start + NEIGHBOR_FEATURES
            ]

            if slot >= len(neighbors):
                assert np.allclose(
                    block, 0.0
                ), (
                    f"{agent}: invalid padding "
                    f"in slot {slot}"
                )
                continue

            neighbor = neighbors[slot]

            # Verify that the copied neighbor
            # queue matches its actual state.
            expected_queue = env._qnorm(
                neighbor
            )

            assert np.isclose(
                block[0],
                expected_queue,
                atol=1e-6,
            ), (
                f"{agent}: neighbor queue mismatch"
            )

            # Four one-hot phase entries.
            neighbor_phase = env.tracker[
                neighbor
            ]["phase"]

            expected_onehot = np.zeros(
                4, dtype=np.float32
            )
            expected_onehot[
                neighbor_phase
            ] = 1.0

            assert np.allclose(
                block[1:5],
                expected_onehot,
            ), (
                f"{agent}: neighbor phase mismatch"
            )

            assert 0.0 <= block[5] <= 1.0

            # Valid neighbor mask.
            assert block[6] == 1.0


try:
    observations, infos = env.reset(seed=123)

    print("=" * 78)
    print("PPO-QN NEIGHBOR OBSERVATION TEST")
    print("=" * 78)

    print("Agents:", env.agents)

    for agent in AGENTS:
        print(
            f"{agent}: "
            f"obs_shape={observations[agent].shape}"
            f" | upstream="
            f"{UPSTREAM_NEIGHBORS[agent]}"
        )

    validate_observations(observations)

    steps = 0
    total_rewards = {
        agent: 0.0 for agent in AGENTS
    }

    while env.agents:
        actions = {
            "A2": int(steps % 4 == 0),
            "A3": int(steps % 6 == 0),
            "A4": int(steps % 8 == 0),
        }

        (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        ) = env.step(actions)

        steps += 1

        validate_observations(observations)

        for agent in AGENTS:
            assert np.isfinite(
                rewards[agent]
            )

            total_rewards[agent] += (
                rewards[agent]
            )

        if steps in (1, 30, 60, 90, 120):
            print(
                f"step={steps:3d} "
                f"| t={infos['A2']['sim_time']:.0f}s"
                f" | neighborQ(A2)="
                f"{observations['A2'][18]:.5f},"
                f"{observations['A2'][25]:.5f}"
            )

    assert steps == 120
    assert all(truncations.values())
    assert not any(terminations.values())

    print("\nTotal rewards:")
    for agent in AGENTS:
        print(
            f"  {agent}: "
            f"{total_rewards[agent]:.5f}"
        )

    print("\nPASS: observation shape = (32,)")
    print("PASS: valid upstream-neighbor masks")
    print("PASS: neighbor queues match SUMO state")
    print("PASS: neighbor phases match SUMO state")
    print("PASS: finite rewards and episode truncation")
    print("PPO-QN OBSERVATION TEST COMPLETED")

finally:
    env.close()
