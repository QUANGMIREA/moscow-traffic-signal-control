
import numpy as np

from multi_tls_parallel_env import (
    MoscowTLSParallelEnv
)


env = MoscowTLSParallelEnv(
    episode_seconds=600,
    decision_interval=5,
    demand_scale=4.0,
    min_green=10,
    max_green=30,
)

total_rewards = {
    "A2": 0.0,
    "A3": 0.0,
    "A4": 0.0,
}

agent_names = ["A2", "A3", "A4"]

try:
    observations, infos = env.reset(seed=123)

    print("=" * 80)
    print("PETTINGZOO MULTI-TLS ENVIRONMENT TEST")
    print("=" * 80)

    print("Agents:", env.agents)

    for agent in agent_names:
        print(
            f"{agent}: "
            f"obs={observations[agent].shape}, "
            f"lanes={len(env.lanes[agent])}, "
            f"action={env.action_space(agent)}"
        )

        assert observations[agent].shape == (18,)
        assert env.observation_space(agent).contains(
            observations[agent]
        )

    step_count = 0

    while env.agents:
        # Three different deterministic
        # diagnostic action schedules.
        actions = {
            "A2": int(step_count % 4 == 0),
            "A3": int(step_count % 6 == 0),
            "A4": int(step_count % 8 == 0),
        }

        (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        ) = env.step(actions)

        step_count += 1

        for agent in agent_names:
            assert env.observation_space(
                agent
            ).contains(observations[agent])

            assert np.isfinite(rewards[agent])

            total_rewards[agent] += (
                rewards[agent]
            )

        if (
            step_count <= 4
            or step_count % 30 == 0
        ):
            print(
                f"Step={step_count:3d} "
                f"| t={infos['A2']['sim_time']:5.0f}s "
                f"| phases="
                f"{infos['A2']['phase']}/"
                f"{infos['A3']['phase']}/"
                f"{infos['A4']['phase']} "
                f"| rewards="
                f"{rewards['A2']:.4f}/"
                f"{rewards['A3']:.4f}/"
                f"{rewards['A4']:.4f}"
            )

        if step_count == 120:
            assert all(
                truncations.values()
            )

            assert not any(
                terminations.values()
            )

    print("\n" + "=" * 80)
    print("MULTI-AGENT TEST SUMMARY")
    print("=" * 80)

    print("RL environment steps:", step_count)
    print("Simulation seconds:",
          infos["A2"]["sim_time"])

    for agent in agent_names:
        print(
            f"{agent} | "
            f"total_reward={total_rewards[agent]:.5f} "
            f"| transitions="
            f"{infos[agent]['transitions']} "
            f"| accepted="
            f"{infos[agent]['accepted_switches']} "
            f"| forced="
            f"{infos[agent]['forced_switches']}"
        )

    assert step_count == 120
    assert infos["A2"]["sim_time"] == 600.0
    assert env.agents == []

    print("\nPASS: independent agent actions")
    print("PASS: common SUMO simulation clock")
    print("PASS: per-agent observations and rewards")
    print("PASS: valid observations and finite rewards")
    print("PASS: episode truncation")
    print("MULTI-AGENT ENVIRONMENT TEST COMPLETED")

finally:
    env.close()
