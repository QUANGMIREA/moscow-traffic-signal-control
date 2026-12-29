"""Step 5.17a: action-mask boundary and live SUMO consistency smoke test.

Run from project root: python tests/test_action_masks.py
No policy training. Uses diagnostic seed 2027, not a held-out test seed.
"""
from collections import Counter

import numpy as np
from action_mask_rules import mask_for_phase
from multi_tls_parallel_env import MoscowTLSParallelEnv


def check_boundary_cases():
    cases = [
        (1, None, [1, 0]),
        (3, None, [1, 0]),
        (0, 0.0, [1, 0]),
        (0, 9.0, [1, 0]),
        (0, 10.0, [1, 1]),
        (2, 24.0, [1, 1]),
        (2, 25.0, [1, 1]),
        (2, 26.0, [0, 1]),
        (2, 29.0, [0, 1]),
        (2, 30.0, [0, 1]),
    ]
    for phase, elapsed, expected in cases:
        mask = mask_for_phase(phase, elapsed, 10, 30, 5)
        assert mask.tolist() == [bool(i) for i in expected], (
            phase, elapsed, mask, expected
        )
    print('PASS: action mask threshold and transition boundary checks')


def main():
    print('=' * 88)
    print('STEP 5.17a — MASK PRE-SAMPLING SMOKE TEST')
    print('=' * 88)
    check_boundary_cases()

    env = MoscowTLSParallelEnv(
        episode_seconds=600,
        decision_interval=5,
        demand_scale=4.0,
        min_green=10,
        max_green=30,
        include_neighbor_obs=False,
        pressure_beta=0.0,
        enforce_action_masks=True,
    )
    agents = ('A2', 'A3', 'A4')
    mask_counts = {a: Counter() for a in agents}
    forbidden_events = {a: Counter() for a in agents}
    steps = 0
    try:
        observations, _ = env.reset(seed=2027)
        while env.agents:
            actions = {}
            for a in agents:
                mask = env.action_masks(a)
                assert mask.shape == (2,)
                assert mask.dtype == np.bool_
                assert bool(mask.any())
                kind = tuple(bool(x) for x in mask)
                mask_counts[a][str(kind)] += 1

                # Diverse deterministic requests in *free choice* states.
                # Single-choice states use the only valid action.
                if kind == (True, False):
                    action = 0
                elif kind == (False, True):
                    action = 1
                else:
                    if a == 'A2':
                        action = 1
                    elif a == 'A3':
                        action = int(steps % 3 == 0)
                    else:
                        action = int(steps % 7 == 0)
                assert bool(mask[action])
                actions[a] = action

            observations, rewards, terminations, truncations, infos = env.step(actions)
            steps += 1
            for a in agents:
                forbidden_events[a]['rejected_min_green'] += sum(
                    event == 'rejected_min_green' for event in infos[a]['outcomes']
                )
                # Force may occur only on a decision boundary where the
                # mask itself requires switch=1; never mid-interval.
                if infos[a]['outcomes'][0] == 'forced_max_green':
                    assert actions[a] == 1, (a, steps)
                    forbidden_events[a]['forced_at_decision_with_switch'] += 1
                forbidden_events[a]['forced_mid_interval'] += sum(
                    event == 'forced_max_green' for event in infos[a]['outcomes'][1:]
                )
                assert np.isfinite(rewards[a])
                assert env.observation_space(a).contains(observations[a])
            if any(terminations.values()):
                raise RuntimeError('Unexpected early termination')

        assert steps == 120
        assert all(truncations.values())
        print('Completed ticks:', steps, '| SUMO seconds:', infos['A2']['sim_time'])
        for a in agents:
            print(a, '| masks:', dict(mask_counts[a]), '| invalid events:', dict(forbidden_events[a]))
            assert forbidden_events[a]['rejected_min_green'] == 0, a
            assert forbidden_events[a]['forced_mid_interval'] == 0, a
            assert infos[a]['rejected_switches'] == 0, a
            assert infos[a]['forced_switches'] == forbidden_events[a]['forced_at_decision_with_switch'], a
        print('PASS: sampled diagnostic actions obey pre-decision mask')
        print('PASS: no rejected min-green requests')
        print('PASS: compulsory max-green switches are sampled only at decisions')
        print('PASS: no unrequested mid-interval max-green switches')
        print('PASS: three agents share one SUMO simulation')
        print('ACTION MASK SMOKE TEST COMPLETED')
    finally:
        env.close()


if __name__ == '__main__':
    main()
