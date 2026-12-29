"""Reward instrumentation using the frozen V2 transition and observation code."""
from __future__ import annotations

from collections import defaultdict
from math import isfinite
from statistics import mean

import traci

from v2_downstream_env import MoscowTLSDownstreamV2Env


def pressure_terms(differences, raw_occupancies):
    """SUMO reports lane occupancy in percent."""
    differences = tuple(differences)
    occupancies = tuple(raw_occupancies)
    if not differences or not occupancies or not all(map(isfinite, differences + occupancies)):
        raise ValueError('Expected finite audited pressure movements and downstream lanes')
    return (
        abs(sum(differences)) / len(differences),
        mean(map(abs, differences)),
        mean(max(0., min(max(value / 100., 0.), 1.) - .8) for value in occupancies),
    )


class RevisionRewardEnv(MoscowTLSDownstreamV2Env):
    """Observe each post-step reward sample without changing V2 control."""

    def __init__(self, *, beta, spillback_weight, absolute_pressure, **kwargs):
        for weight in (beta, spillback_weight):
            if not isfinite(weight) or weight < 0:
                raise ValueError('Expected finite nonnegative reward weights')
        super().__init__(pressure_beta=0., **kwargs)
        self.beta = beta
        self.spillback_weight = spillback_weight
        self.absolute_pressure = absolute_pressure
        self._load_pressure_movements()
        self._reward_samples = defaultdict(list)

    def reset(self, *args, **kwargs):
        result = super().reset(*args, **kwargs)
        lanes = set().union(*self.pressure_lanes.values())
        missing = lanes - set(traci.lane.getIDList())
        if missing:
            raise RuntimeError(f'Missing pressure lanes: {sorted(missing)}')
        self._capacities = {lane: max(1., traci.lane.getLength(lane) / 7.5) for lane in sorted(lanes)}
        self._reward_samples.clear()
        return result

    def _pressure(self, agent):
        normalized = {lane: traci.lane.getLastStepVehicleNumber(lane) / self._capacities[lane]
                      for lane in self.pressure_lanes[agent]}
        differences = (normalized[u] - normalized[d] for u, d in self.pressure_movements[agent])
        occupancies = (traci.lane.getLastStepOccupancy(lane) for lane in self.downstream_lanes[agent])
        self._reward_samples[agent].append(pressure_terms(differences, occupancies))
        return 0.

    def step(self, actions):
        self._reward_samples.clear()
        obs, rewards, terms, truncs, infos = super().step(actions)
        for agent, info in infos.items():
            samples = self._reward_samples[agent]
            if len(samples) != self.decision_interval:
                raise RuntimeError(f'Unexpected substep count: {agent} {len(samples)}')
            signed, absolute, spillback = map(mean, zip(*samples))
            pressure = absolute if self.absolute_pressure else signed
            rewards[agent] -= self.beta * pressure + self.spillback_weight * spillback
            info.update(mean_signed_pressure=signed, mean_absolute_pressure=absolute,
                        mean_spillback_proxy=spillback, pressure_beta=self.beta,
                        spillback_weight=self.spillback_weight, mean_pressure_component=pressure)
        return obs, rewards, terms, truncs, infos


def self_test():
    from math import isclose

    signed, absolute, spillback = pressure_terms((.6, -.6), (95.,))
    assert signed == 0. and absolute == .6 and isclose(spillback, .15)
    signed, absolute, spillback = pressure_terms((.6, .2), (50., 110.))
    assert isclose(signed, absolute) and isclose(spillback, .1)
    for bad in ((), (float('nan'),)):
        try:
            pressure_terms(bad, (80.,))
        except ValueError:
            continue
        raise AssertionError('Malformed movement samples accepted')
    print('PASS 5.42 offline reward terms', flush=True)


def smoke():
    import numpy as np

    import teacher_revision_common as common
    import step_5_34_rl_baselines as old
    from v2_maskable_experiment import train_routes

    path = train_routes()[0].path
    options = dict(route_file=path, episode_seconds=100, decision_interval=5, demand_scale=4.,
                   min_green=10, max_green=30, include_neighbor_obs=True, enforce_action_masks=True)

    def trace(env, beta=0., spillback=0.):
        samples = []
        try:
            obs, _ = env.reset(seed=2028)
            for tick in range(20):
                mask = old.masks(env)
                action = mask.argmax(axis=1)
                next_obs, rewards, done, info = old.step(env, action)
                assert done == (tick == 19)
                for agent in old.AGENTS:
                    row = info[agent]
                    expected = -row['mean_queue_component']
                    if isinstance(env, RevisionRewardEnv):
                        assert row['mean_absolute_pressure'] + 1e-12 >= row['mean_signed_pressure']
                        assert 0. <= row['mean_spillback_proxy'] <= .2 + 1e-12
                        expected -= beta * row['mean_absolute_pressure'] + spillback * row['mean_spillback_proxy']
                    np.testing.assert_allclose(rewards[old.AGENTS.index(agent)], expected, atol=1e-7)
                samples.append((old.batch(obs) if tick == 0 else samples[-1][2], mask,
                                next_obs, rewards, info[old.AGENTS[0]]['traffic_counts']))
        finally:
            env.close()
        return samples

    baseline = trace(MoscowTLSDownstreamV2Env(pressure_beta=0., **options))
    for beta, spillback in [(0., 0.), (.1, .3)]:
        candidate = trace(RevisionRewardEnv(beta=beta, spillback_weight=spillback,
                                          absolute_pressure=True, **options), beta, spillback)
        for expected, actual in zip(baseline, candidate, strict=True):
            for index in range(4 if beta == spillback == 0. else 3):
                np.testing.assert_array_equal(expected[index], actual[index])
            assert expected[4] == actual[4]
    attempt = common.stage(common.folder(42), 'preflight_reward_smoke')
    common.write(attempt / 'smoke.json', {'passed': True, 'sumo_seed': 2028, 'route_sha': common.sha(path),
                 'source_sha': common.sha(__file__), 'simulated_seconds_per_run': 100,
                 'sumo_runs': 3, 'study_cases': 0})
    print(f'PASS 5.42 real SUMO reward smoke: {attempt}', flush=True)


if __name__ == '__main__':
    import sys

    self_test()
    if sys.argv[1:] == ['--smoke']:
        smoke()
