"""Corrected TraCI Lane occupancy adapters. Historical modules remain read-only."""
from math import isfinite
from statistics import mean

import traci

from teacher_revision_reward import RevisionRewardEnv, pressure_terms as legacy_pressure_terms
from v2_downstream_env import MoscowTLSDownstreamV2Env

THRESHOLD = .8
OBS36 = (18, 19, 21)
OBS40 = (22, 23, 25)


def occupancy_fraction(raw):
    value = float(raw)
    if not isfinite(value) or value < 0:
        raise ValueError(f'Invalid lane occupancy {raw}')
    return min(value, 1.)


def occupancy_features(values):
    fractions = tuple(map(occupancy_fraction, values))
    if not fractions:
        raise ValueError('Missing downstream lanes')
    return mean(fractions), max(fractions), mean(v >= THRESHOLD for v in fractions)


def pressure_terms(differences, raw_occupancies):
    signed, absolute, _ = legacy_pressure_terms(differences, (0.,))
    return signed, absolute, mean(max(0., occupancy_fraction(v) - THRESHOLD) for v in raw_occupancies)


class MeasuredRewardEnv(RevisionRewardEnv):
    def __init__(self, *, corrected, observer, **kwargs):
        self.corrected = corrected
        self.observer = observer
        super().__init__(**kwargs)

    def _downstream_features(self, agent):
        if not self.corrected:
            return super()._downstream_features(agent)
        if not self._downstream_validated:
            available = set(traci.lane.getIDList())
            lanes = {lane for group in self.downstream_lanes.values() for lane in group}
            if not lanes <= available:
                raise RuntimeError(f'Missing downstream lanes: {sorted(lanes - available)}')
            self.downstream_capacity = {lane: max(1.,traci.lane.getLength(lane)/7.5) for lane in lanes}
            self._downstream_validated = True
        lanes = self.downstream_lanes[agent]
        occ = [traci.lane.getLastStepOccupancy(lane) for lane in lanes]
        avg, peak, blocked = occupancy_features(occ)
        halted = mean(traci.lane.getLastStepHaltingNumber(lane)/self.downstream_capacity[lane] for lane in lanes)
        return avg, peak, halted, blocked

    def _pressure(self, agent):
        normalized = {lane:traci.lane.getLastStepVehicleNumber(lane)/self._capacities[lane]
                      for lane in self.pressure_lanes[agent]}
        movement = (normalized[u]-normalized[v] for u,v in self.pressure_movements[agent])
        lanes = self.downstream_lanes[agent]
        raw = [traci.lane.getLastStepOccupancy(lane) for lane in lanes]
        terms = (pressure_terms if self.corrected else legacy_pressure_terms)(movement,raw)
        self._reward_samples[agent].append(terms)
        self.observer(agent,lanes,raw,terms[2])
        return 0.


def install_40d(env, topology, corrected):
    """Replace only the three occupancy features at the same simulator state."""
    original = env._observation
    def observation(agent):
        values = original(agent)
        if corrected:
            raw = [traci.lane.getLastStepOccupancy(lane) for lane in topology[agent]['outgoing']]
            values[list(OBS40)] = occupancy_features(raw)
        return values
    env._observation = observation
    return env
