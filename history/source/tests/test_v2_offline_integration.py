"""No-SUMO mechanical regression for V2 observation layout and downstream API.

Runs with only NumPy installed; injects simple stubs for TraCI and the V1
class to verify V2's 36D assembly and observation semantics. THIS DOES NOT
substitute for the real SUMO integration smoke test.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

class FakeBox:
    def __init__(self, low, high, shape, dtype):
        self.shape = shape
    def contains(self, obs):
        return obs.shape == self.shape and np.isfinite(obs).all() and np.all(obs >= 0)

module_gym = ModuleType('gymnasium')
module_gym.spaces = SimpleNamespace(Box=FakeBox)
sys.modules['gymnasium'] = module_gym

LANES = {
    'A2': ('inA2_0', 'inA2_1'),
    'A3': ('inA3_0',),
    'A4': ('inA4_0', 'inA4_1', 'inA4_2'),
}
OUT = {
    'A2': ('outA2_0', 'outA2_1'),
    'A3': ('outA3_0', 'outA3_1'),
    'A4': ('outA4_0', 'outA4_1'),
}
ALL = tuple([lane for lanes in LANES.values() for lane in lanes]
            + [lane for lanes in OUT.values() for lane in lanes])
OCC = {name: 30.0 for name in ALL}
HALT = {name: 3.0 for name in ALL}
OCC.update({'outA2_0': 30, 'outA2_1': 90, 'outA3_0': 80, 'outA3_1': 20})
HALT.update({'outA2_0': 4, 'outA2_1': 6})

module_traci = ModuleType('traci')
module_traci.lane = SimpleNamespace(
    getIDList=lambda: ALL,
    getLength=lambda lane: 75.0,
    getLastStepOccupancy=lambda lane: OCC[lane],
    getLastStepHaltingNumber=lambda lane: HALT[lane],
)
module_traci.simulation = SimpleNamespace(getTime=lambda: 20.0)
sys.modules['traci'] = module_traci

class FakeV1:
    metadata = {'name': 'fake-v1'}
    def _queue_values(self, agent):
        return [HALT[lane]/10.0 for lane in LANES[agent]]
    def _qnorm(self, agent):
        return float(np.mean(self._queue_values(agent)))
    def observation_space(self, agent):
        return self.observation_spaces[agent]

v1 = ModuleType('multi_tls_parallel_env')
v1.MoscowTLSParallelEnv = FakeV1
v1.PRESSURE_MOVEMENT_CSV = BASE/'fake_movement_file_not_used.csv'
v1.MAX_NEIGHBORS = 2
v1.NEIGHBOR_FEATURES = 7
v1.UPSTREAM_NEIGHBORS = {'A2': ('A3','A4'), 'A3':('A2',), 'A4':('A3',)}
sys.modules['multi_tls_parallel_env'] = v1

from v2_downstream_env import MoscowTLSDownstreamV2Env


def make_agent_env(neighbor: bool):
    obj = object.__new__(MoscowTLSDownstreamV2Env)
    obj.possible_agents = ['A2','A3','A4']
    obj.max_lanes = 5
    obj.max_green = 30
    obj.include_neighbor_obs = neighbor
    obj.downstream_lanes = OUT
    obj._downstream_validated = False
    obj.downstream_capacity = {}
    obj.tracker = {
        'A2': {'phase': 0, 'green_since': 0.0},
        'A3': {'phase': 2, 'green_since': 10.0},
        'A4': {'phase': 0, 'green_since': None},
    }
    obj.observation_spaces = {
        a: FakeBox(0,np.inf,(36,),np.float32) for a in obj.possible_agents
    }
    return obj


def main():
    q = make_agent_env(False)
    qn = make_agent_env(True)
    for agent in q.possible_agents:
        obs = q._observation(agent)
        neighbor_obs = qn._observation(agent)
        assert obs.dtype == neighbor_obs.dtype == np.float32
        assert obs.shape == neighbor_obs.shape == (36,)
        np.testing.assert_array_equal(obs[:22], neighbor_obs[:22])
        assert np.count_nonzero(obs[22:]) == 0
        # Each agent's first neighbor slot should be valid.
        assert neighbor_obs[28] == 1.0
    np.testing.assert_allclose(q._observation('A2')[18:22], [0.6,0.9,0.5,0.5])
    np.testing.assert_allclose(q._observation('A3')[18:22], [0.5,0.8,0.3,0.5])
    assert q._observation('A3')[29:36].tolist() == [0.0]*7
    assert qn._observation('A3')[35] == 0.0
    print('PASS: mock TraCI returns identical 18D local+4D downstream for neighbor/no-neighbor')
    print('PASS: 36D fixed policy input, 14 zero-pad, 7D neighbor slots and validity flags')
    print('PASS: outgoing occupancy/halting calculations, no native SUMO required')
    print('TEST_V2_OFFLINE_INTEGRATION COMPLETED')


if __name__ == '__main__':
    main()
