"""V2 independent downstream-aware 2x2 environment (no changes to v1).

Install beside tests/multi_tls_parallel_env.py and action_mask_rules.py.
DO NOT use old v1 checkpoints here: V2 observation length is always 36.
V2 changes ONLY observation, not Phase Manager / reward / network.
"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces
import traci

from multi_tls_parallel_env import (
    MoscowTLSParallelEnv, PRESSURE_MOVEMENT_CSV,
    MAX_NEIGHBORS, NEIGHBOR_FEATURES, UPSTREAM_NEIGHBORS,
)
from v2_downstream_core import load_movement_topology, compute_downstream_features

LOCAL_V1_DIM = 18
DOWNSTREAM_DIM = 4
NEIGHBOR_TAIL_DIM = MAX_NEIGHBORS * NEIGHBOR_FEATURES
V2_OBS_DIM = LOCAL_V1_DIM + DOWNSTREAM_DIM + NEIGHBOR_TAIL_DIM  # 36


class MoscowTLSDownstreamV2Env(MoscowTLSParallelEnv):
    """Share four immediate-downstream features across ALL four ablation arms.

    Indices: [0:18] unchanged v1 local, [18:22] downstream measurements,
             [22:36] neighbor slots or fourteen *exact* zeros.
    """

    metadata = dict(MoscowTLSParallelEnv.metadata, name='moscow_tls_downstream_v2')

    def __init__(self, *args, **kwargs):
        if 'pad_local_to_32' in kwargs:
            raise ValueError('V2 owns 36D input layout; do not pass pad_local_to_32')
        super().__init__(*args, pad_local_to_32=True, **kwargs)
        if self.obs_size != 32:
            raise RuntimeError('V1 32D compatibility layer changed unexpectedly')
        # The same audited CSV as pressure reward, read even when beta==0.
        # This avoids asymmetric observation topology across factorial arms.
        self.downstream_lanes = load_movement_topology(PRESSURE_MOVEMENT_CSV)
        self.downstream_capacity = {}
        self._downstream_validated = False
        self.obs_size = V2_OBS_DIM
        self.observation_spaces = {
            a: spaces.Box(low=0.0, high=np.inf, shape=(V2_OBS_DIM,), dtype=np.float32)
            for a in self.possible_agents
        }

    def reset(self, *args, **kwargs):
        # A fresh SUMO instance can differ from an earlier one; validate again.
        self._downstream_validated = False
        self.downstream_capacity = {}
        return super().reset(*args, **kwargs)

    def _downstream_features(self, agent):
        lanes = self.downstream_lanes[agent]
        # Parent reset() calls child _observation() before it returns.
        if not self._downstream_validated:
            available = set(traci.lane.getIDList())
            all_lanes = {lane for each in self.downstream_lanes.values() for lane in each}
            missing = all_lanes - available
            if missing:
                raise RuntimeError(f'Missing audited downstream lanes in SUMO: {sorted(missing)}')
            self.downstream_capacity = {
                lane: max(1.0, float(traci.lane.getLength(lane)) / 7.5)
                for lane in sorted(all_lanes)
            }
            self._downstream_validated = True
        capacities = self.downstream_capacity
        observations = {
            lane: float(traci.lane.getLastStepOccupancy(lane)) for lane in lanes
        }
        halts = {
            lane: float(traci.lane.getLastStepHaltingNumber(lane)) for lane in lanes
        }
        return compute_downstream_features(lanes, observations, halts, capacities)

    def _observation(self, agent):
        """Faithfully preserve 18 local and 14 neighbor v1 features."""
        q = self._queue_values(agent)
        n = len(q)
        if n > self.max_lanes:
            raise RuntimeError(f'{agent}: exceeds local lane capacity')
        padded_queue = q + [0.0] * (self.max_lanes - n)
        lane_mask = [1.0] * n + [0.0] * (self.max_lanes - n)
        phase = self.tracker[agent]['phase']
        phase_onehot = [float(phase == k) for k in range(4)]
        green_since = self.tracker[agent]['green_since']
        now = float(traci.simulation.getTime())
        elapsed_norm = (
            0.0 if green_since is None
            else min(max((now - green_since) / self.max_green, 0.0), 1.0)
        )
        agent_indicator = [float(candidate == agent) for candidate in self.possible_agents]
        features = (padded_queue + lane_mask + phase_onehot
                    + [elapsed_norm] + agent_indicator)
        assert len(features) == LOCAL_V1_DIM
        features.extend(self._downstream_features(agent))

        if self.include_neighbor_obs:
            neighbors = UPSTREAM_NEIGHBORS[agent]
            if len(neighbors) > MAX_NEIGHBORS:
                raise RuntimeError(f'{agent}: too many neighbor slots')
            for slot in range(MAX_NEIGHBORS):
                if slot >= len(neighbors):
                    features.extend([0.0] * NEIGHBOR_FEATURES)
                    continue
                neighbor = neighbors[slot]
                neighbor_q = self._qnorm(neighbor)
                neighbor_phase = self.tracker[neighbor]['phase']
                neighbor_onehot = [float(neighbor_phase == k) for k in range(4)]
                neighbor_since = self.tracker[neighbor]['green_since']
                neighbor_elapsed = (
                    0.0 if neighbor_since is None
                    else min(max((now - neighbor_since) / self.max_green, 0.0), 1.0)
                )
                features.extend([neighbor_q] + neighbor_onehot + [neighbor_elapsed, 1.0])
        else:
            features.extend([0.0] * NEIGHBOR_TAIL_DIM)

        if len(features) != V2_OBS_DIM:
            raise RuntimeError(f'{agent}: wrong v2 obs feature count {len(features)}')
        obs = np.asarray(features, dtype=np.float32)
        if not self.observation_space(agent).contains(obs):
            raise RuntimeError(f'{agent}: non-finite or negative V2 observation')
        return obs
