from collections import defaultdict
from math import isfinite
from statistics import mean
from types import MethodType

import numpy as np
import traci
from gymnasium import spaces

from movements import load_movement_topology
from signal_environment import (
    PRESSURE_MOVEMENT_CSV,
    UPSTREAM_NEIGHBORS,
    MoscowTLSParallelEnv,
)


def downstream(samples, threshold=0.8):
    if not samples:
        raise ValueError("Missing downstream lane set")
    occ = [occupancy_fraction(raw) for raw, _ in samples]
    return (
        mean(occ),
        max(occ),
        mean(q for _, q in samples),
        mean(v >= threshold for v in occ),
    )


def terms(diffs, samples, k_occ, k_queue):
    return (
        abs(mean(diffs)),
        mean(map(abs, diffs)),
        mean(max(0.0, occupancy_fraction(v) - k_occ) for v, _ in samples),
        mean(max(0.0, q - k_queue) for _, q in samples),
    )


def build(
    route, trip, scale, horizon, footprint, config, collector=None, neighbor=True
):
    import network as core

    base_options = dict(
        episode_seconds=horizon,
        decision_interval=5,
        demand_scale=float(scale),
        min_green=10,
        max_green=30,
        route_file=route,
        tripinfo_output=trip,
        include_neighbor_obs=neighbor,
        pressure_beta=0.0,
        enforce_action_masks=True,
    )
    if footprint == 3:
        env = MoscowTLSParallelEnv(**base_options, pad_local_to_32=True)
        env.obs_size = 36
        env.observation_spaces = {
            a: spaces.Box(0.0, np.inf, (36,), dtype=np.float32)
            for a in env.possible_agents
        }
        outgoing = load_movement_topology(PRESSURE_MOVEMENT_CSV)
        env._load_pressure_movements()
        movement = env.pressure_movements
        peers = UPSTREAM_NEIGHBORS
    elif footprint == 7:
        top = core.topology()
        env = core.make_env(route, trip, top, core.ADDITIONAL7, neighbor, horizon)
        env.demand_scale = float(scale)
        outgoing = {a: tuple(v["outgoing"]) for a, v in top.items()}
        movement = {
            a: tuple(
                sorted({tuple(p) for phase in v["phase_pairs"].values() for p in phase})
            )
            for a, v in top.items()
        }
        peers = {a: v["neighbors"] for a, v in top.items()}
    else:
        raise ValueError(f"Unsupported footprint {footprint}")

    beta, weight = config.get("beta", 0.0), config.get("lambda", 0.0)
    occ_threshold, queue_threshold = (
        config.get("k_occ", 0.8),
        config.get("k_queue", 0.5),
    )
    penalty_key = config.get("penalty", "none")
    if penalty_key not in ("occ", "queue", "none"):
        raise ValueError(penalty_key)
    size = 15 + footprint + 4 + 14
    capacities = {}
    observed = {}
    cache_time = None
    samples_by_agent = defaultdict(list)

    def capacity(lane):
        if lane not in capacities:
            capacities[lane] = max(1.0, traci.lane.getLength(lane) / 7.5)
        return capacities[lane]

    def snapshot(lanes, now):
        nonlocal cache_time
        if now != cache_time:
            observed.clear()
            cache_time = now
        for lane in lanes:
            if lane not in observed:
                observed[lane] = (
                    float(traci.lane.getLastStepOccupancy(lane)),
                    traci.lane.getLastStepHaltingNumber(lane) / capacity(lane),
                )
        return [observed[lane] for lane in lanes]

    def observation(self, agent):
        now = traci.simulation.getTime()
        q = self._queue_values(agent)
        n = len(q)
        if not 1 <= n <= 5:
            raise RuntimeError(f"Invalid lane count {n}")

        def phase(a):
            p = self.tracker[a]
            since = p["green_since"]
            elapsed = (
                0.0
                if since is None
                else min(max((now - since) / self.max_green, 0.0), 1.0)
            )
            return [float(p["phase"] == k) for k in range(4)] + [elapsed]

        values = q + [0.0] * (5 - n) + [1.0] * n + [0.0] * (5 - n) + phase(agent)
        values.extend(float(a == agent) for a in self.possible_agents)
        values.extend(downstream(snapshot(outgoing[agent], now)))
        neighbors = peers[agent] if neighbor else []
        for i in range(2):
            if i >= len(neighbors):
                values.extend([0.0] * 7)
            else:
                other = neighbors[i]
                values.extend([self._qnorm(other), *phase(other), 1.0])
        obs = np.asarray(values, dtype=np.float32)
        if obs.shape != (size,) or not self.observation_space(agent).contains(obs):
            raise RuntimeError(f"Invalid corrected observation {agent}")
        return obs

    def pressure(self, agent):
        now = traci.simulation.getTime()
        samples = snapshot(outgoing[agent], now)
        scores = {
            l: traci.lane.getLastStepVehicleNumber(l) / capacity(l)
            for l in sorted({l for pair in movement[agent] for l in pair})
        }
        components = terms(
            [scores[u] - scores[v] for u, v in movement[agent]],
            samples,
            occ_threshold,
            queue_threshold,
        )
        samples_by_agent[agent].append(components)
        if collector is not None:
            collector.lanes(now, agent, outgoing[agent], samples)
        return 0.0

    parent_reset, parent_step = env.reset, env.step

    def reset(self, *args, **kwargs):
        nonlocal cache_time
        capacities.clear()
        observed.clear()
        cache_time = None
        return parent_reset(*args, **kwargs)

    def step(self, actions):
        samples_by_agent.clear()
        obs, rewards, terms_done, trunc, infos = parent_step(actions)
        for agent, info in infos.items():
            samples = samples_by_agent[agent]
            if len(samples) != 5:
                raise RuntimeError("Expected exactly five reward samples")
            signed, absolute, s_occ, s_queue = map(mean, zip(*samples, strict=True))
            penalty = {"occ": s_occ, "queue": s_queue, "none": 0.0}[penalty_key]
            pressure_term = signed if config.get("pressure") == "signed" else absolute
            contribution = weight * penalty
            queue = info["mean_queue_component"]
            if abs(rewards[agent] + queue) > 1e-10:
                raise RuntimeError("Original queue reward mismatch")
            rewards[agent] -= beta * pressure_term + contribution
            info.update(
                signed_pressure=signed,
                absolute_pressure=absolute,
                spill_occ=s_occ,
                spill_queue=s_queue,
                weighted_penalty=contribution,
                reward_corrected=rewards[agent],
                corrected_observation=True,
            )
        if collector is not None:
            collector.decision(infos)
        return obs, rewards, terms_done, trunc, infos

    env._observation = MethodType(observation, env)
    env._pressure = MethodType(pressure, env)
    env.reset = MethodType(reset, env)
    env.step = MethodType(step, env)
    return env


def occupancy_fraction(raw):
    value = float(raw)
    if not isfinite(value) or value < 0:
        raise ValueError(f"Invalid lane occupancy {raw}")
    return min(value, 1.0)
