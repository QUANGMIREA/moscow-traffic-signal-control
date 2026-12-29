
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import sumolib
import traci

from pettingzoo import ParallelEnv


ROOT = Path(__file__).resolve().parents[1]

NETWORK = (
    ROOT / "2026-10-28-02-48-30"
    / "osm.net.xml.gz"
)

ROUTES = (
    ROOT / "03_SUMO_Network"
    / "validation"
    / "moscow_test_routes.rou.xml"
)

ADDITIONAL = (
    ROOT / "04_Experiments"
    / "multi_agent_design"
    / "multi_tls_smoke.add.xml"
)

TLS = {
    "A2": "267758239",
    "A3": "267758240",
    "A4": "410985382",
}
UPSTREAM_NEIGHBORS = {
    "A2": ("A3", "A4"),
    "A3": ("A2",),
    "A4": ("A3",),
}

MAX_NEIGHBORS = 2
NEIGHBOR_FEATURES = 7


EXPECTED_STATES = {
    "A2": [
        "GGGrrrr", "yyyrrrr",
        "rrrGGGG", "rrryyyy",
    ],
    "A3": [
        "GGGrrrr", "yyyrrrr",
        "rrrGGGG", "rrryyyy",
    ],
    "A4": [
        "GGGrrrr", "Gyyrrrr",
        "GrrGGGg", "Grryyyy",
    ],
}


class MoscowTLSParallelEnv(ParallelEnv):
    """
    Three-agent synchronous SUMO environment.

    Each agent has its own observation, action,
    reward and phase tracker.

    This is a PPO-Q multi-agent environment,
    NOT yet a trained shared PPO policy.
    """

    metadata = {
        "name": "moscow_tls_parallel_v0",
        "render_modes": [],
        "is_parallelizable": True,
    }

    def __init__(
        self,
        episode_seconds=600,
        decision_interval=5,
        demand_scale=4.0,
        min_green=10,
        max_green=30,
        tripinfo_output=None,
        include_neighbor_obs=False,
    ):
        if (
            episode_seconds <= 0
            or decision_interval <= 0
            or episode_seconds % decision_interval
        ):
            raise ValueError(
                "Invalid episode/decision interval"
            )

        if not (0 < min_green < max_green):
            raise ValueError(
                "Require 0 < min_green < max_green"
            )

        for path in (NETWORK, ROUTES, ADDITIONAL):
            if not path.is_file():
                raise FileNotFoundError(path)

        self.possible_agents = list(TLS)
        self.agents = []

        self.episode_seconds = int(episode_seconds)
        self.decision_interval = int(decision_interval)
        self.demand_scale = float(demand_scale)
        self.min_green = float(min_green)
        self.max_green = float(max_green)

        self.program_id = "rl_multi_smoke"
        self.sumo_binary = sumolib.checkBinary("sumo")
        self.render_mode = None
        self.tripinfo_output = (
            None
            if tripinfo_output is None
            else Path(tripinfo_output)
        )
        self.max_lanes = 5

        # 5 queues + 5 lane-mask values
        # + 4 phase indicators + 1 elapsed-green
        # + 3 agent indicators = 18.
        self.include_neighbor_obs = bool(
            include_neighbor_obs
        )
        self.obs_size = (
            18
            + (
                MAX_NEIGHBORS * NEIGHBOR_FEATURES
                if self.include_neighbor_obs
                else 0
            )
        )

        self.observation_spaces = {
            agent: spaces.Box(
                low=0.0,
                high=np.inf,
                shape=(self.obs_size,),
                dtype=np.float32,
            )
            for agent in self.possible_agents
        }

        self.action_spaces = {
            agent: spaces.Discrete(2)
            for agent in self.possible_agents
        }

        self._connected = False
        self._rng = np.random.default_rng()

        self.lanes = {}
        self.capacity = {}
        self.tracker = {}

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def _queue_values(self, agent):
        return [
            (
                traci.lane.getLastStepHaltingNumber(lane)
                / self.capacity[agent][lane]
            )
            for lane in self.lanes[agent]
        ]

    def _qnorm(self, agent):
        return float(np.mean(
            self._queue_values(agent)
        ))

    def _observation(self, agent):
        q = self._queue_values(agent)
        n = len(q)

        padded_queue = (
            q + [0.0] * (self.max_lanes - n)
        )

        lane_mask = (
            [1.0] * n
            + [0.0] * (self.max_lanes - n)
        )

        phase = self.tracker[agent]["phase"]

        phase_onehot = [0.0] * 4
        phase_onehot[phase] = 1.0

        green_since = self.tracker[agent][
            "green_since"
        ]

        if green_since is None:
            elapsed_norm = 0.0
        else:
            elapsed = (
                traci.simulation.getTime()
                - green_since
            )

            elapsed_norm = min(
                max(elapsed, 0.0) / self.max_green,
                1.0,
            )

        # Agent identity is included in both Q and QN variants.
        agent_indicator = [
            float(candidate == agent)
            for candidate in self.possible_agents
        ]

        # Keep the original 18 local observation features unchanged.
        features = (
            padded_queue
            + lane_mask
            + phase_onehot
            + [elapsed_norm]
            + agent_indicator
        )

        if self.include_neighbor_obs:
            neighbors = UPSTREAM_NEIGHBORS[agent]
            if len(neighbors) > MAX_NEIGHBORS:
                raise RuntimeError(
                    f"{agent}: more neighbors than MAX_NEIGHBORS"
                )

            for slot in range(MAX_NEIGHBORS):
                if slot >= len(neighbors):
                    # Empty slot: seven zeros, including the mask.
                    features.extend([0.0] * NEIGHBOR_FEATURES)
                    continue

                neighbor = neighbors[slot]

                # Read the neighbor at the same simulation time.
                neighbor_queue = self._qnorm(neighbor)
                neighbor_phase = self.tracker[neighbor]["phase"]

                neighbor_phase_onehot = [0.0] * 4
                neighbor_phase_onehot[neighbor_phase] = 1.0

                neighbor_green_since = self.tracker[neighbor][
                    "green_since"
                ]
                if neighbor_green_since is None:
                    neighbor_elapsed = 0.0
                else:
                    neighbor_elapsed = min(
                        max(
                            (
                                traci.simulation.getTime()
                                - neighbor_green_since
                            ) / self.max_green,
                            0.0,
                        ),
                        1.0,
                    )

                # queue (1) + phase (4) + elapsed (1) + mask (1)
                features.extend(
                    [neighbor_queue]
                    + neighbor_phase_onehot
                    + [neighbor_elapsed, 1.0]
                )

        obs = np.asarray(features, dtype=np.float32)
        if not self.observation_space(agent).contains(obs):
            raise RuntimeError(f"{agent}: invalid observation")
        return obs

    def reset(self, seed=None, options=None):
        self.close()

        if seed is not None:
            self._rng = np.random.default_rng(
                int(seed)
            )

            run_seed = int(seed)
        else:
            run_seed = int(
                self._rng.integers(
                    1, 2**31 - 1
                )
            )

        command = [
            self.sumo_binary,
            "-n", str(NETWORK),
            "-r", str(ROUTES),
            "--additional-files", str(ADDITIONAL),
            "--scale", str(self.demand_scale),
            "--seed", str(run_seed),
            "--begin", "0",
            "--step-length", "1",
            "--no-step-log", "true",
        ]
        if self.tripinfo_output is not None:
            self.tripinfo_output.parent.mkdir(
                parents=True, exist_ok=True
            )
            command.extend([
                "--tripinfo-output",
                str(self.tripinfo_output),
            ])
        try:
            traci.start(command)
            self._connected = True

            self.lanes = {}
            self.capacity = {}
            self.tracker = {}

            available_lanes = set(
                traci.lane.getIDList()
            )

            now = traci.simulation.getTime()

            for agent, tls_id in TLS.items():
                tl = traci.trafficlight

                # Match previous multi-TLS smoke test.
                initial_phase = tl.getPhase(
                    tls_id
                )

                tl.setProgram(
                    tls_id, self.program_id
                )

                tl.setPhase(
                    tls_id, initial_phase
                )

                if tl.getProgram(
                    tls_id
                ) != self.program_id:
                    raise RuntimeError(
                        f"{agent}: program not active"
                    )

                active_logic = next(
                    (
                        logic
                        for logic in
                        tl.getAllProgramLogics(tls_id)
                        if logic.programID
                        == self.program_id
                    ),
                    None,
                )

                if active_logic is None:
                    raise RuntimeError(
                        f"{agent}: missing program"
                    )

                states = [
                    phase.state
                    for phase in active_logic.phases
                ]

                if states != EXPECTED_STATES[agent]:
                    raise RuntimeError(
                        f"{agent}: unexpected phase states"
                    )

                lanes = sorted(set(
                    tl.getControlledLanes(tls_id)
                ))

                if not (
                    1 <= len(lanes) <= self.max_lanes
                ):
                    raise RuntimeError(
                        f"{agent}: {len(lanes)} input lanes"
                    )

                if not set(lanes).issubset(
                    available_lanes
                ):
                    raise RuntimeError(
                        f"{agent}: missing input lanes"
                    )

                self.lanes[agent] = lanes

                # Same provisional queue normalization
                # used by the single-agent PPO-Q pilot.
                self.capacity[agent] = {
                    lane: max(
                        1.0,
                        traci.lane.getLength(lane)
                        / 7.5,
                    )
                    for lane in lanes
                }

                self.tracker[agent] = {
                    "phase": initial_phase,
                    "green_since": (
                        now
                        if initial_phase in (0, 2)
                        else None
                    ),
                    "transitions": 0,
                    "accepted_switches": 0,
                    "forced_switches": 0,
                    "rejected_switches": 0,
                }

            self.agents = self.possible_agents[:]

            observations = {
                a: self._observation(a)
                for a in self.agents
            }

            infos = {
                a: {
                    "seed": run_seed,
                    "tls_id": TLS[a],
                    "input_lanes": self.lanes[a],
                }
                for a in self.agents
            }

            return observations, infos

        except Exception:
            self.close()
            raise

    def _control_one_second(
        self, agent, action
    ):
        tracker = self.tracker[agent]
        tls_id = TLS[agent]

        phase = traci.trafficlight.getPhase(
            tls_id
        )

        if phase != tracker["phase"]:
            raise RuntimeError(
                f"{agent}: unexpected phase change"
            )

        # Do not interfere with transition phases,
        # including A4's mixed green/yellow states.
        if phase in (1, 3):
            return "transition_auto"

        if phase not in (0, 2):
            raise RuntimeError(
                f"{agent}: unsupported phase"
            )

        green_since = tracker["green_since"]

        if green_since is None:
            raise RuntimeError(
                f"{agent}: missing green timer"
            )

        elapsed = (
            traci.simulation.getTime()
            - green_since
        )

        if elapsed >= self.max_green:
            reason = "forced_max_green"

        elif action == 1:
            if elapsed < self.min_green:
                tracker["rejected_switches"] += 1
                return "rejected_min_green"

            reason = "accepted_switch"

        else:
            return "keep"

        # In all three programs:
        # 0 -> 1 -> 2 -> 3 -> 0.
        next_phase = phase + 1

        traci.trafficlight.setPhase(
            tls_id, next_phase
        )

        if reason == "accepted_switch":
            tracker["accepted_switches"] += 1
        else:
            tracker["forced_switches"] += 1

        return reason

    def _observe_phase_after_step(self, agent):
        tracker = self.tracker[agent]
        tls_id = TLS[agent]

        previous = tracker["phase"]

        current = traci.trafficlight.getPhase(
            tls_id
        )

        state = (
            traci.trafficlight
            .getRedYellowGreenState(tls_id)
        )

        if state != EXPECTED_STATES[agent][current]:
            raise RuntimeError(
                f"{agent}: unexpected signal state"
            )

        if current != previous:
            expected_next = (
                previous + 1
            ) % 4

            if current != expected_next:
                raise RuntimeError(
                    f"{agent}: forbidden transition "
                    f"{previous}->{current}"
                )

            tracker["transitions"] += 1
            tracker["phase"] = current

            tracker["green_since"] = (
                traci.simulation.getTime()
                if current in (0, 2)
                else None
            )

    def step(self, actions):
        if not self._connected or not self.agents:
            raise RuntimeError(
                "Call reset() before step()."
            )

        current_agents = self.agents[:]

        if set(actions) != set(current_agents):
            raise ValueError(
                "Each active agent must provide "
                "exactly one action."
            )

        for agent in current_agents:
            if not self.action_space(agent).contains(
                actions[agent]
            ):
                raise ValueError(
                    f"{agent}: invalid action"
                )

        reward_sums = {
            agent: 0.0
            for agent in current_agents
        }

        outcomes = {
            agent: []
            for agent in current_agents
        }
        traffic_counts = {
            "departed": 0,
            "arrived": 0,
            "teleports": 0,
        }
        for second in range(
            self.decision_interval
        ):
            # Apply all agents' control decisions
            # before advancing SUMO by one second.
            for agent in current_agents:
                requested = (
                    int(actions[agent])
                    if second == 0
                    else None
                )

                result = self._control_one_second(
                    agent, requested
                )

                outcomes[agent].append(result)

            # Exactly ONE SUMO step for ALL agents.
            traci.simulationStep()
            traffic_counts["departed"] += (
                traci.simulation.getDepartedNumber()
            )
            traffic_counts["arrived"] += (
                traci.simulation.getArrivedNumber()
            )
            traffic_counts["teleports"] += (
                traci.simulation.getStartingTeleportNumber()
            )

            for agent in current_agents:
                self._observe_phase_after_step(
                    agent
                )

                reward_sums[agent] -= (
                    self._qnorm(agent)
                )

        now = traci.simulation.getTime()

        truncated = (
            now >= self.episode_seconds
        )

        observations = {
            agent: self._observation(agent)
            for agent in current_agents
        }

        rewards = {
            agent: float(
                reward_sums[agent]
                / self.decision_interval
            )
            for agent in current_agents
        }

        terminations = {
            agent: False
            for agent in current_agents
        }

        truncations = {
            agent: bool(truncated)
            for agent in current_agents
        }

        infos = {
            agent: {
                "sim_time": float(now),
                "tls_id": TLS[agent],
                "traffic_counts": traffic_counts.copy(),
                "phase": self.tracker[agent][
                    "phase"
                ],
                "qnorm": self._qnorm(agent),
                "outcomes": outcomes[agent],
                "transitions": self.tracker[agent][
                    "transitions"
                ],
                "accepted_switches":
                    self.tracker[agent][
                        "accepted_switches"
                    ],
                "forced_switches":
                    self.tracker[agent][
                        "forced_switches"
                    ],
                "rejected_switches":
                    self.tracker[agent][
                        "rejected_switches"
                    ],
            }
            for agent in current_agents
        }

        if truncated:
            self.agents = []

        return (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        )

    def close(self):
        if self._connected:
            try:
                traci.close()
            finally:
                self._connected = False

        self.agents = []
