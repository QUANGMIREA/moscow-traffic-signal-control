
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import sumolib
import traci

from phase_manager import SingleTLSPhaseManager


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
    / "tls_control_smoke_test"
    / "pilot_tls.add.xml"
)


class SingleTLSEnv(gym.Env):
    """
    Single-TLS PPO-Q pilot.

    Controlled TLS: 267758239
    Actions: 0=keep, 1=switch
    Reward: negative normalized queue

    All other TLS retain their original programs.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        episode_seconds=600,
        decision_interval=5,
        demand_scale=2.0,
    ):
        super().__init__()

        if episode_seconds <= 0:
            raise ValueError("Invalid episode length")

        if decision_interval <= 0:
            raise ValueError("Invalid decision interval")

        if episode_seconds % decision_interval != 0:
            raise ValueError(
                "episode_seconds must be divisible "
                "by decision_interval"
            )

        for path in (NETWORK, ROUTES, ADDITIONAL):
            if not path.is_file():
                raise FileNotFoundError(path)

        self.tls_id = "267758239"
        self.program_id = "rl_pilot_static"

        self.episode_seconds = int(episode_seconds)
        self.decision_interval = int(decision_interval)
        self.demand_scale = float(demand_scale)

        self.sumo_binary = sumolib.checkBinary("sumo")

        self.action_space = spaces.Discrete(2)

        # The checked TLS has five unique input lanes.
        # Five queues + four phase indicators
        # + one normalized green elapsed time.
        self.n_input_lanes = 5

        self.observation_space = spaces.Box(
            low=0.0,
            high=np.inf,
            shape=(self.n_input_lanes + 5,),
            dtype=np.float32,
        )

        self.lanes = []
        self.capacity = {}
        self.manager = None
        self.connected = False
        self.done = False

    def _queue_values(self):
        return [
            traci.lane.getLastStepHaltingNumber(lane)
            / self.capacity[lane]
            for lane in self.lanes
        ]

    def _observation(self):
        if not self.connected:
            raise RuntimeError("SUMO is not running")

        queue_values = self._queue_values()

        phase = self.manager.phase()

        if phase not in (0, 1, 2, 3):
            raise RuntimeError(
                f"Unexpected phase: {phase}"
            )

        phase_onehot = [0.0] * 4
        phase_onehot[phase] = 1.0

        elapsed = min(
            self.manager.elapsed_green() / 30.0,
            1.0,
        )

        obs = np.asarray(
            queue_values
            + phase_onehot
            + [elapsed],
            dtype=np.float32,
        )

        if not np.all(np.isfinite(obs)):
            raise RuntimeError(
                "Non-finite observation"
            )

        return obs

    def _qnorm(self):
        # Every incoming lane contributes once.
        return float(np.mean(self._queue_values()))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        # Close any previous TraCI session.
        self.close()

        run_seed = (
        int(seed)
        if seed is not None
        else int(self.np_random.integers(1, 2**31 - 1))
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

        try:
            traci.start(command)
            self.connected = True
            self.done = False

            controlled = (
                traci.trafficlight.getControlledLanes(
                    self.tls_id
                )
            )

            self.lanes = sorted(set(controlled))

            if len(self.lanes) != self.n_input_lanes:
                raise RuntimeError(
                    f"Expected {self.n_input_lanes} "
                    f"input lanes, got {len(self.lanes)}"
                )

            # Provisional capacity proxy v0.
            # Values above 1 are not silently clipped.
            self.capacity = {
                lane: max(
                    1.0,
                    traci.lane.getLength(lane) / 7.5
                )
                for lane in self.lanes
            }

            self.manager = SingleTLSPhaseManager(
                traci=traci,
                tls_id=self.tls_id,
                program_id=self.program_id,
                min_green=10,
                max_green=30,
            )

            self.manager.start()

            observation = self._observation()

            info = {
                "sim_time": 0.0,
                "seed": run_seed,
                "tls_id": self.tls_id,
                "phase": self.manager.phase(),
            }

            return observation, info

        except Exception:
            self.close()
            raise

    def step(self, action):
        if not self.connected or self.done:
            raise RuntimeError(
                "Call reset() before step()."
            )

        action = int(action)

        if not self.action_space.contains(action):
            raise ValueError(
                f"Invalid action: {action}"
            )

        reward_sum = 0.0
        outcomes = []
        traffic_counts = {
        "departed": 0,
        "arrived": 0,
        "teleport_started": 0,
        }

        # One Gymnasium action controls the next
        # decision_interval SUMO seconds.
        for second in range(self.decision_interval):
            # Agent decision only on the first second.
            # Max-green guard is checked every second.
            requested = action if second == 0 else None

            outcome = self.manager.tick(requested)
            outcomes.append(outcome)

            traci.simulationStep()
            traffic_counts["departed"] += (
                traci.simulation.getDepartedNumber()
            )
            traffic_counts["arrived"] += (
                traci.simulation.getArrivedNumber()
            )
            traffic_counts["teleport_started"] += (
                traci.simulation.getStartingTeleportNumber()
            )

            self.manager.observe_after_step()

            # Queue penalty measured at each
            # SUMO second, including yellow periods.
            reward_sum -= self._qnorm()

        # Average over the five-second interval.
        reward = reward_sum / self.decision_interval

        obs = self._observation()
        now = traci.simulation.getTime()

        # Fixed episode horizon: time-limit truncation.
        terminated = False
        truncated = bool(
            now >= self.episode_seconds
        )

        self.done = terminated or truncated

        info = {
            "sim_time": float(now),
            "tls_id": self.tls_id,
            "phase": self.manager.phase(),
            "qnorm": self._qnorm(),
            "control_outcomes": outcomes,
            "transition_count": len(
                self.manager.transitions
            ),
            "traffic_counts": traffic_counts,
        }

        return (
            obs,
            float(reward),
            terminated,
            truncated,
            info,
        )

    def close(self):
        if self.connected:
            try:
                traci.close()
            finally:
                self.connected = False

        self.manager = None
        self.done = True
