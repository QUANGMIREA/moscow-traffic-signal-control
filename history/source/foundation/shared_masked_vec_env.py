"""A single-SUMO, three-agent SB3 VecEnv with native action-mask access.

Place in PROJECT_ROOT/tests/ beside multi_tls_parallel_env.py.

Why a direct VecEnv instead of SuperSuit here?
  sb3-contrib calls vec_env.env_method('action_masks') before every action.
  This adapter makes the per-agent masks directly available, in fixed slot
  order A2/A3/A4.  It does not create three independent SUMO instances.

SB3 VecEnv reset convention: reset() returns observations only and reset_infos
stores per-slot dictionaries; all done slots are automatically reset.
"""

from copy import deepcopy
import numpy as np

from stable_baselines3.common.vec_env import VecEnv

from multi_tls_parallel_env import MoscowTLSParallelEnv


class SharedMaskedSUMOVecEnv(VecEnv):
    def __init__(self, parallel_env: MoscowTLSParallelEnv):
        if not parallel_env.enforce_action_masks:
            raise ValueError("ParallelEnv must use enforce_action_masks=True")

        self.parallel_env = parallel_env
        self.agent_order = tuple(parallel_env.possible_agents)
        if self.agent_order != ("A2", "A3", "A4"):
            raise RuntimeError(f"Unexpected agent order: {self.agent_order}")

        self._pending_seed = None
        self._waiting_actions = None
        self.last_step_masks = None
        self.last_step_actions = None
        self.mask_checks = 0
        self.episode_resets = 0
        self._closed = False

        first = self.agent_order[0]
        super().__init__(
            num_envs=len(self.agent_order),
            observation_space=parallel_env.observation_space(first),
            action_space=parallel_env.action_space(first),
        )

        if not all(
            parallel_env.observation_space(a) == self.observation_space
            and parallel_env.action_space(a) == self.action_space
            for a in self.agent_order
        ):
            raise ValueError("All agents must share observation/action spaces")

    def _indices(self, indices):
        selected = list(self._get_indices(indices))
        if any(i < 0 or i >= self.num_envs for i in selected):
            raise IndexError(f"Invalid agent indices: {selected}")
        return selected

    def seed(self, seed=None):
        # One SUMO simulation, hence one shared simulator seed.
        self._pending_seed = None if seed is None else int(seed)
        return [self._pending_seed] * self.num_envs

    def reset(self):
        if self._closed:
            raise RuntimeError("VecEnv is closed")
        self._waiting_actions = None
        obs, infos = self.parallel_env.reset(seed=self._pending_seed)
        self._pending_seed = None
        self.reset_infos = [deepcopy(infos[a]) for a in self.agent_order]
        self.episode_resets += 1
        batch = np.stack([obs[a] for a in self.agent_order]).astype(np.float32)
        self._validate_obs(batch)
        return batch

    def _validate_obs(self, batch):
        expected = (self.num_envs, *self.observation_space.shape)
        if batch.shape != expected or not np.all(np.isfinite(batch)):
            raise RuntimeError(f"Invalid observations: {batch.shape}, expected {expected}")

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        if method_name == "action_masks":
            if method_args or method_kwargs:
                raise TypeError("action_masks takes no arguments")
            return [
                np.asarray(self.parallel_env.action_masks(self.agent_order[i]), dtype=np.bool_)
                for i in self._indices(indices)
            ]
        raise AttributeError(f"Unsupported per-agent env_method: {method_name}")

    def has_attr(self, attr_name):
        return attr_name == "action_masks" or hasattr(self.parallel_env, attr_name)

    def get_attr(self, attr_name, indices=None):
        if attr_name == "action_masks":
            return [self.parallel_env.action_masks] * len(self._indices(indices))
        value = getattr(self.parallel_env, attr_name)
        return [value for _ in self._indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        # All slots refer to ONE shared SUMO env, not independent env copies.
        selected = self._indices(indices)
        if selected:
            setattr(self.parallel_env, attr_name, value)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._indices(indices))

    def step_async(self, actions):
        if self._closed:
            raise RuntimeError("VecEnv is closed")
        if self._waiting_actions is not None:
            raise RuntimeError("Previous step_async not yet consumed")
        actions = np.asarray(actions).reshape(-1)
        if actions.shape != (self.num_envs,):
            raise ValueError(f"Expected {self.num_envs} actions, got {actions.shape}")

        # Inspect masks at the PRE-decision time, before advancing SUMO.
        masks = np.stack(self.env_method("action_masks"))
        if masks.shape != (self.num_envs, 2) or not np.all(masks.any(axis=1)):
            raise RuntimeError(f"Invalid mask batch: {masks}")
        for i, action in enumerate(actions):
            if int(action) not in (0, 1) or not bool(masks[i, int(action)]):
                raise AssertionError(
                    f"Agent {self.agent_order[i]}: invalid sampled action={action}, "
                    f"mask={masks[i].tolist()}"
                )

        self.last_step_masks = masks.copy()
        self.last_step_actions = actions.astype(np.int64).copy()
        self.mask_checks += self.num_envs
        self._waiting_actions = actions.astype(np.int64).copy()

    def step_wait(self):
        if self._waiting_actions is None:
            raise RuntimeError("step_wait called without step_async")
        actions = self._waiting_actions
        self._waiting_actions = None
        payload = {agent: int(actions[i]) for i, agent in enumerate(self.agent_order)}

        obs, rewards, terminated, truncated, infos = self.parallel_env.step(payload)
        done = np.asarray(
            [bool(terminated[a] or truncated[a]) for a in self.agent_order],
            dtype=np.bool_,
        )
        reward_batch = np.asarray([rewards[a] for a in self.agent_order], dtype=np.float32)
        info_batch = [deepcopy(infos[a]) for a in self.agent_order]
        observations = np.stack([obs[a] for a in self.agent_order]).astype(np.float32)

        if np.any(done) and not np.all(done):
            raise RuntimeError("All three agents must terminate/truncate together")
        if np.all(done):
            # SB3 expects the observation returned on done to be the NEW episode,
            # while the old terminal observation is stored in infos.
            for i, agent in enumerate(self.agent_order):
                info_batch[i]["terminal_observation"] = observations[i].copy()
                info_batch[i]["TimeLimit.truncated"] = (
                    bool(truncated[agent]) and not bool(terminated[agent])
                )
            observations = self.reset()

        self._validate_obs(observations)
        if not np.all(np.isfinite(reward_batch)):
            raise RuntimeError("Non-finite reward batch")
        return observations, reward_batch, done, info_batch

    def close(self):
        if not self._closed:
            self.parallel_env.close()
            self._closed = True

    def get_images(self):
        return [None] * self.num_envs
