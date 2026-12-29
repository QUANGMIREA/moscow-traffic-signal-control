"""Step 5.17b: full integration test with real MaskablePPO rollouts and updates.

Run: .\\.venv\\Scripts\\python.exe tests\\test_maskable_shared_ppo.py
Uses diagnostic seed 2027 and writes NO model checkpoint.
"""
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer

from multi_tls_parallel_env import MoscowTLSParallelEnv
from shared_masked_vec_env import SharedMaskedSUMOVecEnv


class ValidateMasksCallback(BaseCallback):
    def __init__(self):
        super().__init__(verbose=0)
        self.validated = 0
        self.single_choice = 0
        self.terminal_events = 0

    def _on_step(self):
        # sb3-contrib's collect_rollouts exposes the PRE-sampling mask.
        actions = np.asarray(self.locals["actions"]).reshape(-1).astype(int)
        masks = np.asarray(self.locals["action_masks"], dtype=np.bool_)
        previous = self.training_env.last_step_masks
        assert masks.shape == (3, 2), masks.shape
        assert np.array_equal(masks, previous), "Policy saw the wrong-time masks"
        for i, action in enumerate(actions):
            assert bool(masks[i, action]), (i, action, masks[i])
        self.validated += len(actions)
        self.single_choice += int(np.sum(np.sum(masks, axis=1) == 1))
        dones = np.asarray(self.locals["dones"], dtype=np.bool_)
        if np.any(dones):
            assert np.all(dones), "Agent episodes unexpectedly ended asynchronously"
            for info in self.locals["infos"]:
                assert "terminal_observation" in info
                assert bool(info.get("TimeLimit.truncated"))
            self.terminal_events += 1
        return True


def main():
    print("=" * 86)
    print("STEP 5.17b — MASKABLE SHARED PPO INTEGRATION TEST")
    print("=" * 86)
    torch.set_num_threads(1)
    env = SharedMaskedSUMOVecEnv(MoscowTLSParallelEnv(
        episode_seconds=600,
        decision_interval=5,
        demand_scale=4.0,
        min_green=10,
        max_green=30,
        include_neighbor_obs=False,
        pressure_beta=0.0,
        enforce_action_masks=True,
    ))
    try:
        assert env.num_envs == 3
        assert is_masking_supported(env)
        env.seed(2027)
        obs = env.reset()
        assert obs.shape == (3, 18)
        print("Agent slots:", env.agent_order)
        print("Observation shape:", obs.shape)
        print("First masks:", get_action_masks(env).tolist())

        model = MaskablePPO(
            "MlpPolicy", env,
            learning_rate=3e-4,
            n_steps=64,
            batch_size=64,
            n_epochs=2,
            gamma=0.99,
            seed=42,
            device="cpu",
            verbose=0,
        )

        # Verify explicit masked inference before training.
        for step in range(10):
            masks = get_action_masks(env)
            actions, _ = model.predict(obs, action_masks=masks, deterministic=False)
            assert np.all(masks[np.arange(3), actions.astype(int)])
            obs, rewards, dones, infos = env.step(actions)
            assert obs.shape == (3, 18)
            assert np.isfinite(rewards).all()
        print("PASS: masked predict() chooses valid per-agent actions")

        cb = ValidateMasksCallback()
        # 2 updates x 64 steps x 3 agent slots = 384 PPO timesteps.
        model.learn(total_timesteps=384, callback=cb, progress_bar=False, use_masking=True)
        assert cb.validated == 384, cb.validated
        assert cb.single_choice > 0
        assert cb.terminal_events >= 1
        assert env.episode_resets >= 3
        assert env.mask_checks >= cb.validated
        assert isinstance(model.rollout_buffer, MaskableRolloutBuffer)
        assert model._n_updates >= 2
        # MaskableRolloutBuffer stores masks as numeric 0/1 (often float32).
        # Convert explicitly before using boolean inversion (~).
        buffer_masks = np.asarray(model.rollout_buffer.action_masks)
        assert buffer_masks.shape == (64 * 3, 2), buffer_masks.shape
        assert np.isfinite(buffer_masks).all(), "Non-finite action masks in buffer"
        assert np.isin(buffer_masks, [0, 1]).all(), "Action masks must be 0/1"
        buffer_masks_bool = buffer_masks.astype(np.bool_)
        assert np.all(buffer_masks_bool.any(axis=1)), "Some steps have no valid action"
        assert np.any(~buffer_masks_bool), "Rollout buffer has no invalid-action entries"
        print("PASS: masks supplied before every policy sampling")
        print("PASS: all sampled actions obey the exact pre-step masks")
        print("PASS: masks stored in MaskableRolloutBuffer")
        print("PASS: MaskablePPO completed masked policy updates")
        print("PASS: synchronous episode truncation and SB3 auto-reset")
        print("Validated agent actions:", cb.validated)
        print("Single-choice mask observations:", cb.single_choice)
        print("Policy update epochs accumulated:", model._n_updates)
        print("Synchronized terminal events:", cb.terminal_events)
        print("PASS: one SUMO instance, three shared-policy slots")
        print("MASKABLE SHARED PPO INTEGRATION TEST COMPLETED")
    finally:
        env.close()


if __name__ == "__main__":
    main()
