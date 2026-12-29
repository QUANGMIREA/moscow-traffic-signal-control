"""Step 5.20g: reproducible TRAIN-only MaskablePPO beta-probe runner.

Windows (from project root):
  .\\.venv\\Scripts\\python.exe tests\\train_maskable_beta_probe.py --self-test
  .\\.venv\\Scripts\\python.exe tests\\train_maskable_beta_probe.py --smoke

After training-budget protocol is explicitly frozen:
  .\\.venv\\Scripts\\python.exe tests\\train_maskable_beta_probe.py \
      --train-one --variant PPO-QP --beta 0.10 --seed 11

NOT a beta optimizer; DOES NOT access validation/test or rank beta.
All train routes are verified against the frozen demand manifest before SUMO starts.
One SUMO simulation contains three agent slots using one shared policy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEMAND = ROOT / '03_SUMO_Network' / 'demand_splits_v1'
MANIFEST = DEMAND / 'demand_manifest.csv'
OUTPUT = ROOT / '04_Experiments' / 'multi_agent_design' / 'beta_probe_train_v1'
TRAIN_DEMAND_SEEDS = tuple(range(51001, 51009))
ALLOWED_TRAIN_SEEDS = (11, 22, 33)
BETAS = (0.03, 0.10, 0.30)
VARIANTS = ('PPO-QP', 'PPO-QPN')
AGENTS = ('A2', 'A3', 'A4')
FULL_EPISODE_SECONDS = 3600
DECISION_INTERVAL_SECONDS = 5
FULL_TIMESTEPS = 57600  # 75 x (256 rollout steps * 3 shared-agent slots)
N_STEPS = 256
N_EPOCHS = 10


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class TrainRoute:
    demand_seed: int
    path: Path
    sha256: str


def verify_train_inputs() -> tuple[TrainRoute, ...]:
    """Only read the train rows and train XMLs; assert canonical paths and SHA256."""
    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)
    with MANIFEST.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    selected = {}
    for row in rows:
        if row['split'] != 'train':
            continue
        demand_seed = int(row['demand_seed'])
        if demand_seed in selected:
            raise RuntimeError(f'Duplicate train demand seed {demand_seed}')
        selected[demand_seed] = row
    if set(selected) != set(TRAIN_DEMAND_SEEDS):
        raise RuntimeError(f'Train seed mismatch: {sorted(selected)}')
    routes = []
    for demand_seed in TRAIN_DEMAND_SEEDS:
        row = selected[demand_seed]
        path = (DEMAND / 'train' / f'moscow_train_demand_seed{demand_seed}.rou.xml').resolve()
        declared = (ROOT / row['route_file']).resolve()
        if declared != path:
            raise RuntimeError(f'Unexpected train route path: {declared}')
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = sha256_file(path)
        if digest != row['sha256']:
            raise RuntimeError(f'Train route checksum mismatch: {path}')
        if int(row['expected_vehicles_at_scale4']) != 1312:
            raise RuntimeError('Training demand must have 1312 vehicles at scale=4')
        routes.append(TrainRoute(demand_seed, path, digest))
    return tuple(routes)


class DeterministicTrainSchedule:
    """Balanced cycle of eight verified train routes; deterministic SUMO seeds.

    For a matched train seed, QP and QPN see the same ordered pairs of
    (route file, simulator seed), regardless of the policy's actions.
    No validation/test demand seed enters this scheduler.
    """

    def __init__(self, routes: tuple[TrainRoute, ...], train_seed: int):
        if train_seed not in ALLOWED_TRAIN_SEEDS:
            raise ValueError(f'Use training seeds {ALLOWED_TRAIN_SEEDS}')
        if len(routes) != 8 or len({r.demand_seed for r in routes}) != 8:
            raise ValueError('Exactly eight unique train demand routes required')
        self.routes = routes
        self.train_seed = train_seed
        self._permutation = np.random.default_rng(train_seed).permutation(8).tolist()
        self.episode_index = 0

    def next_episode(self) -> tuple[int, TrainRoute, int]:
        episode = self.episode_index
        position = self._permutation[episode % 8]
        # A reproducible, unique SUMO seed for each episode. In particular,
        # it never depends on policy actions, simulation duration or wall-clock.
        sumo_seed = self.train_seed * 100000 + episode + 1
        self.episode_index += 1
        return episode, self.routes[position], sumo_seed


class TrainingRouteVecEnvMixin:
    """Override reset to rotate training routes without creating 3 SUMOs.

    The real VecEnv subclass is defined inside run_training() so --self-test
    does not import SUMO, SB3, or the user's local project Python modules.
    """

    def setup_schedule(self, schedule):
        self._training_schedule = schedule
        self.route_events = []

    def reset(self):
        episode, route, sumo_seed = self._training_schedule.next_episode()
        self.parallel_env.route_file = route.path
        # Explicitly override the single pending SUMO seed before each reset.
        # This includes SB3's automatic same-instance reset after truncation.
        super().seed(sumo_seed)
        observations = super().reset()
        self.route_events.append({
            'episode_index': episode,
            'demand_seed': route.demand_seed,
            'route_sha256': route.sha256,
            'sumo_seed': sumo_seed,
        })
        return observations


def self_test():
    routes = tuple(TrainRoute(seed, Path(f'fake_train_{seed}.rou.xml'), '0' * 64)
                   for seed in TRAIN_DEMAND_SEEDS)
    a = DeterministicTrainSchedule(routes, 11)
    b = DeterministicTrainSchedule(routes, 11)
    c = DeterministicTrainSchedule(routes, 22)
    aa = [a.next_episode() for _ in range(24)]
    bb = [b.next_episode() for _ in range(24)]
    cc = [c.next_episode() for _ in range(8)]
    assert aa == bb
    assert len({route.demand_seed for _, route, _ in aa[:8]}) == 8
    assert {route.demand_seed for _, route, _ in aa[:8]} == set(TRAIN_DEMAND_SEEDS)
    assert [route.demand_seed for _, route, _ in aa[:8]] == [
        route.demand_seed for _, route, _ in aa[8:16]
    ]
    assert len({seed for _, _, seed in aa}) == 24
    assert [seed for _, _, seed in aa] == sorted(seed for _, _, seed in aa)
    assert all(seed != 2028 for _, _, seed in aa)
    assert [seed for _, _, seed in cc] != [seed for _, _, seed in aa[:8]]
    assert FULL_TIMESTEPS % (N_STEPS * len(AGENTS)) == 0
    assert FULL_TIMESTEPS >= 8 * (FULL_EPISODE_SECONDS // DECISION_INTERVAL_SECONDS) * len(AGENTS)
    assert BETAS == (0.03, 0.10, 0.30)
    print('PASS: eight-route deterministic curriculum, independent matched SUMO seeds')
    print('PASS: same seed reproduces route schedule; different seeds change schedule')
    print('PASS: full budget contains at least eight 3600s training episodes')
    print('PASS: self-test reads NO project demand / validation / test files')
    print('STEP 5.20g SELF-TEST COMPLETED')


def run_training(*, variant: str, beta: float, train_seed: int, smoke: bool):
    if variant not in VARIANTS or beta not in BETAS or train_seed not in ALLOWED_TRAIN_SEEDS:
        raise ValueError('Unexpected variant, beta, or train seed')

    # Check all eight train inputs even in smoke mode, without reading test.
    routes = verify_train_inputs()
    schedule = DeterministicTrainSchedule(routes, train_seed)

    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
    from multi_tls_parallel_env import MoscowTLSParallelEnv
    from shared_masked_vec_env import SharedMaskedSUMOVecEnv

    class CyclingTrainingVecEnv(TrainingRouteVecEnvMixin, SharedMaskedSUMOVecEnv):
        def __init__(self, parallel_env, episode_schedule):
            super().__init__(parallel_env)
            self.setup_schedule(episode_schedule)

    class MaskTrainingAudit(BaseCallback):
        def __init__(self):
            super().__init__(verbose=0)
            self.checked = 0
            self.single_choice = 0
            self.terminal_events = 0

        def _on_step(self):
            masks = np.asarray(self.locals['action_masks'], dtype=np.bool_)
            actions = np.asarray(self.locals['actions']).reshape(-1).astype(int)
            last_masks = self.training_env.last_step_masks
            if masks.shape != (3, 2) or not np.array_equal(masks, last_masks):
                raise RuntimeError('Policy action masks not equal to PRE-step SUMO masks')
            if not np.all(masks[np.arange(3), actions]):
                raise RuntimeError('Policy sampled invalid action')
            if any(info['rejected_switches'] != 0 for info in self.locals['infos']):
                raise RuntimeError('Rejected switch despite masking')
            dones = np.asarray(self.locals['dones'], dtype=bool)
            if np.any(dones):
                if not np.all(dones):
                    raise RuntimeError('Asynchronous terminal slots')
                self.terminal_events += 1
            self.checked += 3
            self.single_choice += int(np.sum(masks.sum(axis=1) == 1))
            return True

    episode_seconds = 600 if smoke else FULL_EPISODE_SECONDS
    n_steps = 64 if smoke else N_STEPS
    n_epochs = 2 if smoke else N_EPOCHS
    total_timesteps = 384 if smoke else FULL_TIMESTEPS
    identifier = f'{variant.lower().replace("-", "_")}_beta{beta:.2f}_seed{train_seed}'
    run_dir = OUTPUT / identifier
    checkpoint = run_dir / 'model.zip'
    metadata_path = run_dir / 'training_metadata.json'
    if not smoke and (checkpoint.exists() or metadata_path.exists()):
        raise FileExistsError(f'Checkpoint/metadata exists; refusing overwrite: {run_dir}')

    torch.set_num_threads(1)
    env = CyclingTrainingVecEnv(MoscowTLSParallelEnv(
        route_file=routes[0].path,
        episode_seconds=episode_seconds,
        decision_interval=DECISION_INTERVAL_SECONDS,
        demand_scale=4.0,
        min_green=10,
        max_green=30,
        include_neighbor_obs=(variant == 'PPO-QPN'),
        pressure_beta=beta,
        enforce_action_masks=True,
        pad_local_to_32=True,
    ), schedule)

    try:
        model = MaskablePPO(
            'MlpPolicy', env,
            learning_rate=3e-4,
            n_steps=n_steps,
            batch_size=64,
            n_epochs=n_epochs,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            policy_kwargs={
                'net_arch': {'pi': [64, 64], 'vf': [64, 64]},
                'activation_fn': torch.nn.Tanh,
            },
            seed=train_seed,
            device='cpu',
            verbose=0,
        )
        params = sum(int(p.numel()) for p in model.policy.parameters())
        if env.num_envs != 3 or env.observation_space.shape != (32,) or params != 12739:
            raise RuntimeError(f'Formal observation/parameters mismatch: {params}')
        cb = MaskTrainingAudit()
        print('=' * 94)
        print('STEP 5.20g — TRAIN-ONLY MASKABLEPPO BETA PROBE', 'SMOKE' if smoke else 'TRAIN ONE')
        print('=' * 94)
        print(f'Variant={variant} | beta={beta:.2f} | training seed={train_seed}')
        print(f'Episode={episode_seconds}s | agent timesteps={total_timesteps} | PPO rollout={n_steps}x3')
        print('TRAIN demand route SHA256 verified:', len(routes), 'files')
        print('Policy parameters:', params)
        model.learn(total_timesteps=total_timesteps, callback=cb,
                    progress_bar=False, use_masking=True)
        if cb.checked != total_timesteps or env.mask_checks < cb.checked:
            raise RuntimeError(f'Wrong mask-audited timesteps: {cb.checked}/{total_timesteps}')
        if cb.single_choice <= 0 or cb.terminal_events <= 0:
            raise RuntimeError('No constrained actions or synchronized terminal detected')
        if not isinstance(model.rollout_buffer, MaskableRolloutBuffer) or model._n_updates < 2:
            raise RuntimeError('MaskableRolloutBuffer/optimizer updates missing')
        mask_array = np.asarray(model.rollout_buffer.action_masks)
        if not np.isin(mask_array, (0, 1)).all():
            raise RuntimeError('Rollout buffer action masks must be 0/1')
        if not smoke and {e['demand_seed'] for e in env.route_events} != set(TRAIN_DEMAND_SEEDS):
            raise RuntimeError('Not all eight train demand routes reached')
        print('PASS: all policy actions sampled with exact pre-step masks')
        print('PASS: action masks stored in rollout buffer and masked policy updates executed')
        print('PASS: shared three-agent SUMO episode auto-resets with deterministic TRAIN route rotation')
        print('Sampled actions checked:', cb.checked)
        print('Constrained single-choice masks:', cb.single_choice)
        print('Completed episodes:', cb.terminal_events)
        print('SUMO route/seed schedule:', [(e['demand_seed'], e['sumo_seed']) for e in env.route_events[:10]])
        if smoke:
            assert len(env.route_events) >= 2
            assert env.route_events[0]['demand_seed'] != env.route_events[1]['demand_seed']
            print('Saved checkpoint: NO (smoke only)')
            print('Beta selected: NO')
            print('Validation/test routes accessed: NO')
            print('STEP 5.20g MASKABLE BETA-TRAINING SMOKE COMPLETED')
            return

        run_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(checkpoint))
        metadata = {
            'status': 'BETA_PROBE_TRAIN_ONLY_NOT_VALIDATED_NOT_FINAL',
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'variant': variant,
            'beta': beta,
            'training_seed': train_seed,
            'policy': 'MaskablePPO/MlpPolicy',
            'observation_dim': 32,
            'policy_parameters': params,
            'neighbor_observation': variant == 'PPO-QPN',
            'nonneighbor_zero_padding': variant == 'PPO-QP',
            'episode_seconds': episode_seconds,
            'clearing_evaluation_seconds': 4200,
            'agent_timesteps': total_timesteps,
            'joint_decision_ticks': total_timesteps // 3,
            'sumo_seconds_per_joint_tick': DECISION_INTERVAL_SECONDS,
            'n_steps': n_steps, 'n_epochs': n_epochs, 'batch_size': 64,
            'learning_rate': 3e-4, 'gamma': 0.99, 'gae_lambda': 0.95,
            'clip_range': 0.2,
            'architecture': {'pi': [64, 64], 'vf': [64, 64], 'activation': 'Tanh'},
            'train_route_sha256': {str(r.demand_seed): r.sha256 for r in routes},
            'train_route_episode_schedule': env.route_events,
            'mask_checks': cb.checked,
            'single_choice_action_mask_count': cb.single_choice,
            'num_completed_episodes': cb.terminal_events,
            'optimizer_update_epochs': int(model._n_updates),
            'source_sha256': {
                'trainer': sha256_file(Path(__file__)),
                'environment': sha256_file(ROOT / 'tests' / 'multi_tls_parallel_env.py'),
                'vec_env': sha256_file(ROOT / 'tests' / 'shared_masked_vec_env.py'),
                'demand_manifest': sha256_file(MANIFEST),
            },
            'checkpoint_sha256': sha256_file(checkpoint),
            'test_routes_accessed': False,
            'validation_routes_accessed': False,
            'note': 'Train-only beta candidate. Do not rank beta before frozen evaluation protocol.',
        }
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print('Checkpoint:', checkpoint)
        print('Metadata:', metadata_path)
        print('Beta selected: NO; held-out validation/test routes accessed: NO')
        print('STEP 5.20g SINGLE BETA PROBE TRAINING COMPLETED')
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--self-test', action='store_true')
    modes.add_argument('--smoke', action='store_true')
    modes.add_argument('--train-one', action='store_true')
    parser.add_argument('--variant', choices=VARIANTS, default='PPO-QP')
    parser.add_argument('--beta', type=float, choices=BETAS, default=0.10)
    parser.add_argument('--seed', type=int, choices=ALLOWED_TRAIN_SEEDS, default=11)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.smoke:
        run_training(variant='PPO-QP', beta=0.10, train_seed=11, smoke=True)
    else:
        run_training(variant=args.variant, beta=args.beta, train_seed=args.seed, smoke=False)


if __name__ == '__main__':
    main()
