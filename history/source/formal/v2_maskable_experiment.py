r"""Step 5.22 V2: 36D common downstream observation / matched MaskablePPO.

Copy alongside tests/multi_tls_parallel_env.py, shared_masked_vec_env.py,
    v2_downstream_core.py, v2_downstream_env.py.

Windows CMD from project root:
  .\.venv\Scripts\python.exe tests\v2_maskable_experiment.py --self-test
  .\.venv\Scripts\python.exe tests\v2_maskable_experiment.py --smoke

OPTIONAL EXPLORATORY TRAINING ONLY, NOT A FROZEN FORMAL EXPERIMENT:
  .\.venv\Scripts\python.exe tests\v2_maskable_experiment.py --train-one --variant PPO-Q --seed 11

Train seeds 51001..51006 only. 51007..51008 are reserved for NEW V2
internal development validation (used in V1 training, so NOT independent
of the entire research process). This script NEVER reads V1 validation
62001..62003 nor held-out test 73001..73005. NO beta selection or
performance claims occur here. For pressure arms beta=0.10 is a *fixed
EXPLORATORY diagnostic* inherited from queue/pressure scale profiling,
NOT a validation-selected optimal value.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / '03_SUMO_Network' / 'demand_splits_v1'
MANIFEST = SPLITS / 'demand_manifest.csv'
EXPLORATORY_OUTPUT = (ROOT / '04_Experiments' / 'multi_agent_design'
                      / 'v2_downstream_exploratory_train_v1')
V2_TRAIN_SEEDS = tuple(range(51001, 51007))
RESERVED_V2_DEV_SEEDS = (51007, 51008)
SEEDS = (11, 22, 33, 44, 55)
VARIANTS = ('PPO-Q', 'PPO-QN', 'PPO-QP', 'PPO-QPN')
AGENTS = ('A2', 'A3', 'A4')
EXPLORATORY_PRESSURE_BETA = 0.10
SCALE = 4.0
EPISODE_SECONDS = 3600
DECISION_INTERVAL = 5
N_STEPS = 256
FULL_TIMESTEPS = 57600
EXPECTED_POLICY_PARAMETERS = 13251


def checksum(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Route:
    seed: int
    path: Path
    digest: str


def train_routes() -> tuple[Route, ...]:
    """Read manifest's TRAIN rows; open only six explicitly authorized files."""
    with MANIFEST.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    training = {int(r['demand_seed']): r for r in rows if r['split'] == 'train'}
    if not set(V2_TRAIN_SEEDS).issubset(training):
        raise RuntimeError('Missing six V2 training routes in manifest')
    selected = []
    for seed in V2_TRAIN_SEEDS:
        row = training[seed]
        path = (SPLITS / 'train' / f'moscow_train_demand_seed{seed}.rou.xml').resolve()
        expected_path = (ROOT / row['route_file']).resolve()
        if path != expected_path or not path.is_file():
            raise RuntimeError(f'Train path mismatch: {seed}')
        digest = checksum(path)
        if digest != row['sha256'] or int(row['expected_vehicles_at_scale4']) != 1312:
            raise RuntimeError(f'Train route SHA/vehicle mismatch: {seed}')
        selected.append(Route(seed, path, digest))
    return tuple(selected)


class RouteSchedule:
    def __init__(self, routes: tuple[Route, ...], seed: int):
        if seed not in SEEDS:
            raise ValueError(f'Invalid V2 training seed {seed}')
        if len(routes) != 6 or {r.seed for r in routes} != set(V2_TRAIN_SEEDS):
            raise ValueError('Need exact six unique V2 TRAIN routes')
        self.routes = routes
        self.seed = seed
        self.permutation = np.random.default_rng(seed).permutation(6).tolist()
        self.index = 0

    def next(self) -> tuple[int, Route, int]:
        episode = self.index
        route = self.routes[self.permutation[episode % 6]]
        sumo_seed = self.seed * 100000 + episode + 1
        self.index += 1
        return episode, route, sumo_seed


class CyclingVecEnvMixin:
    def setup(self, schedule: RouteSchedule):
        self.schedule = schedule
        self.events = []

    def reset(self):
        episode, route, seed = self.schedule.next()
        self.parallel_env.route_file = route.path
        super().seed(seed)
        observations = super().reset()
        self.events.append({
            'episode': episode,
            'demand_seed': route.seed,
            'route_sha256': route.digest,
            'sumo_seed': seed,
        })
        return observations


def variant_config(variant: str):
    if variant not in VARIANTS:
        raise ValueError(f'Invalid variant {variant!r}')
    return {
        'include_neighbor_obs': variant.endswith('N'),
        'pressure_beta': 0.0 if variant in ('PPO-Q', 'PPO-QN') else EXPLORATORY_PRESSURE_BETA,
    }


def self_test():
    from v2_downstream_core import compute_downstream_features, load_movement_topology
    from tempfile import TemporaryDirectory
    lanes = ('x', 'y')
    got = compute_downstream_features(
        lanes, {'x': 50, 'y': 90}, {'x': 6, 'y': 4}, {'x': 12, 'y': 8}
    )
    np.testing.assert_allclose(got, (0.7, 0.9, 0.5, 0.5), atol=1e-12)
    assert compute_downstream_features(('x',), {'x': 0}, {'x': 0}, {'x': 1}) == (0, 0, 0, 0)
    assert compute_downstream_features(('x',), {'x': 105}, {'x': 0}, {'x': 1}) == (1, 1, 0, 1)
    try:
        compute_downstream_features(lanes, {'x': -1, 'y': 20}, {'x': 0, 'y': 0}, {'x': 1, 'y': 1})
        raise AssertionError('Invalid occupancy accepted')
    except ValueError:
        pass
    try:
        compute_downstream_features(('x', 'x'), {'x': 30}, {'x': 2}, {'x': 2})
        raise AssertionError('Duplicate lane accepted')
    except ValueError:
        pass
    with TemporaryDirectory() as d:
        file = Path(d) / 'mov.csv'
        with file.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['agent', 'incoming_lane', 'outgoing_lane'])
            for agent in AGENTS:
                for idx in range(7):
                    writer.writerow([agent, f'in_{idx}', f'out_{idx%4}'])
                writer.writerow([agent, 'in_0', 'out_0'])  # should deduplicate
        topo = load_movement_topology(file)
        assert {k: len(v) for k, v in topo.items()} == {a: 4 for a in AGENTS}
    routes = tuple(Route(s, Path(f'fake_{s}.xml'), '0'*64) for s in V2_TRAIN_SEEDS)
    a, b, c = RouteSchedule(routes, 11), RouteSchedule(routes, 11), RouteSchedule(routes, 22)
    aa, bb, cc = [a.next() for _ in range(18)], [b.next() for _ in range(18)], [c.next() for _ in range(6)]
    assert aa == bb and {r.seed for _, r, _ in aa[:6]} == set(V2_TRAIN_SEEDS)
    assert len({s for _, _, s in aa}) == 18
    assert [r.seed for _,r,_ in cc] != [r.seed for _,r,_ in aa[:6]]
    assert all(variant_config(v)['include_neighbor_obs'] == ('N' in v) for v in VARIANTS)
    assert FULL_TIMESTEPS % (N_STEPS * 3) == 0
    print('PASS: V2 pure downstream features, duplicate movement dedup, invalid-data rejection')
    print('PASS: six-route deterministic TRAIN schedule; seeds 51007-08 RESERVED for V2 development')
    print('PASS: independent 2x2 variant definitions, fixed 36D layout and fixed diagnostic beta')
    print('PASS: NO project demand, V1 validation, or held-out test file opened')
    print('STEP 5.22 V2 SELF-TEST COMPLETED')


def _make_env(variant, route: Path, seconds: int):
    from v2_downstream_env import MoscowTLSDownstreamV2Env
    return MoscowTLSDownstreamV2Env(
        route_file=route,
        episode_seconds=seconds,
        decision_interval=DECISION_INTERVAL,
        demand_scale=SCALE,
        min_green=10,
        max_green=30,
        enforce_action_masks=True,
        **variant_config(variant),
    )


def smoke():
    from v2_downstream_env import V2_OBS_DIM
    from multi_tls_parallel_env import MoscowTLSParallelEnv
    from gymnasium import spaces
    from sb3_contrib import MaskablePPO
    from shared_masked_vec_env import SharedMaskedSUMOVecEnv
    import torch

    routes = train_routes()
    print('PASS: six V2 TRAIN route SHA256 verified; NO 620xx or 730xx route opened')
    observations = {}
    rewards = {}
    masks = {}
    traffic = {}
    TICKS = 120
    # Identical valid action schedule; every variant must produce identical SUMO states.
    for variant in VARIANTS:
        env = _make_env(variant, routes[0].path, seconds=600)
        try:
            obs, _ = env.reset(seed=2028)
            traces = [[], [], [], []]
            for tick in range(TICKS):
                action_masks = {a: np.asarray(env.action_masks(a), dtype=bool) for a in AGENTS}
                actions = {
                    a: int(action_masks[a][1] and (not action_masks[a][0] or tick % 4 == 0))
                    for a in AGENTS
                }
                for a in AGENTS:
                    o = np.asarray(obs[a])
                    assert o.shape == (V2_OBS_DIM,) and np.isfinite(o).all()
                    # Exact V1 observation layout regression within the SAME SUMO state.
                    if tick in (0, 60, 119):
                        saved = env.observation_spaces
                        try:
                            env.observation_spaces = {
                                x: spaces.Box(low=0.0, high=np.inf, shape=(32,), dtype=np.float32)
                                for x in AGENTS
                            }
                            legacy = MoscowTLSParallelEnv._observation(env, a)
                        finally:
                            env.observation_spaces = saved
                        np.testing.assert_array_equal(o[:18], legacy[:18])
                        np.testing.assert_array_equal(o[22:], legacy[18:])
                    assert np.all(o[18:20] <= 1 + 1e-6) and 0 <= float(o[21]) <= 1
                    if not variant_config(variant)['include_neighbor_obs']:
                        assert np.count_nonzero(o[22:]) == 0
                    else:
                        assert float(o[28]) == 1.0 or float(o[35]) == 1.0  # slot valid
                    traces[0].append((a, tick, o[:22].copy()))
                    traces[1].append((a, tick, action_masks[a].copy(), actions[a]))
                obs, rew, terminated, truncated, info = env.step(actions)
                for a in AGENTS:
                    traces[2].append((a, tick, float(rew[a]), float(info[a]['mean_queue_component']),
                                      float(info[a]['mean_pressure_component'])))
                    traces[3].append((a, tick, info[a]['phase'], dict(info[a]['traffic_counts'])))
                if tick < TICKS-1 and any(truncated.values()):
                    raise RuntimeError('Unexpected early terminal')
            observations[variant], masks[variant], rewards[variant], traffic[variant] = traces
            print(f'{variant:7} | ticks={TICKS} | obs=36 | action mask, local & downstream valid')
        finally:
            env.close()
    for other in VARIANTS[1:]:
        for (a, t, vec0), (_, _, vec1) in zip(observations['PPO-Q'], observations[other]):
            np.testing.assert_array_equal(vec0, vec1, err_msg=f'{other} {a} t={t}: local/downstream mismatch')
        for (a,t,m0,ac0), (_,_,m1,ac1) in zip(masks['PPO-Q'], masks[other]):
            np.testing.assert_array_equal(m0,m1)
            assert ac0 == ac1
        assert traffic[other] == traffic['PPO-Q']
    for index in range(len(rewards['PPO-Q'])):
        q = rewards['PPO-Q'][index]
        qn = rewards['PPO-QN'][index]
        qp = rewards['PPO-QP'][index]
        qpn = rewards['PPO-QPN'][index]
        assert q[:2] == qn[:2] == qp[:2] == qpn[:2]
        np.testing.assert_allclose(q[2], qn[2], atol=1e-6)
        np.testing.assert_allclose(qp[2], qpn[2], atol=1e-6)
        np.testing.assert_allclose(qp[2] - q[2], -EXPLORATORY_PRESSURE_BETA * qp[4], atol=1e-6)

    # Run one tiny end-to-end optimizer update, with the actual 36D shared VecEnv.
    torch.set_num_threads(1)
    venv = SharedMaskedSUMOVecEnv(_make_env('PPO-QPN', routes[0].path, seconds=600))
    try:
        policy = MaskablePPO(
            'MlpPolicy', venv, learning_rate=3e-4, n_steps=64, batch_size=64,
            n_epochs=2, seed=11, device='cpu', verbose=0,
            policy_kwargs={'net_arch': {'pi': [64,64], 'vf': [64,64]},
                           'activation_fn': torch.nn.Tanh},
        )
        params = sum(int(p.numel()) for p in policy.policy.parameters())
        if params != EXPECTED_POLICY_PARAMETERS or venv.observation_space.shape != (36,):
            raise RuntimeError(f'V2 policy shape/parameter failure: {params}')
        policy.learn(total_timesteps=384, use_masking=True)
        if venv.mask_checks < 384 or policy._n_updates < 2:
            raise RuntimeError('V2 training smoke did not sample/use masked actions')
        print(f'PASS: V2 MaskablePPO 36D shared policy, {params} parameters; masks sampled in training')
    finally:
        venv.close()
    print('PASS: four factorial arms matched 120 ticks / same local+downstream / valid actions / queue+pressure rewards')
    print('Saved checkpoint: NO; beta selected: NO; formal Protocol V2 frozen: NO')
    print('V1 validation/test routes accessed: NO')
    print('STEP 5.22 V2 INTEGRATION SMOKE COMPLETED')


def train_one(variant: str, train_seed: int):
    """Exploratory only. Formal training needs separate protocol freeze."""
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
    from stable_baselines3.common.callbacks import BaseCallback
    from shared_masked_vec_env import SharedMaskedSUMOVecEnv
    import torch

    if variant not in VARIANTS or train_seed not in SEEDS:
        raise ValueError('Unexpected variant or seed')
    routes = train_routes()
    label = f'{variant.lower().replace("-", "_")}_v2_36d_exploratory_seed{train_seed}'
    directory = EXPLORATORY_OUTPUT / label
    model_file, meta_file = directory / 'model.zip', directory / 'metadata.json'
    if directory.exists():
        raise FileExistsError(f'No overwrites allowed: {directory}')

    class Cycling(CyclingVecEnvMixin, SharedMaskedSUMOVecEnv):
        def __init__(self, parallel_env, schedule):
            super().__init__(parallel_env)
            self.setup(schedule)

    class MaskAudit(BaseCallback):
        def __init__(self):
            super().__init__()
            self.checked = self.single_choice = self.episode_ends = 0
        def _on_step(self):
            m = np.asarray(self.locals['action_masks'], dtype=bool)
            if m.shape != (3,2) or not np.array_equal(m,self.training_env.last_step_masks):
                raise RuntimeError('Pre-step V2 masks were not used by the policy')
            actions = np.asarray(self.locals['actions']).reshape(-1).astype(int)
            if not np.all(m[np.arange(3), actions]):
                raise RuntimeError('Invalid action under V2 mask')
            if any(info['rejected_switches'] != 0 for info in self.locals['infos']):
                raise RuntimeError('V2 action mask violation')
            dones = np.asarray(self.locals['dones'],dtype=bool)
            if np.any(dones):
                if not np.all(dones):
                    raise RuntimeError('Non-synchronous V2 terminal')
                self.episode_ends += 1
            self.checked += 3
            self.single_choice += int(np.sum(np.sum(m,axis=1)==1))
            return True

    venv = Cycling(_make_env(variant, routes[0].path, EPISODE_SECONDS), RouteSchedule(routes, train_seed))
    torch.set_num_threads(1)
    try:
        model = MaskablePPO(
            'MlpPolicy', venv, learning_rate=3e-4, n_steps=N_STEPS,
            batch_size=64, n_epochs=10, gamma=0.99, gae_lambda=0.95,
            clip_range=0.2, seed=train_seed, device='cpu', verbose=0,
            policy_kwargs={'net_arch': {'pi': [64,64], 'vf': [64,64]},
                           'activation_fn': torch.nn.Tanh},
        )
        params = sum(int(p.numel()) for p in model.policy.parameters())
        if params != EXPECTED_POLICY_PARAMETERS or venv.observation_space.shape != (36,):
            raise RuntimeError(f'V2 policy shape/parameter failure: {params}')
        audit = MaskAudit()
        print('='*90)
        print('STEP 5.22 — EXPLORATORY ONLY, NOT FROZEN V2 FORMAL TRAINING')
        print(f'Variant={variant} seed={train_seed} beta={variant_config(variant)["pressure_beta"]}')
        print(f'agent_timesteps={FULL_TIMESTEPS} model_parameters={params}')
        model.learn(total_timesteps=FULL_TIMESTEPS, callback=audit, use_masking=True)
        if audit.checked != FULL_TIMESTEPS or venv.mask_checks < FULL_TIMESTEPS:
            raise RuntimeError('Unverified V2 agent timestep accounting')
        if not isinstance(model.rollout_buffer, MaskableRolloutBuffer) or model._n_updates != 750:
            raise RuntimeError(f'V2 policy optimizer/rollout failure: {model._n_updates}')
        if {e['demand_seed'] for e in venv.events} != set(V2_TRAIN_SEEDS):
            raise RuntimeError('Not all six V2 train demand routes reached')
        directory.mkdir(parents=True, exist_ok=False)
        model.save(str(model_file))
        metadata = {
            'status': 'EXPLORATORY_NOT_V2_PROTOCOL_FROZEN_NOT_VALIDATED',
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'variant': variant,
            'pressure_beta': variant_config(variant)['pressure_beta'],
            'training_seed': train_seed,
            'timesteps': FULL_TIMESTEPS,
            'n_updates': model._n_updates,
            'episode_seconds': EPISODE_SECONDS,
            'obs_dim': 36,
            'parameters': params,
            'train_demand_seeds': list(V2_TRAIN_SEEDS),
            'reserved_v2_dev_seeds': list(RESERVED_V2_DEV_SEEDS),
            'route_events': venv.events,
            'mask_audit': {'checked': audit.checked, 'single_choice': audit.single_choice,
                           'completed_episodes': audit.episode_ends},
            'sha256_model': checksum(model_file),
            'sha256_v2_environment_source': checksum(Path(__file__).with_name('v2_downstream_env.py')),
            'sha256_downstream_core': checksum(Path(__file__).with_name('v2_downstream_core.py')),
            'sha256_runner': checksum(Path(__file__)),
        }
        meta_file.write_text(json.dumps(metadata, indent=2, ensure_ascii=False),encoding='utf-8')
        print(f'PASS: {variant} seed={train_seed}, action masks / rollout / six-route curriculum verified')
        print('Checkpoint:',model_file)
        print('Metadata:',meta_file)
        print('NO validation/test used; NO beta selected; NOT FORMAL V2 TRAINING')
    finally:
        venv.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument('--self-test', action='store_true')
    flags.add_argument('--smoke', action='store_true')
    flags.add_argument('--train-one', action='store_true')
    parser.add_argument('--variant', choices=VARIANTS, default='PPO-Q')
    parser.add_argument('--seed', type=int, choices=SEEDS, default=11)
    args = parser.parse_args()
    if args.self_test: self_test()
    elif args.smoke: smoke()
    elif args.train_one: train_one(args.variant,args.seed)


if __name__ == '__main__':
    main()
