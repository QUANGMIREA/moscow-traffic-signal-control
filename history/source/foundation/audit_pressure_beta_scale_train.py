"""STEP 5.20f: pressure/queue scale diagnostic on TRAIN DEMAND ONLY.

Run from project root on Windows:
  .\\.venv\\Scripts\\python.exe tests\\audit_pressure_beta_scale_train.py --self-test
  .\\.venv\\Scripts\\python.exe tests\\audit_pressure_beta_scale_train.py --smoke
  .\\.venv\\Scripts\\python.exe tests\\audit_pressure_beta_scale_train.py

Inputs: 8 TRAIN demand XML files verified by step 5.18 manifest.
Never opens validation/test route XML or any performance/evaluation output.
This is diagnostic reward-scale profiling, NOT beta optimization.
No PPO training, no checkpoint editing, no formal protocol freeze.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEMAND_ROOT = ROOT / '03_SUMO_Network' / 'demand_splits_v1'
MANIFEST = DEMAND_ROOT / 'demand_manifest.csv'
OUTPUT = (ROOT / '04_Experiments' / 'multi_agent_design' /
          'formal_preflight' / 'pressure_beta_scale_train_v1')
TRAIN_SEEDS = tuple(range(51001, 51009))
AGENTS = ('A2', 'A3', 'A4')
BETA_CANDIDATES = (0.03, 0.10, 0.30)
SUMO_SEED = 2028
INTERVAL = 5
EPISODE_SECONDS = 3600


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def choose_valid_action(mask, tick: int, index: int) -> int:
    """Deterministic, action-mask-compliant diagnostic control, not an RL policy."""
    mask = np.asarray(mask, dtype=np.bool_)
    if mask.shape != (2,) or not mask.any():
        raise AssertionError(f'Invalid action mask: {mask}')
    action = int(bool(mask[1]) and (not mask[0] or (tick + index) % 3 != 0))
    if not bool(mask[action]):
        raise AssertionError(f'Action violates mask: action={action}, mask={mask}')
    return action


def validate_inputs(smoke: bool):
    if not MANIFEST.is_file():
        raise FileNotFoundError(f'Missing demand manifest: {MANIFEST}')
    with MANIFEST.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    train = {int(row['demand_seed']): row for row in rows
             if row['split'] == 'train'}
    if set(train) != set(TRAIN_SEEDS):
        raise AssertionError(f'Train manifest seeds are not 51001..51008: {sorted(train)}')
    chosen = TRAIN_SEEDS[:1] if smoke else TRAIN_SEEDS
    inputs = []
    for seed in chosen:
        row = train[seed]
        # Restrict paths: no arbitrary paths or validation/test routes.
        expected = (DEMAND_ROOT / 'train' /
                    f'moscow_train_demand_seed{seed}.rou.xml')
        if (ROOT / row['route_file']).resolve() != expected.resolve():
            raise AssertionError(f'Train route mismatch in manifest for seed={seed}')
        if not expected.is_file() or digest(expected) != row['sha256']:
            raise AssertionError(f'Missing/tampered train route: {expected}')
        if int(row['expected_vehicles_at_scale4']) != 1312:
            raise AssertionError('Unexpected fleet count (expected 1312)')
        inputs.append((seed, expected, row['sha256']))
    return inputs


def statistics(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise AssertionError('Invalid sample values')
    return {
        'n': int(arr.size), 'mean': float(np.mean(arr)),
        'p50': float(np.quantile(arr, .5)),
        'p90': float(np.quantile(arr, .9)),
        'p95': float(np.quantile(arr, .95)),
        'max': float(np.max(arr)),
        'positive_fraction': float(np.mean(arr > 0)),
    }


def run_sumo_one(seed: int, route: Path, seconds: int):
    # Import only when actually running SUMO, enabling pure self-tests elsewhere.
    from multi_tls_parallel_env import MoscowTLSParallelEnv
    env = MoscowTLSParallelEnv(
        route_file=route,
        episode_seconds=seconds,
        decision_interval=INTERVAL,
        demand_scale=4.0,
        min_green=10,
        max_green=30,
        include_neighbor_obs=False,
        pad_local_to_32=True,
        pressure_beta=1.0,  # Meter both components; NOT a beta trial.
        enforce_action_masks=True,
    )
    records = []
    try:
        obs, _ = env.reset(seed=SUMO_SEED)
        assert all(obs[a].shape == (32,) for a in AGENTS)
        for tick in range(seconds // INTERVAL):
            masks = {a: env.action_masks(a) for a in AGENTS}
            actions = {a: choose_valid_action(masks[a], tick, i)
                       for i, a in enumerate(AGENTS)}
            obs, rewards, terminated, truncated, infos = env.step(actions)
            for agent in AGENTS:
                info = infos[agent]
                q = float(info['mean_queue_component'])
                p = float(info['mean_pressure_component'])
                reward = float(rewards[agent])
                if not all(map(math.isfinite, (q, p, reward))) or min(q, p) < 0:
                    raise AssertionError(f'Invalid reward components: {agent} q={q} p={p}')
                if not math.isclose(reward, -(q + p), rel_tol=0, abs_tol=1e-6):
                    raise AssertionError(f'Inconsistent post-step aggregation {agent}: {reward}, {q}, {p}')
                if int(info['rejected_switches']) != 0:
                    raise AssertionError(f'Invalid rejected switch: {agent}')
                records.append({
                    'demand_seed': seed,
                    'sim_seed': SUMO_SEED,
                    'tick': tick,
                    'time_s': (tick+1)*INTERVAL,
                    'agent': agent,
                    'queue_component': q,
                    'pressure_component': p,
                    'masked_action': int(actions[agent]),
                    'valid_keep': int(bool(masks[agent][0])),
                    'valid_switch': int(bool(masks[agent][1])),
                })
                if bool(terminated[agent]) or bool(truncated[agent]) != (tick == seconds // INTERVAL - 1):
                    raise AssertionError(f'Unexpected episode boundary: {agent} tick={tick}')
        if len(records) != (seconds // INTERVAL) * len(AGENTS):
            raise AssertionError('Unexpected number of agent-tick records')
        return records
    finally:
        env.close()


def summarize(all_records):
    group = defaultdict(lambda: {'q': [], 'p': []})
    for row in all_records:
        for key in ('ALL', row['agent'], f'seed{row["demand_seed"]}'):
            group[key]['q'].append(row['queue_component'])
            group[key]['p'].append(row['pressure_component'])
    summary = []
    for group_name in sorted(group):
        q = statistics(group[group_name]['q'])
        p = statistics(group[group_name]['p'])
        line = {'group': group_name,
                'agent_ticks': q['n'],
                'queue_mean': q['mean'], 'queue_p50': q['p50'],
                'queue_p90': q['p90'], 'queue_p95': q['p95'],
                'pressure_mean': p['mean'], 'pressure_p50': p['p50'],
                'pressure_p90': p['p90'], 'pressure_p95': p['p95'],
                'queue_nonzero_fraction': q['positive_fraction'],
                'pressure_nonzero_fraction': p['positive_fraction']}
        for beta in BETA_CANDIDATES:
            tag = f'beta_{beta:.2f}_pressure_over_queue'
            line[tag] = beta * p['mean'] / q['mean'] if q['mean'] > 0 else None
        summary.append(line)
    return summary


def self_test():
    assert choose_valid_action([True, False], 1, 0) == 0
    assert choose_valid_action([False, True], 1, 0) == 1
    assert choose_valid_action([True, True], 3, 0) == 0
    assert choose_valid_action([True, True], 4, 0) == 1
    try:
        choose_valid_action([False, False], 1, 0)
    except AssertionError:
        pass
    else:
        raise AssertionError('Invalid mask must be rejected')
    rows = [
        {'agent': a, 'demand_seed': 51001, 'queue_component': .1, 'pressure_component': .2}
        for a in AGENTS
    ]
    s = summarize(rows)
    all_row = next(r for r in s if r['group'] == 'ALL')
    assert math.isclose(all_row['beta_0.10_pressure_over_queue'], .2)
    zero_rows = [dict(r, queue_component=0.0) for r in rows]
    zero_all = next(r for r in summarize(zero_rows) if r['group'] == 'ALL')
    assert zero_all['beta_0.10_pressure_over_queue'] is None
    print('PASS: action-mask schedule, component scale and zero-denominator handling')
    print('STEP 5.20f SELF-TEST COMPLETED (NO PROJECT FILES READ)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    print('=' * 90)
    print('STEP 5.20f — PRESSURE β SCALE PREFLIGHT (TRAIN DEMAND ONLY)')
    print('=' * 90)
    if args.self_test:
        self_test()
        return
    sources = validate_inputs(args.smoke)
    seconds = 600 if args.smoke else EPISODE_SECONDS
    records = []
    for seed, route, file_hash in sources:
        data = run_sumo_one(seed, route, seconds)
        records.extend(data)
        q = statistics([r['queue_component'] for r in data])
        p = statistics([r['pressure_component'] for r in data])
        ratio = (.1*p['mean']/q['mean']) if q['mean'] else float('nan')
        print(f'TRAIN seed={seed} | ticks={seconds//INTERVAL} | agent-ticks={len(data)} | '
              f'meanQ={q["mean"]:.5f} meanP={p["mean"]:.5f} | '
              f'β=0.10 term ratio={ratio:.3f} | route_sha256={file_hash[:12]}...')
    results = summarize(records)
    full = next(r for r in results if r['group'] == 'ALL')
    print('AGGREGATE TRAIN COMPONENTS:',
          f'Q={full["queue_mean"]:.6f}, P={full["pressure_mean"]:.6f}')
    for beta in BETA_CANDIDATES:
        print(f'  β={beta:.2f}: mean(β·P)/mean(Q) = '
              f'{full[f"beta_{beta:.2f}_pressure_over_queue"]:.3f}')
    if args.smoke:
        print('PASS: train-only diagnostic smoke, no files created')
        print('STEP 5.20f SMOKE COMPLETED (NO BETA SELECTED)')
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    details_path = OUTPUT / 'train_pressure_queue_agent_ticks.csv'
    summary_path = OUTPUT / 'train_pressure_queue_summary.csv'
    with details_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    with summary_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
    contract = {
        'status': 'TRAIN_SCALE_DIAGNOSTIC_NOT_BETA_SELECTION',
        'creation_time_utc': datetime.now(timezone.utc).isoformat(),
        'train_demand_seeds': list(TRAIN_SEEDS),
        'train_route_sha256': {str(seed): fh for seed, _, fh in sources},
        'sumo_seed': SUMO_SEED,
        'diagnostic_policy': 'deterministic mask-compliant tick schedule; NOT PPO',
        'episode_seconds': seconds,
        'decision_interval_s': INTERVAL,
        'agent_slots': list(AGENTS),
        'pressure_reward_formula': '-Qnorm - beta * abs(sum(density_up-density_down)) / M',
        'beta_grid_candidate': list(BETA_CANDIDATES),
        'proposed_selection_rule': (
            'Train QP and QPN with identical training-seed schedules and budget '
            'for every positive beta; on validation, first require all 1312 '
            'vehicles complete by 4200s and zero teleports for BOTH arms on '
            'all three validation demand seeds; rank eligible betas by the '
            'unweighted mean of route-defined-cohort waiting time averaged '
            'over QP and QPN and validation demand seeds; break ties by '
            'mean similarly computed travel time then smaller beta. '
            'If none eligible, report that no beta is feasible under this '
            'rule and revise the study protocol openly BEFORE testing.'
        ),
        'NOTE': (
            'This is a candidate preregistration. Training budget and seed schedule '
            'must be fixed in the next step before validation is run. '
            'Neither beta ranking nor the formal experimental protocol is frozen.'
        ),
        'mean_component_statistics': full,
        'source_sha256': {
            'environment': digest(ROOT / 'tests' / 'multi_tls_parallel_env.py'),
            'action_masks': digest(ROOT / 'tests' / 'action_mask_rules.py'),
            'pressure_movements': digest(
                ROOT / '04_Experiments' / 'multi_agent_design' / 'pressure_audit' /
                'green_phase_movements.csv'),
        },
        'outputs': {str(path.name): digest(path) for path in (details_path, summary_path)},
        'test_data_accessed': False,
        'validation_data_accessed': False,
    }
    contract_path = OUTPUT / 'beta_scale_and_selection_rule_CANDIDATE.json'
    contract_path.write_text(json.dumps(contract, ensure_ascii=False, indent=2) + '\n',
                             encoding='utf-8')
    print('PASS: train-only component scale profiled on all 8 demand realizations')
    print('Saved:', details_path)
    print('Saved:', summary_path)
    print('Saved:', contract_path)
    print('Held-out validation/test routes accessed: NO')
    print('Beta selected: NO; formal protocol freeze: NOT YET')
    print('STEP 5.20f PRESSURE BETA SCALE PREFLIGHT COMPLETED')


if __name__ == '__main__':
    main()
