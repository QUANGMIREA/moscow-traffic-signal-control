
"""Frozen, resumable V4 evaluations. Historic experiment directories are read only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import shutil
import site
from statistics import mean, median, stdev
import subprocess
import sys
import tempfile
import time

# The legacy venv adds the roaming user-site even with PYTHONNOUSERSITE=1.
user_site = Path(site.getusersitepackages()).resolve()
if any((user_site / 'cv2').glob('*.pyd')) or (user_site / 'cv2').exists():
    sys.modules.setdefault('cv2', None)

import step_5_35_sensitivity as sensitivity
import step_5_36_scalability as scalability
import step_5_37_statistics as statistics
import v2_external_test_grid as external

ROOT = sensitivity.ROOT
BASE = sensitivity.BASE / 'v4_teacher_revision_v1'
SEEDS = sensitivity.SEEDS
LB = sensitivity.LB
read, write, sha, csvwrite, need = (
    sensitivity.read, sensitivity.write, sensitivity.sha, sensitivity.csvwrite, sensitivity.need
)
HISTORICAL = {39: 300, 40: 225, 41: 60}
EXPECTED = {39: 100, 40: 200, 41: 120, 42: 600, 43: 900, 44: 4200, 45: 180, 46: 300}
NAMES = {
    39: 'Extended Neighbor Ablation', 40: 'Extended Demand Generalization',
    41: 'Extended Learning Dynamics', 42: 'Reward Function Optimization',
    43: 'Multi-Demand Training', 44: 'Independent Parameter Validation',
    45: 'Max-Pressure Decision Analysis', 46: 'Full Computational Cost',
}


def folder(step):
    return BASE / f'step_5_{step}'


def stage(where, name):
    root = where / 'staging'
    root.mkdir(exist_ok=True, parents=True)
    return Path(tempfile.mkdtemp(prefix=name + '_', dir=root))


def key(c):
    return f"{c['footprint']}TLS_{c['method']}_s{c['seed']}_d{c['demand']}_x{c['scale']}"


def case(method, seed, demand, scale=4, footprint=3):
    return dict(method=method, seed=seed, demand=demand, scale=scale, footprint=footprint)


@lru_cache(maxsize=1)
def old_routes():
    return sensitivity.verified_routes()


@lru_cache(maxsize=1)
def fresh_routes():
    return statistics.verify()


@lru_cache(maxsize=None)
def route(demand, scale):
    if demand in statistics.DEMANDS:
        path = fresh_routes()[1][demand]['path']
    else:
        path = old_routes()[demand]['path']
    return sensitivity.expand(path, scale)


@lru_cache(maxsize=None)
def verified_v2_model(method, seed):
    import v2_formal_freeze as frozen
    import v2_formal_train_grid as train
    import v2_external_test_freeze as heldout

    j = next(j for j in frozen.jobs() if (j['variant'], j['training_seed']) == (method, seed))
    train.verify_trained_one(j, frozen.verify_plan()[1])
    path = train.job_paths(j)[1]
    expected = read(heldout.FROZEN)['provenance']['model_checkpoint_sha256'][j['job_id']]
    need(sha(path) == expected, f'Frozen V2 checkpoint changed: {path}')
    return path


def model(c):
    if c['footprint'] == 3 and c['method'] == 'PPO-Q':
        return verified_v2_model(c['method'], c['seed'])
    return statistics.model_path(c)


def design(step):
    if step == 39:
        new = [case('PPO-Q', s, d) for s in SEEDS for d in statistics.DEMANDS]
        reuse = [case(m, s, d, footprint=n) for n, m in
                 ((3, 'PPO-QN'), (7, 'PPO-Q'), (7, 'PPO-QN'))
                 for s in SEEDS for d in statistics.DEMANDS]
    elif step == 40:
        import step_5_34_rl_baselines as old

        new = [case(m, s, d, x) for m in old.METHODS for s in SEEDS
               for d in sensitivity.TEST for x in sensitivity.SCALES if x != 4]
        reuse = [case(m, s, d) for m in old.METHODS for s in SEEDS for d in sensitivity.TEST]
        reuse.extend(case(c['method'], c['seed'], c['demand'], c['scale'])
                     for c in sensitivity.density_cases())
    else:
        raise ValueError(f'Step {step} is not implemented')
    need(len(new) == EXPECTED[step] and len(reuse) == HISTORICAL[step], 'Incorrect grid size')
    need(len({key(c) for c in new + reuse}) == len(new) + len(reuse), 'Duplicate case keys')
    return new, reuse


def old_result(c, step):
    r = route(c['demand'], c['scale'])
    p = model(c)
    if step == 39:
        historic = {k: v for k, v in c.items() if k != 'scale'}
        source = statistics.OUT / 'evaluation' / scalability.cid(historic)
        data = scalability.check_eval(historic, r, fresh_routes()[0], source, p)
    elif c['method'] in statistics.METHODS3[:2]:
        import step_5_34_rl_baselines as old

        source = old.eval_path(c['method'], c['seed'], c['demand'])
        data = old.check_eval(c['method'], c['seed'], c['demand'], r, sha(old.OUT / 'plan.json'))
    else:
        historic = {k: v for k, v in c.items() if k != 'footprint'}
        historic.update(study='density', beta=0.)
        source = sensitivity.eval_dir(historic)
        data = sensitivity.check_eval(historic, r, sha(sensitivity.OUT / 'plan.json'))
    need(data is not None, f'Missing frozen case: {source}')
    return source, normalize(data, c, r, source, 'historical')


def normalize(data, c, r, source, origin):
    trip = source / 'tripinfo.xml'
    counts = {k: data[k] for k in ('departed', 'arrived', 'teleports', 'remaining')}
    metrics = sensitivity.metrics(external.parse_tripinfo(trip), r, counts)
    recorded = data.get(LB, data.get('cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s'))
    need(recorded is not None and math.isclose(recorded, metrics[LB], abs_tol=1e-8), 'T_LB mismatch')
    p = model(c)
    need(data['route_sha'] == r['sha256'] and data['model_sha'] == (sha(p) if p else None), 'Input drift')
    return {**c, 'id': key(c), 'origin': origin, 'route_sha': r['sha256'],
            'model_sha': data['model_sha'], 'tripinfo_sha': sha(trip),
            'source': source.relative_to(ROOT).as_posix(), **counts, **metrics,
            'arrived_3600': data['arrived_3600'], 'mean_normalized_queue': data['mean_normalized_queue'],
            'decision_ms': data.get('decision_ms_per_tick', data.get('decision_ms_per_three_agents'))}


def frozen_plan(step):
    path = folder(step) / 'plan.json'
    p = read(path)
    for name, digest in p['inputs'].items():
        need(sha(ROOT / name) == digest, f'Frozen input changed: {name}')
    return p, sha(path)


def freeze(step):
    dest = folder(step)
    path = dest / 'plan.json'
    if path.exists():
        frozen_plan(step)
        return
    need((dest / 'smoke.json').is_file(), 'Run real SUMO smoke first')
    new, reused = design(step)
    verified = [old_result(c, step) for c in reused]
    paths = {route(c['demand'], c['scale'])['path'] for c in new + reused}
    paths.update(p for c in new + reused if (p := model(c)) is not None)
    paths.update(ROOT / 'tests' / n for n in ('teacher_revision_common.py',
                 'step_5_35_sensitivity.py', 'step_5_36_scalability.py', 'step_5_37_statistics.py',
                 'step_5_34_rl_baselines.py', 'v2_downstream_env.py', 'multi_tls_parallel_env.py',
                 'action_mask_rules.py', 'phase_manager.py', 'v2_downstream_core.py'))
    paths.update(ROOT / 'tests' / n for n in ('v2_formal_freeze.py', 'v2_external_test_freeze.py',
                 'v2_external_test_grid.py', 'baseline_controllers.py'))
    paths.add(sensitivity.MOVEMENTS)
    paths.add(scalability.NET)
    inputs = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}
    plan = dict(step=step, design='retrospective', seed=2028, horizon=4200,
                bootstrap_seed=20261207, bootstrap_replicates=20000,
                new=new, reused=[{'case': c, 'source': normalized['source'],
                'result_sha': sha(source / 'result.json'), 'trip_sha': normalized['tripinfo_sha']}
                    for c, (source, normalized) in zip(reused, verified)], inputs=inputs)
    tmp = stage(dest, 'freeze') / 'plan.json'
    write(tmp, plan)
    tmp.rename(path)
    print(f'FROZEN 5.{step}: {len(new)} new + {len(reused)} archived', flush=True)


def evaluate(c, r, directory, plan):
    from collections import Counter
    import numpy as np
    import traci
    import torch

    import step_5_34_rl_baselines as old
    from v2_downstream_env import MoscowTLSDownstreamV2Env

    torch.set_num_threads(1)
    checkpoint = model(c)
    if c['method'] == 'PPO-Q':
        from sb3_contrib import MaskablePPO

        policy = MaskablePPO.load(str(checkpoint), device='cpu')
        need(policy.observation_space.shape == (36,) and policy.action_space.n == 2, 'V2 shape mismatch')
        choose = lambda o, mask: policy.predict(o, action_masks=mask, deterministic=True)[0]
    else:
        policy = old.make(c['method'], c['seed'])
        policy.load(checkpoint)
        choose = lambda o, mask: old.choose(policy.predict(o, mask), mask)
    trip = directory / 'tripinfo.xml'
    env = MoscowTLSDownstreamV2Env(
        route_file=r['path'], tripinfo_output=trip, episode_seconds=4200, decision_interval=5,
        demand_scale=float(c['scale']), min_green=10, max_green=30, pressure_beta=0.,
        include_neighbor_obs=c['method'] != 'PPO-Q', enforce_action_masks=True,
    )
    counts, queues, latency = Counter(), [], 0.
    started = time.perf_counter()
    try:
        obs, _ = env.reset(seed=2028)
        obs = old.batch(obs)
        for t in range(840):
            mask = old.masks(env)
            start = time.perf_counter()
            acts = np.asarray(choose(obs, mask), dtype=int).reshape(-1)
            latency += time.perf_counter() - start
            need(acts.shape == (3,) and mask[np.arange(3), acts].all(), 'Illegal action')
            obs, _, done, info = old.step(env, acts)
            need(done == (t == 839), 'Horizon mismatch')
            counts.update(info[old.AGENTS[0]]['traffic_counts'])
            queues.extend(float(info[a]['mean_queue_component']) for a in old.AGENTS)
            if t == 719:
                arrivals = counts['arrived']
        remaining = int(traci.simulation.getMinExpectedNumber())
    finally:
        env.close()
    counts = {k: counts[k] for k in ('arrived', 'departed', 'teleports')} | {'remaining': remaining}
    result = {**c, **counts, **sensitivity.metrics(external.parse_tripinfo(trip), r, counts),
              'plan_sha': plan, 'route_sha': r['sha256'], 'model_sha': sha(checkpoint),
              'tripinfo_sha': sha(trip), 'mean_normalized_queue': mean(queues),
              'arrived_3600': arrivals, 'decision_ms_per_tick': latency * 1000 / 840,
              'wall_seconds': time.perf_counter() - started}
    write(directory / 'result.json', result)
    print(key(c), result[LB], result['teleports'], result['unfinished'], flush=True)
    return result


def self_test(step):
    new, reuse = design(step)
    assert len({key(c) for c in new + reuse}) == len(new) + len(reuse)
    assert statistics.sign_test([-1., -2., 0.]) == .5
    assert statistics.holm([.01, .04, .03]) == [.03, .06, .06]
    print(f'PASS self-test 5.{step}', flush=True)


def smoke(step):
    dest = folder(step)
    if (dest / 'smoke.json').exists():
        return
    candidates = design(step)[0]
    chosen = [candidates[0]]
    if step == 40:
        chosen.append(next(c for c in candidates if c['method'] == 'DQN-QN' and c['scale'] == 6))
    results = [run_case(step, c, smoke=True) for c in chosen]
    write(dest / 'smoke.json', {'excluded_from_research': True, 'cases': results})
    print(f'PASS real SUMO smoke 5.{step}', flush=True)


def run_case(step, c, smoke=False, plan=None):
    dest = folder(step)
    attempt = stage(dest, ('smoke_' if smoke else '') + key(c))
    cfg = {'case': c, 'plan_sha': plan, 'smoke': smoke}
    write(attempt / 'config.json', cfg)
    started = time.perf_counter()
    with (attempt / 'stdout.log').open('wb') as stdout, (attempt / 'stderr.log').open('wb') as stderr:
        code = subprocess.call([sys.executable, '-u', str(Path(__file__)), '--child', str(attempt)],
                               cwd=ROOT, stdout=stdout, stderr=stderr)
    write(attempt / 'attempt.json', {'exit_code': code, 'wall_seconds': time.perf_counter() - started})
    need(code == 0, f'SUMO case failed; attempt preserved at {attempt}')
    data = read(attempt / 'result.json')
    if not smoke:
        target = dest / 'completed' / key(c)
        target.parent.mkdir(exist_ok=True)
        attempt.rename(target)
    return data


def completed(step, c, digest):
    d = folder(step) / 'completed' / key(c)
    if not d.exists():
        return None
    data = read(d / 'result.json')
    need(data['plan_sha'] == digest and all(data[k] == v for k, v in c.items()) and
         data['tripinfo_sha'] == sha(d / 'tripinfo.xml'), f'Case drift: {d}')
    need(all(math.isfinite(data[k]) for k in (LB, 'mean_normalized_queue', 'decision_ms_per_tick')),
         f'Non-finite result: {d}')
    return normalize(data, c, route(c['demand'], c['scale']), d, 'new')


def run(step, *, once):
    p, digest = frozen_plan(step)
    for c in p['new']:
        if completed(step, c, digest) is not None:
            continue
        need(shutil.disk_usage(BASE).free > 2 * 1024**3, 'Less than 2 GiB free; case not started')
        try:
            r = run_case(step, c, plan=digest)
        except RuntimeError as err:
            stderr = Path(str(err).split(' at ')[-1]) / 'stderr.log'
            if not stderr.is_file() or 'FatalTraCIError' not in stderr.read_text(errors='replace'):
                raise
            r = run_case(step, c, plan=digest)
        msg = f"5.{step} {key(c)} {r[LB]:.3f}s teleports={r['teleports']} unfinished={r['unfinished']}"
        print(msg, flush=True)
        with (BASE / 'progress.log').open('a', encoding='utf-8') as f:
            print(time.strftime('%Y-%m-%dT%H:%M:%S%z'), msg, file=f)
        if once:
            break


def audit(step):
    p, digest = frozen_plan(step)
    rows = [r for c in p['new'] if (r := completed(step, c, digest)) is not None]
    for entry in p['reused']:
        path, r = old_result(entry['case'], step)
        need(sha(path / 'result.json') == entry['result_sha'] and r['tripinfo_sha'] == entry['trip_sha'],
             f'Reused artifacts changed: {path}')
        rows.append(r)
    n = len(rows) - len(p['reused'])
    print(f"AUDIT 5.{step}: {n}/{len(p['new'])} new, {len(p['reused'])} reused", flush=True)
    return rows, n == len(p['new']), digest


def grouped(rows, axis):
    import numpy as np

    groups = defaultdict(list)
    for r in rows:
        groups[(r[axis], r['method'])].append(r)
    out = []
    for (level, method), a in sorted(groups.items()):
        times = [r[LB] for r in a]
        out.append({axis: level, 'method': method, 'runs': len(a), 'mean_T_LB_s': mean(times),
                    'sd_T_LB_s': stdev(times), 'median_T_LB_s': median(times),
                    'iqr_T_LB_s': float(np.percentile(times, 75) - np.percentile(times, 25)),
                    'min_T_LB_s': min(times), 'max_T_LB_s': max(times),
                    'eligible_pct': 100 * mean(r['eligible'] for r in a),
                    'completion_pct': mean(r['cohort_completion_pct'] for r in a),
                    'all_completion_pct': mean(r['all_completion_pct'] for r in a),
                    'teleports_per_run': mean(r['teleports'] for r in a),
                    'queue': mean(r['mean_normalized_queue'] for r in a),
                    'arrived_3600': mean(r['arrived_3600'] for r in a)})
    return out


def paired(rows):
    import numpy as np

    fields = (LB, 'teleports', 'cohort_completion_pct', 'mean_normalized_queue')
    samples = np.random.default_rng(20261207).integers(0, 20, size=(20000, 20))
    lookup = {(r['footprint'], r['method'], r['seed'], r['demand']): r for r in rows}
    pairs, stats = [], []
    for n in (3, 7):
        deltas = []
        for d in statistics.DEMANDS:
            pair = {'footprint': n, 'demand': d}
            for f in fields:
                pair[f'delta_{f}'] = mean(lookup[n, 'PPO-QN', s, d][f] - lookup[n, 'PPO-Q', s, d][f]
                                          for s in SEEDS)
            deltas.append(pair[f'delta_{LB}'])
            pairs.append(pair)
        a = np.array(deltas)
        lo, hi = np.quantile(a[samples].mean(axis=1), [.025, .975])
        stats.append({'footprint': n, 'n_demands': len(a), 'delta_T_LB_s': mean(deltas),
                      'ci_low': float(lo), 'ci_high': float(hi),
                      'wins': int((a < -1e-10).sum()), 'ties': int((abs(a) <= 1e-10).sum()),
                      'losses': int((a > 1e-10).sum()), 'p_sign': statistics.sign_test(a)})
    for row, adj in zip(stats, statistics.holm([r['p_sign'] for r in stats])):
        row['p_holm'] = adj
    return pairs, stats


def summary(step):
    rows, ready, digest = audit(step)
    need(ready, 'Summary requires the complete frozen grid')
    dest = folder(step) / 'summary'
    if dest.exists():
        old = read(dest / 'summary.json')
        need(old['plan_sha'] == digest and all(sha(dest / k) == v for k, v in old['outputs'].items()),
             'Summary integrity mismatch')
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    d = stage(folder(step), 'summary')
    csvwrite(d / 'all_runs.csv', rows)
    stats = []
    if step == 39:
        groups = grouped(rows, 'footprint')
        pairs, stats = paired(rows)
        csvwrite(d / 'neighbor_summary.csv', groups)
        csvwrite(d / 'paired_statistics.csv', stats)
        csvwrite(d / 'paired_differences.csv', pairs)
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for i, r in enumerate(stats):
            ax.hlines(i, r['ci_low'], r['ci_high'])
            ax.scatter(r['delta_T_LB_s'], i)
        ax.axvline(0, color='gray', ls='--')
        ax.set_yticks([0, 1], ['3 объекта', '7 объектов'])
        ax.set_xlabel('Разность PPO-QN − PPO-Q, с (95% ДИ)')
        plots = [(fig, 'neighbor_ablation_RU')]
    else:
        groups = grouped(rows, 'scale')
        csvwrite(d / 'density_summary_5methods.csv', groups)
        plots = []
        for metric, label, name in (
            ('mean_T_LB_s', 'Нижняя оценка времени, с', 'density_time_5methods_RU'),
            ('completion_pct', 'Завершенные поездки когорты, %', 'density_completion_RU'),
            ('eligible_pct', 'Допустимые запуски, %', 'density_reliability_RU'),
        ):
            fig, ax = plt.subplots(figsize=(8, 4))
            for method in sorted({r['method'] for r in groups}):
                g = [r for r in groups if r['method'] == method]
                ax.plot([328 * r['scale'] for r in g], [r[metric] for r in g], marker='o', label=method)
            ax.set_xlabel('Плановое число автомобилей')
            ax.set_ylabel(label)
            ax.legend()
            plots.append((fig, name))
    for fig, name in plots:
        fig.tight_layout()
        for ext in ('png', 'svg'):
            fig.savefig(d / f'{name}.{ext}', dpi=300)
        plt.close(fig)
    write(d / 'summary.json', {'status': 'COMPLETE', 'plan_sha': digest, 'runs': len(rows),
         'new': EXPECTED[step], 'reused': HISTORICAL[step], 'groups': groups, 'statistics': stats,
         'outputs': {p.name: sha(p) for p in d.iterdir()}})
    d.rename(dest)


def cli(step):
    parser = argparse.ArgumentParser(description=NAMES[step])
    ops = parser.add_mutually_exclusive_group(required=True)
    for flag in ('self-test', 'smoke', 'freeze', 'run-next', 'run-all', 'audit', 'summary'):
        ops.add_argument('--' + flag, dest='operation', action='store_const', const=flag)
    action = parser.parse_args().operation
    if action in ('run-next', 'run-all'):
        run(step, once=action == 'run-next')
    else:
        {'self-test': self_test, 'smoke': smoke, 'freeze': freeze, 'audit': audit, 'summary': summary}[action](step)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--child', type=Path, required=True)
    args = parser.parse_args()
    cfg = read(args.child / 'config.json')
    c = cfg['case']
    evaluate(c, route(c['demand'], c['scale']), args.child, cfg['plan_sha'])


