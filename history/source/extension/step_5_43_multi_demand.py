"""Step 5.43: balanced multi-demand training and development-only factorial analysis."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev
import time

import numpy as np

import teacher_revision_later as core
import teacher_revision_reward_selection as rewards
import teacher_revision_reward as env_reward
import step_5_42_reward_optimization as prior
import v2_maskable_experiment as original

STEP = 43
OUT = core.folder(STEP)
ARMS = ('A', 'B', 'C', 'D')
TRAIN_SCALES = (2, 4, 6)
SEEDS, DEMANDS = core.SEEDS, core.DEMANDS
need, read, sha = core.need, core.read, core.sha


def schedule(seed):
    routes = original.train_routes()
    cells = tuple(product(routes, TRAIN_SCALES))
    rng = np.random.default_rng(np.random.SeedSequence([20261208, seed]))
    order = [cells[i] for _ in range(2) for i in rng.permutation(len(cells))]
    return [{'episode': ep, 'demand_seed': route.seed, 'scale': scale, 'route': core.rel(route.path),
             'route_sha256': route.digest, 'sumo_seed': 100000 * seed + ep + 1,
             'planned_transitions': min(2160, max(0, 57600 - 2160 * ep))}
            for ep, (route, scale) in enumerate(order[:27])]


def selected():
    summary = core.require_summary(42)
    chooser = summary.parent / 'reward_selection.json'
    data = read(chooser)
    need(data['development_only'], 'Missing dev-only selection provenance')
    return rewards.Candidate(**data['selected']), data, chooser


def arm_path(arm, seed, candidate):
    if arm in ('A', 'B'):
        return prior.model_path(rewards.SIGNED[0] if arm == 'A' else candidate, seed)
    return OUT / 'models' / f'{arm}_seed{seed}' / 'artifact' / 'model.zip'


def archived_eval(arm, seed, demand, candidate, chooser):
    reward = rewards.SIGNED[0] if arm == 'A' else candidate
    path = prior.OUT / 'completed' / prior.run_id(reward, seed, demand)
    digest = chooser['combo_plan'] if reward.family == 'ABS-SP' else chooser['source_plan']
    route = core.route(str(prior.route_path(demand)), 4)
    model = arm_path(arm, seed, candidate)
    data = prior.check_run(reward, seed, demand, digest, sha(model), route)
    return path, data


def freeze(candidate, chooser, selection_path):
    path = OUT / 'plan.json'
    if path.exists():
        return core.check_plan(STEP)
    reused = []
    for arm, seed, demand in product(('A', 'B'), SEEDS, DEMANDS):
        p, row = archived_eval(arm, seed, demand, candidate, chooser)
        reused.append({'arm': arm, 'seed': seed, 'demand': demand, 'source': core.rel(p),
                       'result_sha': sha(p / 'result.json'), 'trip_sha': row['tripinfo_sha'],
                       'model_sha': row['model_sha']})
    routes = original.train_routes()
    refs = core.source_inputs(__file__, selection_path, core.require_summary(42), Path(prior.__file__),
                              Path(env_reward.__file__), Path(original.__file__),
                              *(r.path for r in routes), *(prior.route_path(d) for d in DEMANDS),
                              *(arm_path(a, s, candidate) for a, s in product(('A', 'B'), SEEDS)))
    for arm, seed in product(('A', 'B'), SEEDS):
        r = rewards.SIGNED[0] if arm == 'A' else candidate
        need(sha(arm_path(arm, seed, candidate)) == chooser['all_model_hashes'][f'{r.id}_s{seed}'],
             'Incompatible historical model')
    train_sets = [{'demand_seed': r.seed, 'scale': x, 'source': core.rel(r.path), 'sha256': r.digest,
                   'planned_vehicles': 328*x, 'cohort': 300*x} for r, x in product(routes, TRAIN_SCALES)]
    need(all(len(core.route(str(core.ROOT / r['source']), r['scale'])['scheduled']) == r['planned_vehicles']
             for r in train_sets), 'Training route universe mismatch')
    return core.new_plan(STEP, {'step': STEP, 'design': 'development only, paired 2x2',
                         'candidate': asdict(candidate), 'schedules': {str(s): schedule(s) for s in SEEDS},
                         'route_sets': train_sets, 'expected_models': 10, 'expected_new_evals': 900,
                         'reused': reused, 'inputs': core.hashes(refs)})


def train(directory, cfg):
    c = rewards.Candidate(**cfg['reward'])
    rows = cfg['schedule']
    smoke = cfg['action'] == 'train_smoke'
    collector = prior.ComponentLog(c)
    prior.install_env(c, collector)

    class Scheduled:
        def __init__(self, _routes, _seed):
            self.index = 0

        def next(self):
            row = rows[self.index]
            self.index += 1
            return row

    class Cycling:
        def setup(self, scheduler):
            self.schedule = scheduler
            self.events = []

        def reset(self):
            row = self.schedule.next()
            self.parallel_env.route_file = core.ROOT / row['route']
            self.parallel_env.demand_scale = float(row['scale'])
            super().seed(row['sumo_seed'])
            obs = super().reset()
            self.events.append(dict(row))
            return obs

    original.RouteSchedule = Scheduled
    original.CyclingVecEnvMixin = Cycling
    core.legacy.staging = lambda _: directory / 'legacy_stage'
    core.legacy.model_dir = lambda *_: directory / 'artifact'
    if smoke:
        core.legacy.train(c.beta, cfg['seed'], None, smoke_dir=directory)
        return
    (directory / 'legacy_stage').mkdir()
    core.legacy.train(c.beta, cfg['seed'], cfg['plan_sha'])
    artifact = directory / 'artifact'
    meta = read(artifact / 'metadata.json')
    need(meta['route_events'] == rows, 'C/D route schedule drift')
    episodes = core.csv_read(artifact / 'training.csv')
    last = 0
    exposure = []
    for r, row in zip(episodes, rows, strict=True):
        cumulative = int(r['agent_transitions'])
        need(cumulative - last == row['planned_transitions'], 'Exposure mismatch')
        exposure.append({**row, 'actual_transitions': cumulative - last})
        last = cumulative
    collector.flush(False)
    core.csv_write(directory / 'components.csv', collector.rows)
    core.csv_write(directory / 'exposure.csv', exposure)
    core.write(directory / 'training_integrity.json', {**cfg,
               'metadata_sha': sha(artifact / 'metadata.json'), 'components_sha': sha(directory / 'components.csv'),
               'exposure_sha': sha(directory / 'exposure.csv')})


def train_models(plan, digest, candidate, produce):
    valid = {}
    for arm, seed in product(ARMS, SEEDS):
        path = arm_path(arm, seed, candidate)
        if arm in ('C', 'D'):
            target = path.parent.parent
            config = {'arm': arm, 'seed': seed, 'reward': asdict(rewards.SIGNED[0] if arm == 'C' else candidate),
                      'schedule': plan['schedules'][str(seed)], 'plan_sha': digest}
            if not target.exists():
                if not produce:
                    continue
                core.message(STEP, f'training {arm} seed={seed}')
                core.execute_case(STEP, __file__, 'train', target.name, config, target)
            meta = read(target / 'training_integrity.json')
            need(all(meta[k] == v for k, v in config.items())
                 and meta['metadata_sha'] == sha(path.parent / 'metadata.json')
                 and meta['exposure_sha'] == sha(target / 'exposure.csv')
                 and meta['components_sha'] == sha(target / 'components.csv')
                 and core.legacy.check_model(config['reward']['beta'], seed, digest, path.parent),
                 f'Multi-demand training provenance drift {target}')
        valid[arm, seed] = path
    return valid


def child(directory):
    cfg = read(directory / 'config.json')
    if cfg['action'] == 'eval':
        data = core.evaluate(cfg['case'], directory, cfg['plan_sha'], horizon=cfg.get('horizon', 4200))
        print(data, flush=True)
    else:
        train(directory, cfg)


def self_test():
    for seed in SEEDS:
        s = schedule(seed)
        need(len({(v['demand_seed'], v['scale']) for v in s[:18]}) == 18
             and len({(v['demand_seed'], v['scale']) for v in s[18:]}) == 9
             and sum(v['planned_transitions'] for v in s) == 57600, 'Invalid multi-demand schedule')
    need(4 * 5 * 10 * 5 - 100 == 900, 'Invalid factorial grid')
    print('PASS 5.43 balanced blocks and grid', flush=True)


def smoke(candidate):
    path = OUT / 'smoke.json'
    if path.exists():
        return
    attempts = []
    for arm, r in [('C', rewards.SIGNED[0]), ('D', candidate)]:
        attempt = core.execute_case(STEP, __file__, 'train_smoke', 'smoke_' + arm,
                                    {'arm': arm, 'reward': asdict(r), 'seed': SEEDS[0],
                                     'schedule': schedule(SEEDS[0])})
        need((attempt / 'model.zip').is_file(), 'Missing smoke model')
        attempts.append(core.rel(attempt))
    c = core.case('A', 11, DEMANDS[0], 2, prior.route_path(DEMANDS[0]), arm_path('A', 11, candidate),
                  controller='PPO-QN')
    attempt = core.execute_case(STEP, __file__, 'eval', 'smoke_shifted_eval',
                                {'case': c, 'plan_sha': None, 'horizon': 100})
    core.atomic(STEP, path, {'excluded': True, 'attempts': [*attempts, core.rel(attempt)]})


def collect(plan, digest, candidate, chooser, produce):
    policies = train_models(plan, digest, candidate, produce)
    if len(policies) < 20:
        return [], policies
    cases = [core.case(arm, seed, d, x, prior.route_path(d), policies[arm, seed], controller='PPO-QN')
             for arm, seed, d, x in product(ARMS, SEEDS, DEMANDS, core.SCALES)
             if arm not in ('A', 'B') or x != 4]
    rows = [dict(r, source='new') for r in core.run_grid(STEP, __file__, cases, digest, produce=produce)]
    for record in plan['reused']:
        arm, seed, demand = (record[k] for k in ('arm', 'seed', 'demand'))
        p, r = archived_eval(arm, seed, demand, candidate, chooser)
        need(sha(p / 'result.json') == record['result_sha'] and r['tripinfo_sha'] == record['trip_sha'],
             f'Dev archive drift {p}')
        c = core.case(arm, seed, demand, 4, prior.route_path(demand), policies[arm, seed], controller='PPO-QN')
        fields = {k: r[k] for k in (*core.legacy.metrics(
            core.common.external.parse_tripinfo(p / 'evaluation/tripinfo.xml'),
            core.route(str(prior.route_path(demand)), 4), r),
            'teleports', 'remaining', 'arrived', 'departed', 'tripinfo_sha', 'plan_sha', 'arrived_3600',
            'mean_normalized_queue')}
        rows.append({**c, **fields, 'decision_ms_per_tick': r['decision_ms_per_three_agents'],
                     'wall_seconds': read(p / 'attempt.json')['wall_seconds'], 'source': '5.42'})
    return rows, policies


def output(rows, policies, plan, candidate, dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    need(len(rows) == 1000 and len({core.key(r) for r in rows}) == 1000, 'Incomplete factorial')
    core.csv_write(dest / 'factorial_dev_runs.csv', rows)
    core.csv_write(dest / 'training_schedule.csv', (dict(seed=int(s), **r) for s, data in
                   plan['schedules'].items() for r in data))
    core.csv_write(dest / 'training_route_sets.csv', plan['route_sets'])
    exposure_rows = [dict(arm=a, seed=s, **r) for a, s in product(('C', 'D'), SEEDS)
                     for r in core.csv_read(policies[a, s].parent.parent / 'exposure.csv')]
    core.csv_write(dest / 'training_exposure.csv', exposure_rows)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['method'], r['scale'], r['demand']].append(r)
    metrics = ('lower_bound_s', 'cohort_completion_pct', 'teleports')
    summaries, effects = [], []
    for a, x in product(ARMS, core.SCALES):
        subset = [r for d in DEMANDS for r in grouped[a, x, d]]
        summaries.append({'вариант': a, 'масштаб': x, 'запусков': len(subset),
                          'T_LB_с': mean(r[core.LB] for r in subset),
                          'стандартное_отклонение_с': stdev(r[core.LB] for r in subset),
                          'завершение_проц': mean(r['cohort_completion_pct'] for r in subset),
                          'телепортаций': mean(r['teleports'] for r in subset)})
    for x, d, m in product(core.SCALES, DEMANDS, metrics):
        a,b,c,e = (mean(r[m] for r in grouped[arm, x, d]) for arm in ARMS)
        effects.append({'масштаб': x, 'спрос': d, 'метрика': m, 'эффект_награды': ((b-a)+(e-c))/2,
                        'эффект_обучения': ((c-a)+(e-b))/2, 'взаимодействие': e-c-b+a})
    core.csv_write(dest / 'factorial_dev_summary.csv', summaries)
    core.csv_write(dest / 'factorial_effects.csv', effects)
    fig, axes = plt.subplots(1, 2, figsize=(11,4))
    for arm in ARMS:
        data = [r for r in summaries if r['вариант'] == arm]
        for ax, metric in zip(axes, ('T_LB_с', 'завершение_проц')):
            ax.plot(core.SCALES, [r[metric] for r in data], 'o-', label=arm)
            ax.set_xlabel('Масштаб спроса')
    axes[0].set_ylabel('Нижняя граница времени поездки, с')
    axes[1].set_ylabel('Доля завершённых поездок, %')
    axes[1].legend()
    fig.tight_layout()
    for ext in ('svg', 'png'):
        fig.savefig(dest / f'multi_demand_dev_RU.{ext}', dpi=300)
    plt.close(fig)
    core.write(dest / 'frozen_final_candidates.json', {'development_only': True, 'reward': asdict(candidate),
               'all_arms': [{'arm': a, 'seed': s, 'model': core.rel(p), 'sha256': sha(p)}
                            for (a, s), p in sorted(policies.items())]})
    return {'новых_моделей': 10, 'новых_оценок': 900, 'архивных_оценок': 100}


def process(produce, publish):
    candidate, chooser, path = selected()
    plan, digest = freeze(candidate, chooser, path) if produce else core.check_plan(STEP)
    rows, policies = collect(plan, digest, candidate, chooser, produce)
    core.message(STEP, f'AUDIT {len(rows)}/1000 evaluations, {len(policies)}/20 models')
    if publish and len(rows) == 1000:
        core.publish_summary(STEP, digest, lambda d: output(rows, policies, plan, candidate, d))


def execute():
    self_test()
    candidate, _, _ = selected()
    smoke(candidate)
    process(True, True)


def audit(publish=False):
    process(False, publish)


if __name__ == '__main__':
    core.cli(STEP, __file__, child, self_test, execute, audit)
