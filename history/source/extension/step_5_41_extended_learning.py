"""Checkpoint logging and development evaluation of the original 5.34 baselines."""
from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path
import subprocess
import sys
from statistics import mean, stdev
import time

import teacher_revision_common as common
import step_5_33_training_logging as ppo
import step_5_34_rl_baselines as old

OUT = common.folder(41)
DEMANDS = (51007, 51008)
METHODS = (*old.METHODS, 'PPO-QN')
STEPS = ppo.CHECKPOINTS
LB = common.LB
read, write, sha, need = common.read, common.write, common.sha, common.need


def models():
    return [(method, seed) for method in old.METHODS for seed in old.SEEDS]


def grid(methods=METHODS):
    return [(method, seed, tick, demand) for method in methods for seed in old.SEEDS
            for tick in STEPS for demand in DEMANDS]


def label(method, seed):
    return f'{method}_seed{seed}'


def checkpoint(directory, method, tick):
    return directory / (f'checkpoint_{tick:05d}' + ('.npz' if method == old.METHODS[0] else '.pt'))


def current_plan():
    old_plan, ppo_plan = old.verify(), ppo.verify()
    routes = ppo.dev_routes()
    reuse, historic = [], {}
    for method, seed in models():
        need(old.check_model(method, seed, old_plan), f'Missing legacy model {method}/{seed}')
        files = [old.model_path(method, seed), old.model_dir(method, seed) / 'training.csv',
                 old.model_dir(method, seed) / 'metadata.json']
        historic.update({p.relative_to(common.ROOT).as_posix(): sha(p) for p in files})
    for _, seed, tick, demand in grid(('PPO-QN',)):
        need(ppo.check_eval(seed, tick, demand, routes[demand], ppo_plan), 'Missing PPO eval')
        directory = ppo.eval_dir(seed, tick, demand)
        path = ppo.ckpt(ppo.model_dir(seed), tick)
        reuse.append({'source': directory.relative_to(common.ROOT).as_posix(),
                      'result_sha': sha(directory / 'result.json'), 'trip_sha': sha(directory / 'tripinfo.xml'),
                      'model_sha': sha(path)})
    return {'source_sha': sha(__file__), '5.33': ppo_plan, '5.34': old_plan, 'historic': historic,
            'checkpoints': list(STEPS), 'routes': {str(d): routes[d]['sha256'] for d in DEMANDS},
            'new': [list(c) for c in grid(old.METHODS)], 'reused': reuse}


def freeze():
    path = OUT / 'plan.json'
    data = current_plan()
    if path.exists():
        need(read(path) == data, '5.41 frozen provenance drift')
    else:
        write(path, data)
    return sha(path)


def run_train(method, seed, attempt, plan, smoke=False):
    """Call the once-frozen trainer, adding only read-only snapshots after learning."""
    import numpy as np
    import torch

    original = old.model_path(method, seed)
    original_make = old.make
    new_dir = attempt / 'model'
    rows = []

    def make(kind, init_seed):
        model = original_make(kind, init_seed)
        if smoke:
            return model
        update = model.learn

        def save(tick):
            path = checkpoint(attempt, method, tick)
            model.save(path)
            rows.append({'steps': tick, 'updates': model.updates, 'sha256': sha(path)})

        save(0)

        def learn(o, m, a, r, n, nm, tick):
            loss = update(o, m, a, r, n, nm, tick)
            if 3 * tick in STEPS:
                save(3 * tick)
            return loss

        model.learn = learn
        return model

    # These process-local adapters redirect writes and never alter the historic module on disk.
    old.make = make
    old.model_dir = lambda *_: new_dir
    old.train(method, seed, plan, smoke=smoke)
    if smoke:
        return
    need([r['steps'] for r in rows] == list(STEPS), 'Checkpoint missing')
    if method == old.METHODS[0]:
        reference = original_make(method, seed)
        reference.load(original)
        candidate = original_make(method, seed)
        candidate.load(checkpoint(attempt, method, STEPS[-1]))
        match = reference.q.keys() == candidate.q.keys() and all(
            np.array_equal(reference.q[k], candidate.q[k]) for k in reference.q
        )
    else:
        ref = torch.load(original, map_location='cpu', weights_only=True)
        candidate = torch.load(checkpoint(attempt, method, STEPS[-1]), map_location='cpu', weights_only=True)
        match = ref.keys() == candidate.keys() and all(torch.equal(ref[k], candidate[k]) for k in ref)
    write(attempt / 'checkpoints.json', {'method': method, 'seed': seed, 'plan_sha': plan, 'records': rows,
          'legacy_final_parameters_equal': match, 'legacy_final_sha': sha(original),
          'training_log_sha': sha(new_dir / 'training.csv')})


def run_eval(method, seed, tick, demand, attempt, plan):
    path = checkpoint(OUT / 'models' / label(method, seed), method, tick)
    old.model_path = lambda *_: path
    old.eval_path = lambda *_: attempt / 'evaluation'
    route = ppo.dev_routes()[demand]
    old.evaluate(method, seed, demand, route, plan)
    result = old.check_eval(method, seed, demand, route, plan)
    write(attempt / 'result.json', {**result, 'steps': tick, 'origin': 'new'})


def child(action, args, attempt):
    cfg = {'action': action, 'args': list(args)}
    write(attempt / 'config.json', cfg)
    with (attempt / 'stdout.log').open('wb') as stdout, (attempt / 'stderr.log').open('wb') as stderr:
        code = subprocess.call([sys.executable, '-u', __file__, '--child', str(attempt)],
                               cwd=common.ROOT, stdout=stdout, stderr=stderr)
    write(attempt / 'attempt.json', {'exit_code': code})
    return code


def publish(action, name, args, target):
    if target.exists():
        return
    for _ in range(2):
        attempt = common.stage(OUT, name)
        code = child(action, args, attempt)
        if code == 0:
            target.parent.mkdir(parents=True, exist_ok=True)
            attempt.rename(target)
            return
        need('FatalTraCIError' in (attempt / 'stderr.log').read_text(errors='replace'),
             f'5.41 failed. See {attempt}')
    raise RuntimeError(f'5.41 repeated SUMO connection failure. See {attempt}')


def audit(plan):
    data = read(OUT / 'plan.json')
    routes = ppo.dev_routes()
    records, checkpoints = [], []
    for method, seed in models():
        directory = OUT / 'models' / label(method, seed)
        if not directory.exists():
            continue
        model = read(directory / 'checkpoints.json')
        need((model['plan_sha'], model['method'], model['seed']) == (plan, method, seed) and
             [r['steps'] for r in model['records']] == list(STEPS) and
             sha(directory / 'model/training.csv') == model['training_log_sha'], f'Model drift {directory}')
        for row in model['records']:
            need(sha(checkpoint(directory, method, row['steps'])) == row['sha256'], f'Model drift {directory}')
            checkpoints.append({'метод': method, 'seed': seed, 'совпадение_финальных_параметров':
                                model['legacy_final_parameters_equal'], **row})
    for method, seed, tick, demand in grid():
        route = routes[demand]
        if method == 'PPO-QN':
            result = ppo.check_eval(seed, tick, demand, route, data['5.33'])
            source = ppo.eval_dir(seed, tick, demand)
            pinned = next(e for e in data['reused'] if e['source'] == source.relative_to(common.ROOT).as_posix())
            need(sha(source / 'result.json') == pinned['result_sha'] and
                 result['tripinfo_sha'] == pinned['trip_sha'] and result['checkpoint_sha'] == pinned['model_sha'],
                 f'PPO provenance drift {source}')
        else:
            source = OUT / 'completed' / f'{label(method, seed)}_{tick:05d}_{demand}'
            if not source.exists():
                continue
            result = read(source / 'result.json')
            trip = source / 'evaluation/tripinfo.xml'
            path = checkpoint(OUT / 'models' / label(method, seed), method, tick)
            need((result['method'], result['seed'], result['steps'], result['demand']) == (method, seed, tick, demand)
                 and result['plan_sha'] == plan and sha(trip) == result['tripinfo_sha']
                 and sha(path) == result['model_sha'] and route['sha256'] == result['route_sha'],
                 f'Eval drift {source}')
            ext = common.external
            for k, v in ext.metrics(ext.parse_tripinfo(trip), route, {k: result[k] for k in
                                      ('departed', 'arrived', 'teleports', 'remaining')}).items():
                need(math.isclose(v, result[k], rel_tol=0, abs_tol=1e-7) if isinstance(v, float)
                     else v == result[k], f'5.41 metric drift {k} in {source}')
        records.append({'метод': method, 'seed_обучения': seed, 'переходы': tick, 'seed_спроса': demand,
                        'T_LB_с': result[LB], 'нормализованная_очередь': result['mean_normalized_queue'],
                        'доля_завершённых': result['cohort_completed'] / 1200, 'телепортации': result['teleports'],
                        'источник': source.relative_to(common.ROOT).as_posix()})
    print(f'AUDIT 5.41: {len(checkpoints)}/60 checkpoints; {len(records)-60}/120 new + 60 PPO', flush=True)
    return checkpoints, records


def summary(plan, checkpoints, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    need(len(checkpoints) == 60 and len(records) == 180, '5.41 incomplete')
    final = OUT / 'summary'
    if (final / 'summary.json').exists():
        return
    stage = common.stage(OUT, 'summary')
    common.csvwrite(stage / 'checkpoints_manifest.csv', checkpoints)
    common.csvwrite(stage / 'checkpoint_runs.csv', records)
    metrics = ('T_LB_с', 'нормализованная_очередь', 'доля_завершённых', 'телепортации')
    aggregated = []
    for method in METHODS:
        for tick in STEPS:
            for item in metrics:
                per_seed = [mean(r[item] for r in records if r['метод'] == method and
                                 r['переходы'] == tick and r['seed_обучения'] == seed) for seed in old.SEEDS]
                aggregated.append({'метод': method, 'переходы': tick, 'метрика': item,
                                   'среднее': mean(per_seed), 'стандартное_отклонение': stdev(per_seed)})
    common.csvwrite(stage / 'learning_summary.csv', aggregated)
    log_dir = stage / 'training_logs'
    log_dir.mkdir()
    training = defaultdict(list)
    for method in METHODS:
        for seed in old.SEEDS:
            source = (ppo.model_dir(seed) if method == 'PPO-QN' else
                      OUT / 'models' / label(method, seed) / 'model') / 'training.csv'
            rows = ppo.csvread(source)
            (log_dir / f'{label(method, seed)}.csv').write_bytes(source.read_bytes())
            for row in rows:
                training[method, seed].append((int(row['agent_transitions']), float(row['mean_step_reward'])))
    def plot_reward(ax):
        for method in METHODS:
            vals = [training[method, seed] for seed in old.SEEDS]
            for i, trace in enumerate(vals):
                x, y = zip(*trace)
                ax.plot(x, y, alpha=.45, color=f'C{METHODS.index(method)}', label=method if i == 0 else None)
        ax.set(xlabel='Переходы агентов', ylabel='Средняя награда за решение')
        ax.legend()
    def plot_traffic(ax):
        for method in METHODS:
            data = [r for r in aggregated if r['метод'] == method and r['метрика'] == 'T_LB_с']
            ax.errorbar(STEPS, [r['среднее'] for r in data],
                        yerr=[r['стандартное_отклонение'] for r in data], marker='o', label=method)
            for seed in old.SEEDS:
                trace = [mean(r['T_LB_с'] for r in records if r['метод'] == method and
                              r['seed_обучения'] == seed and r['переходы'] == tick) for tick in STEPS]
                ax.plot(STEPS, trace, linewidth=.5, alpha=.25, color=f'C{METHODS.index(method)}')
        ax.set(xlabel='Переходы агентов', ylabel='Нижняя граница времени поездки, с')
        ax.legend()
    for name, plots in [('reward', [plot_reward]), ('traffic', [plot_traffic]),
                        ('combined', [plot_reward, plot_traffic])]:
        fig, axes = plt.subplots(1, len(plots), squeeze=False, figsize=(7*len(plots), 4))
        for ax, plot in zip(axes[0], plots):
            plot(ax)
        fig.tight_layout()
        for ext in ('png', 'svg'):
            fig.savefig(stage / f'learning_{name}_RU.{ext}', dpi=300)
        plt.close(fig)
    write(stage / 'summary.json', {'план_sha256': plan, 'оценок_новых': 120,
          'оценок_PPO_повторное_обучение': 60, 'контрольных_точек_новых': 60,
          'примечание': 'Разработка: описательное сравнение, по два маршрута на seed обучения.'})
    stage.rename(final)


def self_test():
    old.self_test()
    need(STEPS == (0, 11520, 23040, 34560, 46080, 57600) and len(set(grid())) == 180,
         'Incorrect 5.41 checkpoint grid')
    print('PASS 5.41 grid', flush=True)


def smoke():
    if not (OUT / 'smoke.json').exists():
        attempts = []
        for method in old.METHODS:
            attempt = common.stage(OUT, f'smoke_{method}')
            need(child('train', (method, old.SEEDS[0], None, True), attempt) == 0,
                 f'5.41 smoke failed {attempt}')
            attempts.append(attempt.relative_to(OUT).as_posix())
        write(OUT / 'smoke.json', {'pass': True, 'attempts': attempts})


def log(message):
    print(message, flush=True)
    with (common.BASE / 'progress.log').open('a', encoding='utf-8') as file:
        print(time.strftime('%Y-%m-%dT%H:%M:%S%z'), message, file=file)


def run(plan, *, once=False):
    for method, seed in models():
        name = label(method, seed)
        target = OUT / 'models' / name
        if target.exists():
            continue
        publish('train', name, (method, seed, plan), target)
        log(f'5.41 saved {name}')
        if once:
            return
    for method, seed, tick, demand in grid(old.METHODS):
        name = f'{label(method, seed)}_{tick:05d}_{demand}'
        target = OUT / 'completed' / name
        if target.exists():
            continue
        publish('eval', name, (method, seed, tick, demand, plan), target)
        log(f'5.41 evaluated {name}')
        if once:
            return


def execute():
    self_test()
    smoke()
    plan = freeze()
    run(plan)
    summary(plan, *audit(plan))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_mutually_exclusive_group(required=True)
    ops.add_argument('--child', type=Path)
    for action in ('self-test', 'smoke', 'freeze', 'run-next', 'run-all', 'audit', 'summary'):
        ops.add_argument('--' + action, dest='action', action='store_const', const=action)
    args = parser.parse_args()
    if args.child:
        cfg = read(args.child / 'config.json')
        if cfg['action'] == 'train':
            run_train(*cfg['args'][:2], args.child, *cfg['args'][2:])
        else:
            need(cfg['action'] == 'eval', 'Unknown child operation')
            run_eval(*cfg['args'][:-1], args.child, cfg['args'][-1])
    elif args.action == 'self-test':
        self_test()
    elif args.action == 'smoke':
        smoke()
    elif args.action == 'freeze':
        need((OUT / 'smoke.json').is_file(), 'Run --smoke first')
        print(freeze(), flush=True)
    elif args.action in ('run-next', 'run-all', 'audit', 'summary'):
        need((OUT / 'plan.json').is_file(), 'Run --freeze first')
        plan = freeze()
        if args.action.startswith('run-'):
            run(plan, once=args.action == 'run-next')
        else:
            checked = audit(plan)
            if args.action == 'summary':
                summary(plan, *checked)


if __name__ == '__main__':
    main()
