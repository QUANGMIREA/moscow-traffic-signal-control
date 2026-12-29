"""Step 5.42: masked PPO reward development with a two-stage frozen grid."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import math
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import teacher_revision_common as common
import teacher_revision_reward as reward
import teacher_revision_reward_selection as selection
import generate_demand_splits as gen
import v2_maskable_experiment as original

legacy = common.sensitivity
OUT = common.folder(42)
INITIAL = (*selection.SIGNED, *selection.ABS, *selection.SP)
SEEDS, DEMANDS = common.SEEDS, selection.DEMANDS
need, sha, read, write, csvwrite = common.need, common.sha, common.read, common.write, common.csvwrite
COMPONENTS = ('mean_queue_component', 'mean_signed_pressure', 'mean_absolute_pressure', 'mean_spillback_proxy')


def progress(message):
    print(message, flush=True)
    with (common.BASE / 'progress.log').open('a', encoding='utf-8') as file:
        print(time.strftime('%Y-%m-%dT%H:%M:%S%z'), '5.42', message, file=file)


def historical_checkpoint(candidate, seed):
    if candidate.beta in (0., .1):
        method = 'PPO-QN' if candidate.beta == 0. else 'PPO-QPN'
        return common.verified_v2_model(method, seed)
    return legacy.model_path(candidate.beta, seed)


def model_path(candidate, seed):
    if candidate.family == 'signed':
        return historical_checkpoint(candidate, seed)
    return OUT / 'models' / f'{candidate.id}_s{seed}' / 'artifact' / 'model.zip'


def run_id(candidate, seed, demand):
    return f'{candidate.id}_s{seed}_d{demand}'


def route_path(demand):
    need(demand in DEMANDS, '5.42 accepts development seeds only')
    return OUT / 'inputs' / 'routes' / f'dev_{demand}.rou.xml'


def plan_inputs():
    from multi_tls_parallel_env import NETWORK, ADDITIONAL, PRESSURE_MOVEMENT_CSV

    historic_plan = legacy.verify()
    paths = {Path(__file__), Path(reward.__file__), Path(selection.__file__), Path(legacy.__file__),
             Path(gen.__file__), gen.SOURCE, NETWORK, ADDITIONAL, PRESSURE_MOVEMENT_CSV}
    paths.update(route.path for route in original.train_routes())
    for c, seed in product(selection.SIGNED, SEEDS):
        if c.beta not in (0., .1):
            need(legacy.check_model(c.beta, seed, historic_plan), f'Missing signed model {c.id}/{seed}')
        paths.add(historical_checkpoint(c, seed))
    return {p.relative_to(common.ROOT).as_posix(): sha(p) for p in sorted(paths)}


def freeze():
    path = OUT / 'plan.json'
    inputs = OUT / 'inputs'
    if not path.exists():
        need((OUT / 'smoke.json').is_file(), 'Complete SUMO smoke before freeze')
        provenance = plan_inputs()
        if not inputs.exists():
            stage = common.stage(OUT, 'freeze')
            routes = stage / 'routes'
            routes.mkdir()
            attrs, definitions, strata, population, _ = gen.load_templates()
            need(population == 328, 'Unexpected template size')
            hashes = {}
            fingerprints = set()
            for demand in DEMANDS:
                xml, _ = gen.create_one('revisiondev', demand, attrs, definitions, strata)
                vehicles = xml.findall('vehicle')
                for i, vehicle in enumerate(vehicles):
                    vehicle.set('id', f'veh{i:05d}')
                fingerprint = sha256(ET.tostring(xml)).hexdigest()
                need(fingerprint not in fingerprints, 'Duplicate development traffic schedule')
                fingerprints.add(fingerprint)
                for i, vehicle in enumerate(vehicles):
                    vehicle.set('id', f'revisiondev_{demand}_veh{i:05d}')
                xml_path = routes / route_path(demand).name
                ET.ElementTree(xml).write(xml_path, encoding='utf-8', xml_declaration=True)
                route = legacy.expand(xml_path, 4)
                need(len(route['scheduled']) == 1312 and len(route['cohort']) == 1200, 'Dev grid route count')
                hashes[str(demand)] = route['sha256']
            need(not set(DEMANDS).intersection((*common.statistics.DEMANDS, *legacy.TEST, *range(51001, 51009),
                                               *range(62001, 62004), *range(95001, 95021))),
                 'Seed overlap')
            write(stage / 'reward_candidates_frozen.json', {
                'step': 42, 'development_only': True, 'candidates': [asdict(c) for c in INITIAL],
                'demand_seeds': list(DEMANDS), 'training_seeds': list(SEEDS), 'eval_seed': 2028,
                'scale': 4, 'training_steps_per_model': 57600, 'expected_models_new': 30,
                'expected_eval_stage1': 550, 'expected_eval_total': 600,
                'selection_rule': selection.RULE, 'combo': 'freeze after complete first grid',
                'route_hashes': hashes, 'input_hashes': provenance, 'reused': [],
            })
            stage.rename(inputs)
        pending = common.stage(OUT, 'plan') / 'plan.json'
        shutil.copyfile(inputs / 'reward_candidates_frozen.json', pending)
        pending.rename(path)
    plan = read(path)
    need(sha(path) == sha(inputs / 'reward_candidates_frozen.json'), 'Plan drift')
    for p, digest in plan['input_hashes'].items():
        need(sha(common.ROOT / p) == digest, f'Frozen development input drift {p}')
    for demand in DEMANDS:
        need(sha(route_path(demand)) == plan['route_hashes'][str(demand)], f'Development route drift {demand}')
    return sha(path)


class ComponentLog:
    def __init__(self, candidate):
        self.candidate = candidate
        self.rows = []
        self.sums = {}
        self.count = 0

    def observe(self, infos, rewards, complete):
        for agent, info in infos.items():
            terms = [info[name] for name in COMPONENTS]
            pressure = terms[1] if self.candidate.family == 'signed' else terms[2]
            expected = -(terms[0] + self.candidate.beta * pressure + self.candidate.spillback_weight * terms[3])
            need(math.isclose(expected, rewards[agent], abs_tol=1e-10) and terms[2] + 1e-12 >= terms[1],
                 'Reward component accounting drift')
            row = self.sums.setdefault(agent, [0.] * 5)
            for i, value in enumerate((*terms, rewards[agent])):
                row[i] += value
        self.count += 1
        if complete:
            self.flush(True)

    def flush(self, complete):
        if not self.count:
            return
        episode = len(self.rows) // 3
        for agent, totals in sorted(self.sums.items()):
            self.rows.append({'episode': episode, 'agent': agent, 'decisions': self.count, 'complete': complete,
                              **{name: total / self.count
                                 for name, total in zip((*COMPONENTS, 'reward'), totals, strict=True)}})
        self.sums.clear()
        self.count = 0


def install_env(candidate, collector):
    class ObservedEnv(reward.RevisionRewardEnv):
        def step(self, actions):
            result = super().step(actions)
            collector.observe(result[4], result[1], all(result[3].values()))
            return result

    def make(path, scale, horizon, trip=None, beta=0.):
        return ObservedEnv(beta=candidate.beta, spillback_weight=candidate.spillback_weight,
                           absolute_pressure=candidate.family != 'signed', route_file=path,
                           tripinfo_output=trip, episode_seconds=horizon, decision_interval=5,
                           demand_scale=float(scale), min_green=10, max_green=30,
                           include_neighbor_obs=True, enforce_action_masks=True)

    legacy.make_env = make


def child(directory):
    cfg = read(directory / 'config.json')
    c = selection.Candidate(**cfg['candidate'])
    seed = cfg['seed']
    collector = ComponentLog(c)
    install_env(c, collector)
    if cfg['action'] == 'train':
        legacy.staging = lambda _: directory / 'legacy_stage'
        legacy.model_dir = lambda *_: directory / 'artifact'
        (directory / 'legacy_stage').mkdir()
        legacy.train(c.beta, seed, cfg['plan_sha'])
    elif cfg['action'] == 'smoke':
        legacy.train(c.beta, seed, None, smoke_dir=directory)
    else:
        demand = cfg['demand']
        path = model_path(c, seed)
        need(sha(path) == cfg['model_sha'], 'Model drift in evaluator')
        route = legacy.expand(route_path(demand), 4)
        need(route['sha256'] == cfg['route_sha'], 'Route drift in evaluator')
        case = {'study': 'reward_dev', 'method': 'PPO-QN', 'beta': c.beta,
                'scale': 4, 'seed': seed, 'demand': demand}
        work = directory / 'evaluation'
        work.mkdir()
        legacy.evaluate(case, route, cfg['plan_sha'], smoke_dir=work, override_model=path)
    collector.flush(False)
    csvwrite(directory / 'components.csv', collector.rows)
    if cfg['action'] == 'eval':
        data = read(directory / 'evaluation/result.json')
        write(directory / 'result.json', {**data, 'candidate': c.id, 'family': c.family,
              'spillback_weight': c.spillback_weight, 'components_sha': sha(directory / 'components.csv')})
    elif cfg['action'] == 'train':
        write(directory / 'training_integrity.json', {**cfg, 'components_sha': sha(directory / 'components.csv'),
              'metadata_sha': sha(directory / 'artifact/metadata.json')})


def attempt(name, cfg, target=None):
    if target is not None and target.exists():
        return target
    for _ in range(2):
        need(shutil.disk_usage(OUT).free > 2 * 1024**3, 'Less than 2 GiB free')
        stage = common.stage(OUT, name)
        write(stage / 'config.json', cfg)
        start = time.perf_counter()
        with (stage / 'stdout.log').open('wb') as stdout, (stage / 'stderr.log').open('wb') as stderr:
            code = subprocess.call([sys.executable, '-u', __file__, '--child', str(stage)],
                                   cwd=common.ROOT, stdout=stdout, stderr=stderr)
        write(stage / 'attempt.json', {'exit_code': code, 'wall_seconds': time.perf_counter() - start})
        if code == 0:
            if target is not None:
                target.parent.mkdir(exist_ok=True)
                stage.rename(target)
                return target
            return stage
        need('FatalTraCIError' in (stage / 'stderr.log').read_text(errors='replace'), f'5.42 failed. See {stage}')
    raise RuntimeError(f'5.42 repeated SUMO connection failure. See {stage}')


def smoke():
    if (OUT / 'smoke.json').exists():
        return
    reward.smoke()
    candidate = selection.Candidate('ABS-SP', .1, .3)
    stage = attempt('smoke_PPO_reward', {'action': 'smoke', 'candidate': asdict(candidate), 'seed': SEEDS[0]})
    need((stage / 'model.zip').stat().st_size > 0, 'PPO smoke checkpoint missing')
    write(OUT / 'smoke.json', {'pass': True, 'plan_cases': 0, 'training_transitions': 768,
          'stage': stage.relative_to(OUT).as_posix(), 'model_sha': sha(stage / 'model.zip')})
    progress('PASS SUMO and 768-transition masked PPO smoke')


def check_model(c, seed, plan):
    path = model_path(c, seed)
    if c.family != 'signed':
        directory = path.parent.parent
        data = read(directory / 'training_integrity.json')
        need(data['candidate'] == asdict(c) and data['seed'] == seed and data['plan_sha'] == plan
             and data['components_sha'] == sha(directory / 'components.csv')
             and data['metadata_sha'] == sha(path.parent / 'metadata.json'), f'Training provenance drift {path}')
        need(legacy.check_model(c.beta, seed, plan, path.parent), f'Training model missing {path}')
    return sha(path)


def check_run(c, seed, demand, plan, model_sha, route):
    folder = OUT / 'completed' / run_id(c, seed, demand)
    result = read(folder / 'result.json')
    trip = folder / 'evaluation/tripinfo.xml'
    need((result['candidate'], result['seed'], result['demand'], result['scale']) == (c.id, seed, demand, 4)
         and result['plan_sha'] == plan and result['model_sha'] == model_sha
         and result['route_sha'] == route['sha256'] and result['tripinfo_sha'] == sha(trip)
         and result['components_sha'] == sha(folder / 'components.csv'), f'Dev eval drift {folder}')
    counts = {k: result[k] for k in ('departed', 'arrived', 'teleports', 'remaining')}
    for k, v in legacy.metrics(common.external.parse_tripinfo(trip), route, counts).items():
        need(math.isclose(v, result[k], rel_tol=0, abs_tol=1e-8) if isinstance(v, float)
             else v == result[k], f'Dev metric drift {k} {folder}')
    return result


def grid(candidates, plan, *, produce):
    routes = {d: legacy.expand(route_path(d), 4) for d in DEMANDS}
    models, rows = {}, []
    ordered = sorted(candidates, key=lambda c: c.family == 'signed')
    for c, seed in product(ordered, SEEDS):
        if c.family != 'signed' and produce:
            target = model_path(c, seed).parent.parent
            if not target.exists():
                progress(f'training {c.id} seed={seed}')
                attempt(target.name, {'candidate': asdict(c), 'seed': seed, 'action': 'train',
                                      'plan_sha': plan}, target)
                progress(f'trained {c.id} seed={seed}')
        if not model_path(c, seed).is_file() and not produce:
            continue
        model_sha = check_model(c, seed, plan)
        models[f'{c.id}_s{seed}'] = model_sha
        for demand, route in routes.items():
            name = run_id(c, seed, demand)
            target = OUT / 'completed' / name
            if not target.exists():
                if not produce:
                    continue
                attempt(name, {'candidate': asdict(c), 'seed': seed, 'action': 'eval',
                               'plan_sha': plan, 'demand': demand, 'model_sha': model_sha,
                               'route_sha': route['sha256']}, target)
                progress(f'evaluated {name}')
            rows.append(check_run(c, seed, demand, plan, model_sha, route))
    return rows, models


def combo_phase(plan, rows, models, *, produce):
    combo, decisions = selection.choose_combo(rows)
    record = {'parent_plan_sha': plan, 'candidate': asdict(combo), 'scores': decisions,
              'first_grid_model_hashes': models,
              'first_grid_results': {run_id(selection.Candidate(r['family'], r['beta'], r['spillback_weight']),
                                           r['seed'], r['demand']):
                                     sha(OUT / 'completed' / f"{r['candidate']}_s{r['seed']}_d{r['demand']}"
                                         / 'result.json') for r in rows}}
    path = OUT / 'combo_frozen.json'
    if produce and not path.exists():
        stage = common.stage(OUT, 'combo_freeze') / 'combo_frozen.json'
        write(stage, record)
        stage.rename(path)
    if not path.exists():
        return None, None
    need(read(path) == record, 'Frozen combo selection drift')
    return combo, sha(path)


def summarize(rows, models, combo, plan):
    import csv

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    need(len(rows) == 600 and len(models) == 60, 'Incomplete reward grid')
    selected, decisions = selection.choose_modified(rows, combo)
    dest = OUT / 'summary'
    if dest.exists():
        data = read(dest / 'summary.json')
        need(data['plan_sha'] == plan and all(sha(dest / n) == h for n, h in data['outputs'].items()),
             'Reward summary drift')
        return
    scratch = common.stage(OUT, 'summary')
    csvwrite(scratch / 'all_runs.csv', rows)
    parts, groups, contrasts = [], [], []
    indexed = selection.index(rows, (*INITIAL, combo))
    comparisons = [(c, next(b for b in selection.SIGNED if b.beta == c.beta)) for c in selection.ABS]
    comparisons += [(c, selection.SIGNED[0]) for c in selection.SP]
    comparisons += [(combo, next(c for c in selection.ABS if c.beta == combo.beta)),
                    (combo, next(c for c in selection.SP if c.spillback_weight == combo.spillback_weight))]
    for a, b in comparisons:
        paired = [(indexed[a.id, d, s], indexed[b.id, d, s]) for d, s in product(DEMANDS, SEEDS)]
        contrasts.append({'вариант': a.id, 'база': b.id, 'парных_запусков': len(paired),
                          'разность_T_LB_с': mean(x[common.LB] - y[common.LB] for x, y in paired),
                          'разность_завершения_пп': mean(x['cohort_completion_pct'] - y['cohort_completion_pct']
                                                       for x, y in paired),
                          'разность_телепортаций': mean(x['teleports'] - y['teleports'] for x, y in paired)})
    for r in rows:
        path = OUT / 'completed' / f"{r['candidate']}_s{r['seed']}_d{r['demand']}" / 'components.csv'
        with path.open(encoding='utf-8-sig', newline='') as f:
            entries = list(csv.DictReader(f))
        need(len(entries) == 3 and all(int(e['decisions']) == 840 for e in entries), 'Incomplete reward trace')
        parts.extend({'вариант': r['candidate'], 'seed_обучения': r['seed'], 'seed_спроса': r['demand'],
                      'агент': e['agent'], 'решений': int(e['decisions']), 'очередь': float(e[COMPONENTS[0]]),
                      'знаковое_давление': float(e[COMPONENTS[1]]), 'абсолютное_давление': float(e[COMPONENTS[2]]),
                      'прокси_переполнения': float(e[COMPONENTS[3]]), 'награда': float(e['reward'])}
                     for e in entries)
    for c in (*INITIAL, combo):
        group = [r for r in rows if r['candidate'] == c.id]
        p = [r for r in parts if r['вариант'] == c.id]
        groups.append({'вариант': c.id, 'запусков': len(group), 'среднее_T_LB_с': mean(r[common.LB] for r in group),
                       'стандартное_отклонение_с': stdev(r[common.LB] for r in group),
                       'завершение_проц': mean(r['cohort_completion_pct'] for r in group),
                       'телепортаций_на_запуск': mean(r['teleports'] for r in group),
                       'давление_знаковое': mean(r['знаковое_давление'] for r in p),
                       'давление_абсолютное': mean(r['абсолютное_давление'] for r in p)})
    csvwrite(scratch / 'reward_components.csv', parts)
    csvwrite(scratch / 'reward_dev_summary.csv', groups)
    csvwrite(scratch / 'paired_reward_dev.csv', contrasts)
    shutil.copyfile(OUT / 'inputs/reward_candidates_frozen.json', scratch / 'reward_candidates_frozen.json')
    write(scratch / 'reward_selection.json', {**decisions, 'selected': asdict(selected), 'all_model_hashes': models,
          'source_plan': plan, 'combo_plan': sha(OUT / 'combo_frozen.json')})
    for name in ('reward_comparison', 'cancellation_analysis'):
        fig, ax = plt.subplots(figsize=(11, 5))
        x = range(len(groups))
        if name == 'reward_comparison':
            ax.errorbar(x, [g['среднее_T_LB_с'] for g in groups],
                        yerr=[g['стандартное_отклонение_с'] for g in groups], fmt='o', capsize=3)
            ax.set_ylabel('Нижняя граница времени поездки, с (среднее ± SD)')
        else:
            ax.plot(x, [g['давление_знаковое'] for g in groups], 'o-', label='Знаковое давление')
            ax.plot(x, [g['давление_абсолютное'] for g in groups], 'o-', label='Абсолютное давление')
            ax.set_ylabel('Среднее нормированное давление')
            ax.legend()
        ax.set_xticks(x, [g['вариант'] for g in groups], rotation=30, ha='right')
        ax.set_xlabel('Конфигурация награды')
        fig.tight_layout()
        for ext in ('svg', 'png'):
            fig.savefig(scratch / f'{name}_RU.{ext}', dpi=300)
        plt.close(fig)
    write(scratch / 'summary.json', {'статус': 'COMPLETE', 'новых_оценок': 600, 'новых_моделей': 30,
          'архивных_моделей': 30, 'plan_sha': plan, 'outputs': {p.name: sha(p) for p in scratch.iterdir()}})
    scratch.rename(dest)


def self_test():
    reward.self_test()
    selection.self_test()
    new_variants = (*selection.ABS, *selection.SP, selection.Candidate('ABS-SP', .1, .1))
    need(len(new_variants) * len(SEEDS) == 30, 'Invalid training grid')


def process(*, produce, publish):
    plan = freeze()
    rows, models = grid(INITIAL, plan, produce=produce)
    if len(rows) == 550:
        combo, combo_plan = combo_phase(plan, rows, models, produce=produce)
        if combo is not None:
            extra_rows, extra_models = grid((combo,), combo_plan, produce=produce)
            rows.extend(extra_rows)
            models.update(extra_models)
            if publish and len(rows) == 600:
                summarize(rows, models, combo, plan)
    progress(f'AUDIT {len(rows)}/600 dev evals, {len(models)}/60 policies')


def execute():
    self_test()
    smoke()
    process(produce=True, publish=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_mutually_exclusive_group(required=True)
    ops.add_argument('--child', type=Path)
    for action in ('self-test', 'smoke', 'freeze', 'audit', 'summary', 'run-all'):
        ops.add_argument('--' + action, dest='action', action='store_const', const=action)
    args = parser.parse_args()
    if args.child:
        child(args.child)
    elif args.action == 'self-test':
        self_test()
    elif args.action == 'smoke':
        smoke()
    elif args.action == 'freeze':
        print(freeze(), flush=True)
    elif args.action == 'run-all':
        from run_revision_539_546 import main as master

        sys.argv[1:] = ['--step', '5.42']
        master()
    else:
        need((OUT / 'plan.json').is_file(), 'Step plan is not frozen')
        process(produce=False, publish=args.action == 'summary')


if __name__ == '__main__':
    main()
