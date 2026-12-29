"""Step 5.44: frozen FULL independent evaluation with demand-block inference."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
import math
import shutil
from statistics import mean, median, stdev
import xml.etree.ElementTree as ET

import numpy as np

import teacher_revision_later as core
import teacher_revision_reward_selection as rewards
import step_5_42_reward_optimization as reward_step
import step_5_43_multi_demand as factorial
import step_5_34_rl_baselines as old
import generate_demand_splits as gen

STEP = 44
OUT = core.folder(STEP)
DEMANDS = tuple(range(95001, 95021))
MODE = 'FULL'
BOOTSTRAP_SEED = 2026120844
BOOTSTRAP_N = 20000
PRIMARY = ('A', 'B', 'C', 'D', 'MP', 'FT', *old.METHODS)
CONTRASTS = (('D', 'A'), ('B', 'A'), ('C', 'A'), ('D', 'C'), ('D', 'B'), ('D', 'MP'), ('D', 'FT'),
             ('interaction', 'zero'), ('D', old.METHODS[0]), ('D', old.METHODS[1]))
METRICS = (core.LB, 'cohort_completion_pct', 'teleports')
need, read, sha = core.need, core.read, core.sha


def registry():
    source43 = core.require_summary(43).parent / 'frozen_final_candidates.json'
    source42 = core.require_summary(42).parent / 'reward_selection.json'
    s43, s42 = read(source43), read(source42)
    selected = rewards.Candidate(**s42['selected'])
    combo = rewards.Candidate(**read(reward_step.OUT / 'combo_frozen.json')['candidate'])
    need(s43['reward'] == asdict(selected) and s43['development_only'] and s42['development_only'],
         'Inconsistent development lock')
    policies = {(r['arm'], r['seed']): core.ROOT / r['model'] for r in s43['all_arms']}
    for row in s43['all_arms']:
        need(sha(core.ROOT / row['model']) == row['sha256'], 'Factorial checkpoint drift')
    labels = {}
    for c in (*reward_step.INITIAL, combo):
        label = 'A' if c == rewards.SIGNED[0] else 'B' if c == selected else c.id
        labels[c.id] = label
        for seed in core.SEEDS:
            path = reward_step.model_path(c, seed)
            need(sha(path) == s42['all_model_hashes'][f'{c.id}_s{seed}'], 'Reward checkpoint drift')
            key = label, seed
            if key in policies:
                need(path == policies[key], 'Nominal A/B deduplication provenance mismatch')
            policies[key] = path
    old_plan = old.verify()
    for method, seed in product(old.METHODS, core.SEEDS):
        need(old.check_model(method, seed, old_plan), f'Missing frozen checkpoint {method}/{seed}')
        policies[method, seed] = old.model_path(method, seed)
    paired = [(c.id, rewards.SIGNED[0].id) for c in rewards.SIGNED[1:]]
    paired += [(c.id, next(b.id for b in rewards.SIGNED if b.beta == c.beta)) for c in rewards.ABS]
    paired += [(c.id, rewards.SIGNED[0].id) for c in rewards.SP]
    paired += [(combo.id, next(c.id for c in rewards.ABS if c.beta == combo.beta)),
               (combo.id, next(c.id for c in rewards.SP if c.spillback_weight == combo.spillback_weight))]
    return policies, labels, paired, source42, source43


def grid_keys(reward_labels, demands):
    nominal = sorted(set(reward_labels.values()) - set(PRIMARY))
    rows = [(m, seed, d, x) for m in PRIMARY for seed in ((0,) if m in ('FT', 'MP') else core.SEEDS)
            for d, x in product(demands, core.SCALES)]
    rows += [(m, s, d, 4) for m, s, d in product(nominal, core.SEEDS, demands)]
    return rows


def case(method, seed, demand, scale, path, policies):
    controller = method if method in ('FT', 'MP', *old.METHODS) else 'PPO-QN'
    return core.case(method, seed, demand, scale, path, policies.get((method, seed)), controller=controller)


def self_test():
    labels = {str(i): str(i) for i in range(10)} | {'base': 'A', 'modified': 'B'}
    rows = grid_keys(labels, DEMANDS)
    need(len(rows) == len(set(rows)) == 4200 and len(CONTRASTS) == 10, 'FULL grid mismatch')
    need(core.common.statistics.sign_test([-1] * 20) == 2 / 2**20, 'Sign test mismatch')
    print('PASS 5.44 FULL grid and demand-block sign test', flush=True)


def pilot(policies):
    report = OUT / 'resource_pilot.json'
    d = core.DEMANDS[0]
    route = reward_step.route_path(d)
    if not (OUT / 'smoke.json').is_file():
        core.short_smoke(STEP, __file__, [case('D', 11, d, 4, route, policies),
                                       case('MP', 0, d, 4, route, policies)])
    if report.exists():
        return report
    records = []
    for m, s, x in [('FT', 0, 2), ('MP', 0, 6), ('A', 11, 4), ('D', 11, 6),
                    (old.METHODS[0], 11, 3), (old.METHODS[1], 11, 5)]:
        c = case(m, s, d, x, route, policies)
        target = OUT / 'pilot' / core.key(c)
        core.execute_case(STEP, __file__, 'eval', 'pilot_' + core.key(c),
                          {'case': c, 'plan_sha': 'dev_resource_pilot'}, target)
        core.verified_case(target, c, 'dev_resource_pilot')
        files = [p for p in target.rglob('*') if p.is_file()]
        records.append({'case': core.key(c), 'wall_seconds': read(target / 'attempt.json')['wall_seconds'],
                        'bytes': sum(f.stat().st_size for f in files), 'source': core.rel(target)})
    required = math.ceil(max(r['bytes'] for r in records) * 4200 * 1.25) + 10 * 1024**3
    free = shutil.disk_usage(OUT).free
    need(free > required, f'FULL pilot disk projection exceeds free storage ({required} vs {free} bytes)')
    core.atomic(STEP, report, {'excluded': True, 'split': 'development', 'serial': True, 'results': records,
                'mode': MODE, 'bytes_required_with_headroom': required, 'bytes_free': free,
                'estimated_serial_wall_hours': 4200 * mean(r['wall_seconds'] for r in records) / 3600})
    return report


def freeze(policies, labels, secondary, *inputs):
    path = OUT / 'plan.json'
    if path.exists():
        return core.check_plan(STEP)
    refs = core.source_inputs(__file__, Path(gen.__file__), Path(factorial.__file__),
                              Path(reward_step.__file__), gen.SOURCE, *inputs, *policies.values())
    frozen = {'step': STEP, 'design': 'independent RNG demand draws from the same synthetic distribution',
              'mode': MODE, 'cases_expected': 4200, 'demand_seeds': list(DEMANDS), 'scales': list(core.SCALES),
              'sumo_seed': 2028, 'bootstrap_seed': BOOTSTRAP_SEED, 'bootstrap_replicates': BOOTSTRAP_N,
              'guardrails': {'completion_percentage_points': -1., 'teleports_per_run': .5},
              'primary_contrast': ['D', 'A'], 'primary_family': [list(c) for c in CONTRASTS],
              'secondary_family': [list(c) for c in secondary], 'reward_method_map': labels,
              'conditional_ci': True, 'reused': [], 'inputs': core.hashes(refs)}
    return core.new_plan(STEP, frozen)


def open_routes(plan_sha):
    path = OUT / 'final_inputs'
    metadata = path / 'manifest.json'
    if not path.exists():
        used = {*range(51001, 51009), *range(62001, 62004), *core.legacy.TEST,
                *core.common.statistics.DEMANDS, *core.DEMANDS}
        need(not used.intersection(DEMANDS), 'Final seed overlaps development or archive')
        stage = core.common.stage(OUT, 'final_routes')
        attrs, definitions, strata, population, _ = gen.load_templates()
        need(population == 328, 'Unexpected source demand count')
        route_rows = {}
        for demand in DEMANDS:
            tree, _ = gen.create_one('revisionfinal', demand, attrs, definitions, strata)
            filename = f'final_{demand}.rou.xml'
            file = stage / filename
            ET.ElementTree(tree).write(file, encoding='utf-8', xml_declaration=True)
            sizes = []
            for x in core.SCALES:
                r = core.route(str(file), x)
                need(len(r['scheduled']) == 328*x and len(r['cohort']) == 300*x, 'Final universe mismatch')
                sizes.append({'scale': x, 'fleet': 328*x, 'cohort': 300*x})
            route_rows[str(demand)] = {'file': filename, 'sha256': sha(file), 'expansions': sizes}
        need(len({r['sha256'] for r in route_rows.values()}) == len(DEMANDS), 'Duplicate final route hash')
        old_hashes = {sha(reward_step.route_path(d)) for d in core.DEMANDS}
        need(not old_hashes.intersection(r['sha256'] for r in route_rows.values()), 'Final route hash overlaps dev')
        core.write(stage / 'manifest.json', {'frozen_parent_sha': plan_sha, 'routes': route_rows})
        (stage / 'final_test_manifest.sha256').write_text(
            ''.join(f"{r['sha256']}  {r['file']}\n" for r in route_rows.values()), encoding='utf-8')
        stage.rename(path)
    data = read(metadata)
    need(data['frozen_parent_sha'] == plan_sha, 'Final routes opened under different plan')
    routes = {int(d): path / r['file'] for d, r in data['routes'].items()}
    need(set(routes) == set(DEMANDS) and all(sha(routes[int(d)]) == r['sha256']
         for d, r in data['routes'].items()), 'Final route hashes changed')
    return routes


def child(directory):
    cfg = read(directory / 'config.json')
    result = core.evaluate(cfg['case'], directory, cfg['plan_sha'], horizon=cfg.get('horizon', 4200))
    print(result, flush=True)


def group_rows(rows, group_keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in group_keys)].append(r)
    result = []
    for key, items in sorted(groups.items()):
        ts = [r[core.LB] for r in items]
        result.append(dict(zip(group_keys, key, strict=True)) | {
            'запусков': len(items), 'среднее_T_LB_с': mean(ts), 'SD_с': stdev(ts), 'медиана_с': median(ts),
            'IQR_с': float(np.quantile(ts, .75) - np.quantile(ts, .25)),
            'минимум_с': min(ts), 'максимум_с': max(ts),
            'завершение_проц': mean(r['cohort_completion_pct'] for r in items),
            'телепортаций_на_запуск': mean(r['teleports'] for r in items),
            'пригодных_проц': 100 * mean(r['eligible'] for r in items)})
    return result


def inference(rows, plan):
    cells = defaultdict(list)
    exact = {}
    for r in rows:
        cells[r['method'], r['demand'], r['scale']].append(r)
        exact[r['method'], r['seed'], r['demand'], r['scale']] = r
    for (m, _, _), cases in cells.items():
        need({r['seed'] for r in cases} == set((0,) if m in ('FT','MP') else core.SEEDS), 'Incomplete block')

    def at(m, d, x, metric):
        return mean(r[metric] for r in cells[m,d,x])

    def values(a, b, d, scales, metric):
        if a == 'interaction':
            return (mean(at('D', d, x, metric) - at('C', d, x, metric) -
                         at('B', d, x, metric) + at('A', d, x, metric) for x in scales), 0.)
        return mean(at(a,d,x,metric) for x in scales), mean(at(b,d,x,metric) for x in scales)

    sampled = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(DEMANDS),
                                                           size=(BOOTSTRAP_N, len(DEMANDS)))
    stats, differences, eligible = [], [], []
    labels = plan['reward_method_map']
    for family, contrasts, scales in [('confirmatory', plan['primary_family'], core.SCALES),
                                      ('nominal_secondary', plan['secondary_family'], (4,))]:
        family_start = len(stats)
        for label_a, label_b in contrasts:
            a,b = (labels[label] for label in (label_a,label_b)) if family == 'nominal_secondary' else (label_a,label_b)
            blocks = []
            base = []
            for d in DEMANDS:
                endpoints = [values(a,b,d,scales,m) for m in METRICS]
                base.append(endpoints[0][1])
                delta, completion, tp = [x-y for x,y in endpoints]
                blocks.append((delta, completion, tp))
                differences.append({'семейство': family, 'вариант': label_a, 'база': label_b, 'спрос': d,
                                    'разность_T_LB_с': delta, 'завершение_пп': completion, 'телепортации': tp})
            delta = np.asarray([r[0] for r in blocks])
            lo,hi = np.quantile(delta[sampled].mean(axis=1), [.025,.975])
            comp,tp = (mean(r[i] for r in blocks) for i in (1,2))
            stats.append({'семейство': family, 'вариант': label_a, 'база': label_b,
                          'блоков_спроса': len(delta), 'разность_T_LB_с': float(delta.mean()),
                          'снижение_проц': -100 * float(delta.mean()) / mean(base) if mean(base) else None,
                          'ДИ95_низ_с': float(lo), 'ДИ95_верх_с': float(hi),
                          'побед': int((delta < -1e-10).sum()), 'ничьих': int((abs(delta) <= 1e-10).sum()),
                          'поражений': int((delta > 1e-10).sum()), 'p_sign': core.common.statistics.sign_test(delta),
                          'завершение_пп': comp, 'телепортации': tp,
                          'порог_выполнен': (comp >= -1. and tp <= .5) if a != 'interaction' else None,
                          'компромисс': bool(delta.mean() < 0 and (comp < 0 or tp > 0)) if a != 'interaction' else None})
            if a != 'interaction':
                for d,x,s in product(DEMANDS,scales,core.SEEDS):
                    u,v = (exact[m, 0 if m in ('FT','MP') else s, d, x] for m in (a,b))
                    if u['eligible'] and v['eligible']:
                        eligible.append({'семейство': family, 'вариант': label_a, 'база': label_b, 'спрос': d,
                                         'масштаб': x, 'seed': s, **{k: u[k]-v[k] for k in
                                          ('waiting_s_IF_ELIGIBLE','travel_s_IF_ELIGIBLE','timeloss_s_IF_ELIGIBLE')}})
        family_rows = stats[family_start:]
        for row,p in zip(family_rows,core.common.statistics.holm([r['p_sign'] for r in family_rows]), strict=True):
            row['p_Holm'] = p
    effects = []
    for d,x,m in product(DEMANDS,core.SCALES,METRICS):
        a,b,c,e = (at(arm,d,x,m) for arm in factorial.ARMS)
        effects.append({'спрос': d, 'масштаб': x, 'метрика': m, 'эффект_награды': ((b-a)+(e-c))/2,
                        'эффект_обучения': ((c-a)+(e-b))/2, 'взаимодействие': e-c-b+a})
    return stats,differences,eligible,effects


def output(rows, plan, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    need(len(rows) == len({core.key(r) for r in rows}) == 4200, 'Incomplete unique FULL grid')
    core.csv_write(target / 'all_runs.csv', rows)
    primary = group_rows([r for r in rows if r['method'] in PRIMARY], ('method','scale'))
    reward = []
    for c,m in plan['reward_method_map'].items():
        reward += group_rows([dict(r, reward=c) for r in rows if r['method'] == m and r['scale'] == 4], ('reward',))
    signed = [r for r in reward if r['reward'].startswith('signed_')]
    core.csv_write(target / 'method_by_scale.csv', primary)
    core.csv_write(target / 'reward_independent_summary.csv', reward)
    core.csv_write(target / 'beta_independent_summary.csv', signed)
    stat,diff,eligible,effects = inference(rows, plan)
    for name,data in [('paired_statistics',stat),('paired_differences',diff),('factorial_effects',effects)]:
        core.csv_write(target / f'{name}.csv', data)
    core.csv_write(target / 'common_eligible_pairs.csv', eligible,
                   ['семейство','вариант','база','спрос','масштаб','seed',
                    'waiting_s_IF_ELIGIBLE','travel_s_IF_ELIGIBLE','timeloss_s_IF_ELIGIBLE'])
    shutil.copyfile(OUT / 'final_inputs/final_test_manifest.sha256', target / 'final_test_manifest.sha256')
    fig,ax = plt.subplots(figsize=(7,4))
    ax.errorbar(range(6), [r['среднее_T_LB_с'] for r in signed], yerr=[r['SD_с'] for r in signed], fmt='o-')
    ax.set_xticks(range(6), [r['reward'].split('_')[1][1:] for r in signed])
    ax.set(xlabel='Вес знакового давления β', ylabel='Средняя нижняя граница времени поездки, с')
    figures = [('beta_independent',fig)]
    for name,metric,ylabel in [('generalization','среднее_T_LB_с','Нижняя граница времени поездки, с'),
                              ('completion','завершение_проц','Доля завершённых поездок, %')]:
        fig,ax = plt.subplots(figsize=(8,4))
        for method in PRIMARY:
            vals = [r for r in primary if r['method'] == method]
            ax.plot(core.SCALES, [r[metric] for r in vals], 'o-', label=method)
        ax.set(xlabel='Масштаб спроса', ylabel=ylabel)
        ax.legend(ncols=2)
        figures.append((name,fig))
    fig,ax = plt.subplots(figsize=(8,5))
    confirm = [r for r in stat if r['семейство']=='confirmatory']
    for i,r in enumerate(confirm):
        ax.hlines(i,r['ДИ95_низ_с'],r['ДИ95_верх_с'])
        ax.scatter(r['разность_T_LB_с'],i)
    ax.axvline(0,color='gray',ls='--')
    ax.set_yticks(range(len(confirm)),[f"{r['вариант']} − {r['база']}" for r in confirm])
    ax.set_xlabel('Парная разность, с (условный 95% ДИ)')
    figures.append(('paired_CI',fig))
    for name,fig in figures:
        fig.tight_layout()
        for ext in ('svg','png'):
            fig.savefig(target / f'{name}_RU.{ext}',dpi=300)
        plt.close(fig)
    (target / 'hyperparameter_rationale.md').write_text(
        '# Параметры, зафиксированные до теста\n\n'
        'MaskablePPO использует 256 решений на агента, 75 буферов, 10 эпох и мини-пакет 64. '
        'Буферы из 768 и 1792 переходов кратны 64. Скорость 0,0003, γ=0,99, GAE 0,95, clip 0,2 '
        'и сети 64×64 заимствованы из исходного протокола V2/V3. '
        'Сравнение сохраняет сетку дискретизации Q-learning, параметры replay и обучения DQN из 5.34 '
        'и контроллеры FT 10/10 и MP с гистерезисом 0,20 из 5.35–5.37. '
        'Final test не используется для подбора. Источники параметров описаны в замороженных скриптах 5.34–5.36.\n',
        encoding='utf-8')
    return {'mode': MODE, 'уникальных_оценок': 4200, 'блоков_спроса': 20, 'primary': stat[0]}


def process(produce, publish):
    policies, labels, secondary, s42,s43 = registry()
    if produce:
        resource = pilot(policies)
        plan,digest = freeze(policies, labels, secondary, s42, s43, resource)
        routes = open_routes(digest)
    else:
        plan,digest = core.check_plan(STEP)
        if not (OUT / 'final_inputs').exists():
            return
        routes = open_routes(digest)
    case_keys = grid_keys(labels, DEMANDS)
    cases = [case(m,s,d,x,routes[d],policies) for m,s,d,x in case_keys]
    rows = list(core.run_grid(STEP, __file__, cases, digest, produce=produce))
    core.message(STEP, f'AUDIT FULL {len(rows)}/4200')
    if publish and len(rows) == 4200:
        core.publish_summary(STEP, digest, lambda target: output(rows,plan,target))


def execute():
    self_test()
    process(True,True)


def audit(publish=False):
    process(False,publish)


if __name__ == '__main__':
    core.cli(STEP,__file__,child,self_test,execute,audit)
