# -*- coding: utf-8 -*-
r"""STEP 5.31: Supplementary, POST-TEST baseline FT/MP evaluation (NO Q-learning).

This is retrospective: V2 held-out TEST outcomes have ALREADY BEEN INSPECTED.
FT_10_10 and MP_H0p20 were chosen on V1 validation before V2 test;
this script never tunes or reselects them. DO NOT describe this comparison
as prospectively preregistered before initial TEST access.

Copy this one Python file into tests/ of ..
Execute from the project root:
 .\.venv\Scripts\python.exe tests\step_5_31_baselines.py --self-test
 .\.venv\Scripts\python.exe tests\step_5_31_baselines.py --dry-run
 .\.venv\Scripts\python.exe tests\step_5_31_baselines.py --precommit
 .\.venv\Scripts\python.exe tests\step_5_31_baselines.py --audit-precommit
 .\.venv\Scripts\python.exe tests\step_5_31_baselines.py --next
 .\.venv\Scripts\python.exe tests\step_5_31_baselines.py --all
 .\.venv\Scripts\python.exe tests\step_5_31_baselines.py --audit
 .\.venv\Scripts\python.exe tests\step_5_31_baselines.py --summary

SELF-TEST reads no project or test files. DRY-RUN does not read TEST XML.
All other actions run only after supplemental precommit. All output is isolated
from the original frozen 100 V2 runs. Aborts on changed sources / partial runs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / '04_Experiments' / 'multi_agent_design'
SPLITS = ROOT / '03_SUMO_Network' / 'demand_splits_v1'
PREF = BASE / 'formal_preflight'
SELECTED = PREF / 'baseline_candidates_provisional_v2.json'
MANIFEST = SPLITS / 'demand_manifest.csv'
MOVEMENTS = BASE / 'pressure_audit' / 'green_phase_movements.csv'
OUTPUT = BASE / 'v2_baseline_test_SUPPLEMENTARY_POSTHOC_v1'
PLAN = PREF / 'baseline_supplementary_POSTTEST_PRECOMMIT_v1.json'
PLAN_SHA = PREF / 'baseline_supplementary_POSTTEST_PRECOMMIT_v1.sha256'
TRIPS = OUTPUT / 'tripinfo'
RUNS = OUTPUT / 'runs'
LOGS = OUTPUT / 'runner_logs'
SUMMARY = OUTPUT / 'baseline_comparison_NO_MODEL_SELECTION.json'
TABLE = OUTPUT / 'baseline_test_10_runs.csv'
COMPARE = OUTPUT / 'rl_baseline_comparison_descriptive.csv'
TEST_DEMANDS = (73001, 73002, 73003, 73004, 73005)
CONFIGS = {'FT_10_10': {'family': 'FIXED_TIME', 'green0_s': 10, 'green2_s': 10},
           'MP_H0p20': {'family': 'SIGNED_PHASE_MP', 'hysteresis': 0.2}}
AGENTS = ('A2', 'A3', 'A4')
HORIZON, STEP, FLEET, COHORT, SUMO_SEED = 4200, 5, 1312, 1200, 2028
SOURCES = ('step_5_31_baselines.py', 'baseline_controllers.py',
           'multi_tls_parallel_env.py', 'build_policy_independent_cohorts.py',
           'v2_external_test_grid.py', 'v2_external_test_freeze.py')


def need(value, message):
    if not value:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def content_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + '\n').encode('utf-8')


def selection_and_sources():
    """Read only prior validation decision, manifest METADATA, and source files."""
    need(SELECTED.is_file(), f'Missing historical selection: {SELECTED}')
    candidate = json.loads(SELECTED.read_text(encoding='utf-8-sig'))
    need(candidate.get('status') == 'PROVISIONAL_VALIDATION_SELECTION_NOT_FINAL_TEST',
         'Unexpected historical baseline provenance')
    need(candidate.get('validation_demand_seeds') == [62001, 62002, 62003],
         'Historical selection validation seeds changed')
    need(candidate.get('sumo_seed') == SUMO_SEED, 'Historical SUMO seed changed')
    selected = candidate.get('selected', {})
    need(set(selected) == {'FIXED_TIME', 'SIGNED_PHASE_MP'}, 'Baseline families changed')
    ft = selected['FIXED_TIME']; mp = selected['SIGNED_PHASE_MP']
    need(ft.get('config_id') == 'FT_10_10' and ft.get('green0_s') == 10 and
         ft.get('green2_s') == 10 and ft.get('eligible') is True and
         ft.get('teleports_total') == 0, 'FT validation choice drift')
    need(mp.get('config_id') == 'MP_H0p20' and
         math.isclose(float(mp.get('hysteresis', -1)), .20, abs_tol=1e-12) and
         mp.get('eligible') is True and mp.get('teleports_total') == 0,
         'MP validation choice drift')
    need(MANIFEST.is_file() and MOVEMENTS.is_file(), 'Missing manifest/movement topology')
    with MANIFEST.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    declared = []
    for seed in TEST_DEMANDS:
        candidates = [r for r in rows if r['split'] == 'test' and int(r['demand_seed']) == seed]
        need(len(candidates) == 1, f'Test manifest row missing/duplicated {seed}')
        row = candidates[0]
        need(Path(row['route_file'].replace('\\', '/')).name ==
             f'moscow_test_demand_seed{seed}.rou.xml', 'Test route filename drift')
        need(len(row['sha256']) == 64 and all(x in '0123456789abcdefABCDEF' for x in row['sha256']),
             'Malformed test route SHA256 in manifest')
        need(int(row['expected_vehicles_at_scale4']) == FLEET,
             'Unexpected 1312 total demand condition')
        declared.append({'seed': seed, 'manifest_sha256': row['sha256'].lower()})
    shas = {}
    for name in SOURCES:
        src = ROOT / 'tests' / name
        need(src.is_file(), f'Missing dependency: {src}')
        shas[name] = digest(src)
    return {'source_sha256': shas, 'historical_selection_sha256': digest(SELECTED),
            'demand_manifest_sha256': digest(MANIFEST),
            'movement_topology_sha256': digest(MOVEMENTS),
            'declared_test_routes_NOT_OPENED': declared}


def make_plan():
    checks = selection_and_sources()
    return {
        'status': 'SUPPLEMENTARY_POST_HOC_BASELINE_TEST_NO_SELECTION',
        'scientific_status': ('Retrospective BASELINE completion. RL V2 TEST was seen '
                              'BEFORE this precommit; do NOT describe as original sealed test.'),
        'historical_baselines_selected_on_validation_BEFORE_RL_TEST': CONFIGS,
        'no_q_learning': True,
        'no_parameter_tuning_after_test': True,
        'comparison_metrics': {
            'fleet_size': FLEET, 'route_cohort': COHORT,
            'scheduled_depart_window': '[300,3600)', 'horizon_s': HORIZON,
            'sumo_seed': SUMO_SEED, 'tick_s': STEP,
            'success_requires': ('all 1312 departed, all 1312 arrived, remaining 0, '
                                 'cohort 1200 arrived, zero SUMO teleports'),
            'waiting_full_baseline_gate': 'only if all 5 test demand cases eligible',
            'rl_waiting_full_gate': 'original V2 freeze: only if all 25 RL cases eligible',
            'censored_metric': 'scheduled-to-arrival at 4200: lower bound, NOT waiting',
            'analysis_unit': 'five independently generated demand realizations',
        },
        'jobs': [{'config_id': c, 'test_demand_seed': s,
                  'run_id': f'{c}_test{s}'} for c in CONFIGS for s in TEST_DEMANDS],
        'provenance': checks,
    }


def precommit_verify():
    need(PLAN.exists() and PLAN_SHA.exists(),
         'Supplementary baseline precommit not present; do --dry-run, --precommit')
    b = PLAN.read_bytes()
    sha = PLAN_SHA.read_text(encoding='utf-8').strip()
    need(hashlib.sha256(b).hexdigest() == sha, 'Supplementary precommit SHA drift')
    obj = json.loads(b.decode('utf-8'))
    current = make_plan()
    need(obj == current, 'Source/config/manifest changed AFTER supplemental precommit')
    need(len(obj['jobs']) == 10 and len(set(x['run_id'] for x in obj['jobs'])) == 10,
         'Precommit job grid invalid')
    return obj, sha


def test_context():
    """Now TEST routes are read (already opened in STEP 5.28 previously)."""
    precommit, sha = precommit_verify()
    import v2_external_test_grid as frozen_rl
    # Re-verify all prior held-out policy outcomes and source hashes; no changes.
    frozen_plan, rl_plan_sha, routes, checks, completed, missing = frozen_rl.audit(verbose=False)
    need(not missing and len(completed) == 100, 'V2 original 100 test runs not fully audited')
    by = {(r['variant'], int(r['training_seed']), int(r['test_demand_seed'])): r
          for r in completed}
    need(len(by) == 100, 'Original V2 test grid duplicate/missing records')
    for route in precommit['provenance']['declared_test_routes_NOT_OPENED']:
        seed = route['seed']
        need(routes[seed]['sha256'] == route['manifest_sha256'],
             'TEST route SHA differs from post-test supplemental precommit')
    return precommit, sha, frozen_plan, rl_plan_sha, routes, by, frozen_rl


def parse_tripinfo(path):
    need(path.is_file(), f'Missing baseline TripInfo: {path}')
    rows = {}
    for event, elem in ET.iterparse(path, events=('end',)):
        if elem.tag != 'tripinfo':
            continue
        vid = elem.get('id')
        need(bool(vid) and vid not in rows, 'Empty/duplicate baseline TripInfo ID')
        columns = ('arrival', 'depart', 'departDelay', 'duration', 'waitingTime', 'timeLoss')
        row = {k: float(elem.attrib[k]) for k in columns}
        need(all(math.isfinite(x) for x in row.values()), 'Nonfinite baseline TripInfo')
        need(0 <= row['arrival'] <= HORIZON + .01 and row['departDelay'] >= 0 and
             row['waitingTime'] >= 0 and row['duration'] >= 0, 'Invalid baseline trip times')
        rows[vid] = row
        elem.clear()
    return rows


def paths(job):
    return TRIPS / (job['run_id'] + '.xml'), RUNS / (job['run_id'] + '.json')


def inspect(job, route, sha, frozen_rl):
    trip, meta = paths(job)
    if not trip.exists() and not meta.exists():
        return None
    need(trip.is_file() and meta.is_file(),
         f'PARTIAL baseline files, REFUSE overwrite: {job["run_id"]}')
    obj = json.loads(meta.read_text(encoding='utf-8'))
    for k, v in job.items():
        need(obj.get(k) == v, f'Job mismatch: {job["run_id"]}/{k}')
    need(obj.get('status') == 'SUPPLEMENTARY_POST_HOC_BASELINE_NO_SELECTION',
         'Unexpected baseline metadata status')
    need(obj.get('supplemental_plan_sha256') == sha and
         obj.get('route_sha256') == route['sha256'] and
         obj.get('tripinfo_sha256') == digest(trip),
         'Supplementary source checksum drift')
    need(obj.get('sumo_seed') == SUMO_SEED and obj.get('decision_ticks') == 840 and
         obj.get('mask_checks') == 2520 and obj.get('rejected_switches') == 0 and
         obj.get('forced_mid_interval_switches') == 0,
         'Baseline runtime checks failed')
    counts = {key: int(obj[key]) for key in ('departed', 'arrived', 'teleports', 'remaining')}
    metrics = frozen_rl.metrics(parse_tripinfo(trip), route, counts)
    for key, value in metrics.items():
        actual = obj.get(key)
        if isinstance(value, float):
            need(actual is not None and math.isclose(float(actual), value, rel_tol=0, abs_tol=1e-7),
                 f'Baseline metric drift: {job["run_id"]}/{key}')
        else:
            need(actual == value, f'Baseline metric drift: {job["run_id"]}/{key}')
    return obj


def execute(job, route, sha, frozen_rl):
    """SUMO integration. Never executed in offline tests here."""
    import traci
    from baseline_controllers import FixedTime, SignedPhasePressure
    from multi_tls_parallel_env import MoscowTLSParallelEnv
    controller = (FixedTime(10, 10) if job['config_id'] == 'FT_10_10' else
                  SignedPhasePressure(MOVEMENTS, hysteresis=.20))
    trip, meta = paths(job)
    need(not trip.exists() and not meta.exists(), f'Refuse baseline overwrite {job["run_id"]}')
    TRIPS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    env = MoscowTLSParallelEnv(
        route_file=route['path'], tripinfo_output=trip,
        episode_seconds=HORIZON, decision_interval=STEP,
        demand_scale=4.0, min_green=10, max_green=30,
        pressure_beta=0.0, include_neighbor_obs=False, enforce_action_masks=True,
    )
    counts = Counter()
    mask_checks = 0
    rejected = 0
    forced_mid = 0
    arrived_3600 = None
    remaining = None
    try:
        env.reset(seed=SUMO_SEED)
        need(tuple(env.agents) == AGENTS, 'Baseline controlled TLS mapping drift')
        if hasattr(controller, 'initialize'):
            controller.initialize(env)
        for tick in range(HORIZON // STEP):
            mask = {agent: env.action_masks(agent) for agent in AGENTS}
            actions = {agent: int(controller.action(env, agent)) for agent in AGENTS}
            for agent in AGENTS:
                allowed = mask[agent]
                need(len(allowed) == 2 and any(allowed) and
                     actions[agent] in (0, 1) and bool(allowed[actions[agent]]),
                     'Baseline action mask violated')
            _, reward, term, trunc, info = env.step(actions)
            mask_checks += len(AGENTS)
            t = info[AGENTS[0]]['traffic_counts']
            for k in ('departed', 'arrived', 'teleports'):
                counts[k] += int(t[k])
            for agent in AGENTS:
                need(math.isfinite(float(reward[agent])), 'Nonfinite baseline reward')
                rejected = max(rejected, int(info[agent]['rejected_switches']))
                forced_mid += sum(x == 'forced_max_green' for x in info[agent]['outcomes'][1:])
            need(not any(term.values()), 'Baseline unexpectedly terminated')
            now = int(info[AGENTS[0]]['sim_time'])
            if now == 3600:
                arrived_3600 = int(counts['arrived'])
            if tick == HORIZON // STEP - 1:
                need(all(trunc.values()), 'Baseline did not truncate at 4200')
                remaining = int(traci.simulation.getMinExpectedNumber())
            else:
                need(not any(trunc.values()), 'Baseline truncated early')
    finally:
        env.close()
    need(mask_checks == 2520 and remaining is not None and arrived_3600 is not None and
         rejected == 0 and forced_mid == 0,
         'Baseline timing or phase manager diverged')
    counts = {k: int(counts[k]) for k in ('departed', 'arrived', 'teleports')}
    counts['remaining'] = remaining
    records = parse_tripinfo(trip)
    metrics = frozen_rl.metrics(records, route, counts)  # Exact V2 metric implementation.
    obj = {
        **job, 'status': 'SUPPLEMENTARY_POST_HOC_BASELINE_NO_SELECTION',
        'supplemental_plan_sha256': sha, 'sumo_seed': SUMO_SEED,
        'episode_seconds': HORIZON, 'decision_ticks': HORIZON // STEP,
        'mask_checks': mask_checks, 'rejected_switches': rejected,
        'forced_mid_interval_switches': forced_mid,
        'arrived_3600': arrived_3600, **counts, **metrics,
        'route_sha256': route['sha256'], 'tripinfo_sha256': digest(trip),
    }
    with meta.open('x', encoding='utf-8') as writer:
        writer.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    need(inspect(job, route, sha, frozen_rl) is not None,
         'Fresh baseline result failed independent TripInfo/JSON check')
    print(f'PASS {job["run_id"]}: arrived={counts["arrived"]}/1312 '
          f'teleport={counts["teleports"]} '
          f'cohort={metrics["cohort_completed"]}/1200 '
          f'eligible={metrics["waiting_ranking_eligible"]}', flush=True)


def run_child(job):
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / (job['run_id'] + '.console.log')
    need(not log.exists(), f'Refuse overwriting existing baseline log: {log}')
    cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', '--run-id', job['run_id']]
    print('RUNNING', job['run_id'], '| log:', log, flush=True)
    warns = 0
    with log.open('x', encoding='utf-8') as file:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding='utf-8', errors='replace', bufsize=1)
        try:
            for line in p.stdout:
                file.write(line)
                if line.startswith('PASS '):
                    print(line.rstrip(), flush=True)
                elif 'Warning: Teleporting vehicle' in line:
                    warns += 1
                    if warns <= 3:
                        print('BASELINE WARNING:', line.rstrip(), flush=True)
            rc = p.wait()
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait()
    print(f'{job["run_id"]}: warnings={warns} exit_code={rc}', flush=True)
    need(rc == 0, f'Worker failed; inspect log: {log}')


def aggregate(results, rl, rl_sha):
    """No post-test choice of controller or train seed, no inferential p-values."""
    need(len(results) == 10, 'Need both baselines on all five test demand seeds')
    own = {(r['config_id'], int(r['test_demand_seed'])): r for r in results}
    need(set(own) == {(c, s) for c in CONFIGS for s in TEST_DEMANDS},
         'Baseline grid incomplete or duplicated')
    baseline = []
    for c in CONFIGS:
        rows = [own[(c, s)] for s in TEST_DEMANDS]
        good = [r for r in rows if r['waiting_ranking_eligible']]
        baseline.append({
            'baseline': c, 'complete_cases': len(rows), 'eligible_cases': len(good),
            'teleports': sum(int(r['teleports']) for r in rows),
            'fleet_unfinished': sum(int(r['all_demand_unfinished']) for r in rows),
            'cohort_unfinished': sum(int(r['cohort_unfinished']) for r in rows),
            'fleet_completion_mean_all_runs': mean(r['arrived'] / FLEET for r in rows),
            'cohort_completion_mean_all_runs': mean(r['cohort_completed'] / COHORT for r in rows),
            'restricted_scheduled_to_arrival_lower_bound_mean_s': mean(
                r['cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s'] for r in rows),
            'waiting_mean_s_ONLY_IF_ALL_5_ELIGIBLE': (
                mean(r['cohort_waiting_s_IF_ELIGIBLE'] for r in good) if len(good) == 5 else None),
        })
    paired = []
    for s in TEST_DEMANDS:
        pair = [own[(c, s)] for c in CONFIGS]
        matching_rl = [r for (variant, seed, demand), r in rl.items() if demand == s]
        need(len(matching_rl) == 20, f'Missing frozen RL outcomes for demand {s}')
        for r in pair:
            need(r['route_sha256'] == matching_rl[0]['route_sha256'],
                 f'Baseline and RL compared on different route XML for {s}')
        for c in CONFIGS:
            r = own[(c, s)]
            paired.append({
                'test_demand_seed': s, 'baseline': c,
                'baseline_eligible': r['waiting_ranking_eligible'],
                'baseline_fleet_completed': r['arrived'],
                'baseline_teleports': r['teleports'],
                'baseline_waiting_s_IF_ELIGIBLE': r['cohort_waiting_s_IF_ELIGIBLE'],
                'baseline_censored_lower_bound_s': r['cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s'],
                'rl_variants': 4, 'rl_training_seeds_per_variant': 5,
                'rl_eligible_runs_on_demand': sum(bool(x['waiting_ranking_eligible']) for x in matching_rl),
                'rl_total_teleports_on_demand': sum(int(x['teleports']) for x in matching_rl),
                'rl_total_fleet_unfinished_on_demand': sum(int(x['all_demand_unfinished']) for x in matching_rl),
                'rl_20_runs_censored_lower_bound_mean_s': mean(
                    x['cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s'] for x in matching_rl),
                'statistical_statement': ('Descriptive only. RL seeds repeat each demand; '
                                          'no waiting ranking if all-run gate fails.'),
            })
    return {
        'status': 'SUPPLEMENTARY_POST_TEST_BASELINE_COMPARISON_DESCRIPTIVE_ONLY',
        'rl_frozen_evaluation_plan_sha256': rl_sha,
        'scientific_disclosure': ('FT_10_10 and MP_H0p20 predetermined using earlier V1 validation; '
                                 'comparison execution designed AFTER V2 TEST inspection. '
                                 'Not a new independent sealed test; no re-selection.'),
        'baseline_summary': baseline,
        'per_demand_descriptive': paired,
        'rl_original_runs': 100,
        'rl_original_failed_runs': sum(not r['waiting_ranking_eligible'] for r in rl.values()),
        'rl_original_counts_unchanged': True,
        'comparison_limitations': [
            'No Q-learning; PPO remains the only trained RL family.',
            'FT/MP use V1 shared Phase Manager and same action mask; V2 PPO adds observations.',
            'MP is phase-based signed lane-density proxy, not canonical Max Pressure.',
            'Baselines on 5 demand realizations, PPO 5 training seeds x 5 demand realizations.',
            'Do not treat 25 RL cells as 25 independently sampled demands.',
            'Never rank PPO mean waiting across all 25: none of four arms passes 25/25 gate.',
            'Censored scheduled-to-arrival lower bound is NOT waiting time.',
        ],
    }


def write_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def self_test():
    """No project files opened. Test missing or invalid runs and original RL gate."""
    values = []
    for c in CONFIGS:
        for s in TEST_DEMANDS:
            valid = not (c == 'FT_10_10' and s == 73005)
            values.append({'config_id': c, 'test_demand_seed': s,
                           'waiting_ranking_eligible': valid,
                           'teleports': 0 if valid else 1,
                           'all_demand_unfinished': 0,
                           'cohort_unfinished': 0,
                           'arrived': FLEET, 'cohort_completed': COHORT,
                           'cohort_waiting_s_IF_ELIGIBLE': 24.0 if valid else None,
                           'cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s': 186.0,
                           'route_sha256': 'e' * 64})
    rl = {(variant, train, s): {'variant': variant, 'training_seed': train,
                               'test_demand_seed': s, 'waiting_ranking_eligible': False,
                               'route_sha256': 'e' * 64, 'teleports': 1,
                               'all_demand_unfinished': 0,
                               'cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s': 200.0}
          for variant in ('PPO-Q', 'PPO-QN', 'PPO-QP', 'PPO-QPN')
          for train in (11, 22, 33, 44, 55) for s in TEST_DEMANDS}
    report = aggregate(values, rl, 'f' * 64)
    need(len(report['per_demand_descriptive']) == 10 and
         report['baseline_summary'][0]['eligible_cases'] == 4 and
         report['baseline_summary'][0]['waiting_mean_s_ONLY_IF_ALL_5_ELIGIBLE'] is None and
         report['baseline_summary'][1]['eligible_cases'] == 5 and
         report['baseline_summary'][1]['waiting_mean_s_ONLY_IF_ALL_5_ELIGIBLE'] == 24.0,
         'Synthetic all-run eligibility rule failed')
    try:
        aggregate(values[:-1], rl, 'f' * 64)
    except RuntimeError:
        pass
    else:
        raise AssertionError('Synthetic missing baseline run not rejected')
    print('PASS: 2 historical baseline configs x 5 TEST demand = 10 jobs')
    print('PASS: all-run eligibility gate, census failures preserved, missing-run rejection')
    print('PASS: original 100 RL outcomes remain read-only; repeated-seed labeling')
    print('PASS: SELF-TEST reads NO project XML, no SUMO and no held-out results')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    for mode in ('self-test', 'dry-run', 'precommit', 'audit-precommit',
                 'next', 'all', 'audit', 'summary', 'worker'):
        group.add_argument('--' + mode, action='store_true')
    p.add_argument('--run-id')
    args = p.parse_args()
    print('=' * 92)
    print('STEP 5.31 — FIXED FT/MP SUPPLEMENTAL BASELINES; RETROSPECTIVE AFTER V2 TEST')
    print('=' * 92)
    if args.self_test:
        return self_test()
    if args.dry_run:
        obj = make_plan()
        print('PASS: validation-only prior choices FT_10_10, MP_H0p20')
        print('PASS: 10 expected baseline test jobs; all sources / manifest SHA recorded')
        print('NO TEST ROUTE XML opened; no file written; NO Q-learning')
        print('WARNING: Original V2 TEST has already been inspected; retrospective study')
        return
    if args.precommit:
        need(not PLAN.exists() and not PLAN_SHA.exists(),
             'Supplementary precommit already exists; REFUSE overwrite')
        plan = make_plan()
        PREF.mkdir(parents=True, exist_ok=True)
        PLAN.write_bytes(content_bytes(plan))
        PLAN_SHA.write_text(digest(PLAN) + '\n', encoding='utf-8')
        precommit_verify()
        print('PRECOMMIT:', PLAN)
        print('SHA256:', digest(PLAN))
        print('POST-TEST supplemental baseline protocol; NOT prospective first-test freeze')
        return
    if args.audit_precommit:
        _, sha = precommit_verify()
        print('PASS supplemental source/config checksum:', sha)
        print('No TEST route XML opened')
        return
    plan, sha, _, rl_sha, routes, rl, frozen_rl = test_context()
    done, missing = [], []
    for job in plan['jobs']:
        result = inspect(job, routes[job['test_demand_seed']], sha, frozen_rl)
        if result is None:
            missing.append(job)
        else:
            done.append(result)
            if args.audit:
                print('PASS', job['run_id'],
                      f'arrived={result["arrived"]}/{FLEET}',
                      f'teleports={result["teleports"]}',
                      f'eligible={result["waiting_ranking_eligible"]}')
    print(f'BASELINE SUPPLEMENTARY STATUS: complete={len(done)}/10 missing={len(missing)}/10')
    if args.audit:
        print('AUDIT: read-only; original 100 PPO results untouched')
        return
    if args.summary:
        need(not missing, 'Cannot summarize incomplete ten-baseline grid')
        need(not SUMMARY.exists() and not TABLE.exists() and not COMPARE.exists(),
             'Summary already present; REFUSE overwrite')
        result = aggregate(done, rl, rl_sha)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        SUMMARY.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
        write_csv(TABLE, sorted(done, key=lambda r: (r['config_id'], r['test_demand_seed'])))
        write_csv(COMPARE, result['per_demand_descriptive'])
        for r in result['baseline_summary']:
            print(r['baseline'], f'eligible={r["eligible_cases"]}/5',
                  'teleport=', r['teleports'], 'unfinished=', r['fleet_unfinished'],
                  'waiting_if_all5=', r['waiting_mean_s_ONLY_IF_ALL_5_ELIGIBLE'])
        print('SAVED', SUMMARY)
        print('SAVED', TABLE)
        print('SAVED', COMPARE)
        print('NO MODEL/BETA/BASELINE RESELECTION')
        return
    if args.worker:
        need(args.run_id in {j['run_id'] for j in plan['jobs']},
             'Worker run id absent from baseline precommit')
        job = next(j for j in plan['jobs'] if j['run_id'] == args.run_id)
        need(inspect(job, routes[job['test_demand_seed']], sha, frozen_rl) is None,
             'Worker cannot overwrite completed baseline output')
        return execute(job, routes[job['test_demand_seed']], sha, frozen_rl)
    if not missing:
        print('All ten baseline jobs verified; nothing to run')
        return
    todo = missing[:1] if args.next else missing
    print(f'RUNNING {len(todo)} predetermined supplemental baseline jobs; no policy tuning')
    for job in todo:
        run_child(job)
        need(inspect(job, routes[job['test_demand_seed']], sha, frozen_rl) is not None,
             f'New baseline job not verified: {job["run_id"]}')
    print('STEP 5.31 supplemental baseline execution completed')


if __name__ == '__main__':
    main()
