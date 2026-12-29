"""STEP 5.20k — read-only diagnostic of the FAILED frozen beta selection.

From .:
  .\\.venv\\Scripts\\python.exe tests\\diagnose_beta_validation_failures.py --self-test
  .\\.venv\\Scripts\\python.exe tests\\diagnose_beta_validation_failures.py

Reads only the completed 54 validation JSON records, their TripInfo file hashes,
and the already-written selection JSON. Never trains, reruns SUMO, reselects beta,
or opens any train/test route XML. Stores results in a NEW diagnostic folder.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / '04_Experiments' / 'multi_agent_design'
VAL = BASE / 'beta_probe_validation_v1'
RUNS = VAL / 'runs'
TRIPS = VAL / 'tripinfo'
SELECTION = VAL / 'beta_selection_validation_v1.json'
OUT = BASE / 'formal_preflight' / 'beta_failure_diagnostic_v1'
BETAS = (0.03, 0.10, 0.30)
VARIANTS = ('PPO-QP', 'PPO-QPN')
TRAIN_SEEDS = (11, 22, 33)
VAL_SEEDS = (62001, 62002, 62003)
EXPECTED = 1312
COHORT = 1200


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def beta_label(beta):
    return f'{beta:.2f}'


def job_name(variant, beta, seed):
    return f'{variant.lower().replace("-", "_")}_beta{beta:.2f}_seed{seed}'


def float_required(row, key):
    x = float(row[key])
    require(math.isfinite(x), f'Invalid {key} for {row["run_id"]}')
    return x


def audit_rows():
    require(SELECTION.is_file(), f'Missing prior frozen-rule selection: {SELECTION}')
    selection = json.loads(SELECTION.read_text(encoding='utf-8'))
    require(selection.get('status') == 'NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT',
            'STOP: selection must remain NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT')
    require(selection.get('selected_beta') is None and selection.get('held_out_test_accessed') is False,
            'STOP: unexpected beta selection/test status')
    require(RUNS.is_dir() and TRIPS.is_dir(), f'Missing validation folders: {VAL}')
    planned = []
    for beta in BETAS:
        for variant in VARIANTS:
            for seed in TRAIN_SEEDS:
                for demand in VAL_SEEDS:
                    jid = job_name(variant, beta, seed)
                    planned.append((jid + f'_validation{demand}', variant, beta, seed, demand))
    require(len(planned) == 54, 'Internal grid mismatch')
    actual_json = set(RUNS.glob('*.json'))
    expected_json = {RUNS / (rid + '.json') for rid, *_ in planned}
    require(actual_json == expected_json,
            f'Expected exactly 54 result JSON: missing={len(expected_json-actual_json)}, '
            f'extras={len(actual_json-expected_json)}')
    rows = []
    for rid, variant, beta, seed, demand in planned:
        source = RUNS / (rid + '.json')
        row = json.loads(source.read_text(encoding='utf-8'))
        for key, expected in {
            'run_id': rid, 'variant': variant, 'training_seed': seed,
            'validation_demand_seed': demand, 'sumo_seed': 2028,
            'episode_seconds': 4200, 'cohort_size': COHORT,
            'evaluation_status': 'VALIDATION_ONLY_NOT_TEST',
        }.items():
            require(row.get(key) == expected, f'{rid}: incorrect {key}: {row.get(key)!r}')
        require(math.isclose(float(row['beta']), beta, abs_tol=1e-9), f'{rid}: beta mismatch')
        require(row.get('evaluation_deterministic') is True and row['decision_ticks'] == 840,
                f'{rid}: inference/decision mismatch')
        require(row['mask_checks'] == 2520 and row['rejected_switches'] == 0
                and row['forced_mid_interval_switches'] == 0,
                f'{rid}: action mask discrepancy')
        trip = TRIPS / (rid + '.xml')
        require(trip.is_file() and row['tripinfo_sha256'] == digest(trip),
                f'{rid}: tripinfo SHA256 does not match')
        require(row['tripinfo_relpath'].replace('\\', '/').endswith('/tripinfo/' + rid + '.xml'),
                f'{rid}: unexpected tripinfo path')
        for field in ('arrived_4200', 'departed_4200', 'teleports_4200', 'remaining_4200',
                      'cohort_completed', 'cohort_unfinished', 'all_demand_unfinished'):
            require(isinstance(row[field], int) and row[field] >= 0,
                    f'{rid}: invalid {field}')
        require(row['cohort_completed'] + row['cohort_unfinished'] == COHORT,
                f'{rid}: cohort accounting mismatch')
        require(row['arrived_4200'] + row['all_demand_unfinished'] == EXPECTED,
                f'{rid}: full-demand accounting mismatch')
        expected_eligibility = (row['arrived_4200'] == EXPECTED and
                                row['departed_4200'] == EXPECTED and
                                row['remaining_4200'] == 0 and
                                row['teleports_4200'] == 0 and
                                row['cohort_completed'] == COHORT)
        require(row['waiting_ranking_eligible'] is expected_eligibility,
                f'{rid}: eligibility inconsistent with frozen definition')
        float_required(row, 'cohort_restricted_scheduled_to_arrival_s')
        if row['cohort_completed']:
            float_required(row, 'cohort_waiting_completed_s_DESCRIPTIVE')
        rows.append(row)
    return rows, selection


def summarize(rows, selection):
    by_family = []
    for beta in BETAS:
        for variant in VARIANTS:
            group = [r for r in rows if r['variant'] == variant and math.isclose(r['beta'], beta)]
            require(len(group) == 9, 'Unexpected family count')
            by_family.append({
                'beta': beta_label(beta), 'variant': variant,
                'valid_runs': sum(r['waiting_ranking_eligible'] for r in group),
                'invalid_runs': sum(not r['waiting_ranking_eligible'] for r in group),
                'runs': 9, 'sum_teleports': sum(r['teleports_4200'] for r in group),
                'sum_unfinished_all_demand': sum(r['all_demand_unfinished'] for r in group),
                'mean_restricted_scheduled_to_arrival_s_DESCRIPTIVE': round(mean(
                    float(r['cohort_restricted_scheduled_to_arrival_s']) for r in group), 4),
                'completed_trip_waiting_rankable': all(r['waiting_ranking_eligible'] for r in group),
            })
    by_demand = []
    for demand in VAL_SEEDS:
        group = [r for r in rows if r['validation_demand_seed'] == demand]
        require(len(group) == 18, 'Unexpected demand count')
        by_demand.append({
            'validation_demand_seed': demand, 'runs': len(group),
            'valid_runs': sum(r['waiting_ranking_eligible'] for r in group),
            'invalid_runs': sum(not r['waiting_ranking_eligible'] for r in group),
            'sum_teleports': sum(r['teleports_4200'] for r in group),
            'sum_unfinished_all_demand': sum(r['all_demand_unfinished'] for r in group),
        })
    fails = []
    for r in rows:
        if r['waiting_ranking_eligible']:
            continue
        fails.append({
            'run_id': r['run_id'], 'variant': r['variant'],
            'beta': beta_label(r['beta']), 'training_seed': r['training_seed'],
            'validation_demand_seed': r['validation_demand_seed'],
            'arrived': r['arrived_4200'], 'unfinished_all_demand': r['all_demand_unfinished'],
            'cohort_completed': r['cohort_completed'], 'cohort_unfinished': r['cohort_unfinished'],
            'teleports': r['teleports_4200'],
            'remaining': r['remaining_4200'],
            'restricted_scheduled_to_arrival_s_DESCRIPTIVE': round(
                float(r['cohort_restricted_scheduled_to_arrival_s']), 4),
        })
    paired = []
    for beta in BETAS:
        for seed in TRAIN_SEEDS:
            for demand in VAL_SEEDS:
                pair = {r['variant']: r for r in rows if math.isclose(r['beta'], beta)
                        and r['training_seed'] == seed and r['validation_demand_seed'] == demand}
                require(set(pair) == set(VARIANTS), 'Unmatched QP/QPN pair')
                qp, qpn = pair['PPO-QP'], pair['PPO-QPN']
                paired.append({
                    'beta': beta_label(beta), 'training_seed': seed,
                    'validation_demand_seed': demand,
                    'QP_eligible': qp['waiting_ranking_eligible'],
                    'QPN_eligible': qpn['waiting_ranking_eligible'],
                    'QP_teleports': qp['teleports_4200'],
                    'QPN_teleports': qpn['teleports_4200'],
                    'QP_unfinished_all_demand': qp['all_demand_unfinished'],
                    'QPN_unfinished_all_demand': qpn['all_demand_unfinished'],
                    'QPN_minus_QP_restricted_s_DESCRIPTIVE': round(
                        float(qpn['cohort_restricted_scheduled_to_arrival_s']) -
                        float(qp['cohort_restricted_scheduled_to_arrival_s']), 4),
                })
    totals = {
        'runs': len(rows), 'invalid_runs': len(fails),
        'sum_teleports': sum(r['teleports_4200'] for r in rows),
        'sum_unfinished_all_demand': sum(r['all_demand_unfinished'] for r in rows),
    }
    summary = {
        'status': 'READ_ONLY_DIAGNOSTIC_OF_FROZEN_NO_BETA_ELIGIBLE',
        'frozen_selection_status': selection['status'], 'selected_beta': None,
        'held_out_test_accessed': False, 'sumo_seed_per_validation_demand': 2028,
        'warning': 'DESCRIPTIVE ONLY: do not reselect beta, exclude seed 62002, or compare completed-only waiting across incomplete runs.',
        'totals': totals, 'by_variant_and_beta': by_family,
        'by_validation_demand': by_demand,
        'paired_runs': len(paired),
        'frozen_selection_file_sha256': digest(SELECTION),
    }
    return summary, fails, paired


def write_csv(path, rows):
    require(bool(rows), f'Cannot save empty CSV: {path.name}')
    require(not path.exists(), f'Refusing to overwrite existing diagnostic: {path}')
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def self_test():
    ids = set()
    for beta in BETAS:
        for variant in VARIANTS:
            for seed in TRAIN_SEEDS:
                for demand in VAL_SEEDS:
                    ids.add(job_name(variant, beta, seed) + f'_validation{demand}')
    assert len(ids) == 54
    assert job_name('PPO-QPN', 0.03, 22) == 'ppo_qpn_beta0.03_seed22'
    assert len(BETAS) * len(VARIANTS) * len(TRAIN_SEEDS) * len(VAL_SEEDS) == 54
    print('PASS: 54 unique beta x variant x training-seed x demand-seed identifiers')
    print('PASS: self-test reads no project files and writes no files')
    print('STEP 5.20k SELF-TEST COMPLETED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    print('=' * 93)
    print('STEP 5.20k — FAILED-BETA VALIDATION DIAGNOSTIC (READ ONLY INPUTS)')
    print('=' * 93)
    if args.self_test:
        self_test()
        return
    rows, selection = audit_rows()
    summary, fails, paired = summarize(rows, selection)
    print('PASS: 54/54 validation JSON records audited with matching TripInfo SHA256')
    print('PASS: frozen beta selection remains NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT')
    print('\nRESULTS BY BETA AND VARIANT:')
    for r in summary['by_variant_and_beta']:
        print(f'  beta={r["beta"]} {r["variant"]:7s} | '
              f'eligible={r["valid_runs"]}/9 | teleports={r["sum_teleports"]:3d} | '
              f'unfinished={r["sum_unfinished_all_demand"]:4d}')
    print('\nRESULTS BY VALIDATION DEMAND:')
    for r in summary['by_validation_demand']:
        print(f'  validation {r["validation_demand_seed"]} | '
              f'eligible={r["valid_runs"]}/18 | teleports={r["sum_teleports"]:3d} | '
              f'unfinished={r["sum_unfinished_all_demand"]:4d}')
    print(f'\nFAILURES: {len(fails)}/54; matched QP/QPN pairs: {len(paired)}')
    print('Selected common beta: None (UNCHANGED)')
    print('Held-out test routes/outcomes accessed: NO')
    OUT.mkdir(parents=True, exist_ok=True)
    json_file = OUT / 'beta_failure_diagnostic_summary_v1.json'
    require(not json_file.exists(), f'Refusing to overwrite: {json_file}')
    write_csv(OUT / 'failed_validation_runs_v1.csv', fails)
    write_csv(OUT / 'paired_QP_QPN_diagnostics_v1.csv', paired)
    write_csv(OUT / 'by_beta_variant_v1.csv', summary['by_variant_and_beta'])
    write_csv(OUT / 'by_validation_demand_v1.csv', summary['by_validation_demand'])
    json_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('Saved diagnostic outputs:', OUT)
    print('STEP 5.20k FAILED-BETA VALIDATION DIAGNOSTIC COMPLETED')


if __name__ == '__main__':
    main()
