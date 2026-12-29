r"""STEP 5.20c: audit unfinished/uninserted-vehicle evaluation rules on validation ONLY.

Run from the project root on Windows:
  .\.venv\Scripts\python.exe tests\audit_unfinished_vehicle_metrics.py --smoke
  .\.venv\Scripts\python.exe tests\audit_unfinished_vehicle_metrics.py

This is a READ-ONLY audit of existing SUMO validation outputs, except new files
written to formal_preflight. It never runs SUMO, trains, or accesses held-out test.

For each seed, FT_10_10 (known fully completed validation baseline) establishes
an empirical fixed reference universe of SUMO-scaled IDs and scheduled departures.
This reference strategy is ONLY for this validation audit. For formal held-out
experiments, create an independent fixed expanded-demand ID manifest BEFORE
running ANY test controller.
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
import xml.etree.ElementTree as ET

SEEDS = (62001, 62002, 62003)
REFERENCE_ID = 'FT_10_10'
EXPECTED_ALL_DEMAND = 1312
WARMUP_END_S = 300.0
COHORT_END_S = 3600.0
END_S = 4200.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def csv_load(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing validation CSV: {path}')
    with path.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise AssertionError(f'Empty CSV: {path}')
    return rows


def read_trips(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing validation tripinfo XML: {path}')
    finished, unfinished = {}, {}
    for _, element in ET.iterparse(path, events=('end',)):
        if element.tag != 'tripinfo':
            continue
        a = element.attrib
        vid = a['id']
        if vid in finished or vid in unfinished:
            raise AssertionError(f'Duplicate trip ID {vid} in {path}')
        depart = float(a['depart'])
        delay = float(a['departDelay'])
        planned = round(depart - delay, 2)
        arrival = float(a.get('arrival', '-1'))
        data = {
            'scheduled_s': planned,
            'actual_depart_s': depart,
            'arrival_s': arrival,
            'waiting_s': float(a.get('waitingTime', 'nan')),
        }
        if not (math.isfinite(depart) and math.isfinite(delay) and math.isfinite(planned)):
            raise AssertionError(f'Nonfinite trip time {vid}')
        if arrival >= 0:
            if arrival > END_S + 1e-5:
                raise AssertionError(f'Arrival beyond episode end: {vid}, {arrival}')
            if not math.isfinite(data['waiting_s']):
                raise AssertionError(f'No waitingTime for completed trip {vid}')
            finished[vid] = data
        else:
            unfinished[vid] = data
        element.clear()
    return finished, unfinished


def load_grid(base: Path):
    sources = {
        'v1': base / 'baseline_validation_v1',
        'v2_ft_supplementary': base / 'baseline_validation_v2_diagnostic',
    }
    grid = {}
    for source, folder in sources.items():
        csv_name = 'validation_runs.csv' if source == 'v1' else 'extra_ft_runs.csv'
        for row in csv_load(folder / csv_name):
            if row['demand_split'] != 'validation':
                raise AssertionError('Non-validation row found; refusing to process')
            seed = int(row['demand_seed'])
            if seed not in SEEDS or int(row['sumo_seed']) != 2028:
                raise AssertionError('Unexpected seed')
            key = (row['config_id'], seed)
            if key in grid:
                raise AssertionError(f'Duplicate configuration/seed: {key}')
            trip = folder / 'tripinfo' / f'tripinfo_{key[0]}_validation_{seed}.xml'
            grid[key] = (row, trip, source)
    return grid


def get_reference(grid, seed):
    row, path, source = grid[(REFERENCE_ID, seed)]
    finished, unfinished = read_trips(path)
    if unfinished or len(finished) != EXPECTED_ALL_DEMAND:
        raise AssertionError(f'Reference not complete: {seed}, {len(finished)} completed')
    if any(int(row[k]) != expected for k, expected in (
        ('departed_4200', EXPECTED_ALL_DEMAND),
        ('arrived_4200', EXPECTED_ALL_DEMAND),
        ('remaining_4200', 0),
        ('teleports_4200', 0),
        ('completed_trips', EXPECTED_ALL_DEMAND),
    )):
        raise AssertionError(f'Invalid reference counters: {seed}')
    cohort = {vid: info['scheduled_s'] for vid, info in finished.items()
              if WARMUP_END_S <= info['scheduled_s'] < COHORT_END_S}
    if not cohort:
        raise AssertionError(f'Empty reference cohort at seed {seed}')
    return cohort, set(finished), row['route_sha256'], sha256(path)


def evaluate(grid, reference, config_id, seed):
    row, path, source = grid[(config_id, seed)]
    cohort, reference_all_ids, ref_route_sha, ref_xml_sha = reference
    if row['route_sha256'] != ref_route_sha:
        raise AssertionError(f'Mismatched route file for {config_id} seed {seed}')
    completed, xml_unfinished = read_trips(path)
    if not set(completed).issubset(reference_all_ids):
        raise AssertionError(f'Non-reference completed vehicle IDs: {config_id} seed {seed}')
    if not set(xml_unfinished).issubset(reference_all_ids):
        raise AssertionError(f'Non-reference unfinished vehicle IDs: {config_id} seed {seed}')
    for vid, info in {**completed, **xml_unfinished}.items():
        if abs(info['scheduled_s'] - reference_all_schedule[seed][vid]) > 0.06:
            raise AssertionError(f'Scheduled departure diverged for {vid} in {config_id} seed {seed}')
    recorded = len(completed)
    if recorded != int(row['completed_trips']) or recorded != int(row['arrived_4200']):
        raise AssertionError(f'Completed tripinfo does not match CSV: {config_id} {seed}: XML={recorded} CSV={row["arrived_4200"]}')
    # Deliberately do not infer which of the missing cohort vehicles never
    # inserted: arrival-only TripInfo cannot distinguish those from in-network
    # unfinished vehicles. Keep the global SUMO insertion counter separately.
    done = {vid: completed[vid] for vid in cohort if vid in completed}
    missing = sorted(set(cohort) - set(done))
    n = len(cohort)
    c = len(done)
    waiting = mean(info['waiting_s'] for info in done.values()) if done else None
    if waiting is not None and not math.isfinite(waiting):
        raise AssertionError('Nonfinite waiting')
    # This is NOT waiting time! It is a horizon-restricted scheduled-to-arrival
    # exposure in seconds, with incomplete trips right-censored at 4200 s.
    # It is a LOWER BOUND for the actual full scheduled-to-arrival mean.
    restricted = (
        sum(done[vid]['arrival_s'] - cohort[vid] for vid in done)
        + sum(END_S - cohort[vid] for vid in missing)
    ) / n
    all_demand_complete = (
        int(row['departed_4200']) == EXPECTED_ALL_DEMAND
        and int(row['arrived_4200']) == EXPECTED_ALL_DEMAND
        and int(row['remaining_4200']) == 0
        and int(row['teleports_4200']) == 0
        and int(row['completed_trips']) == EXPECTED_ALL_DEMAND
    )
    rankable = (c == n and all_demand_complete)
    return {
        'config_id': config_id,
        'family': row['family'],
        'source_grid': source,
        'demand_seed': seed,
        'route_sha256': row['route_sha256'],
        'tripinfo_sha256': sha256(path),
        'reference_tripinfo_sha256': ref_xml_sha,
        'cohort_demanded': n,
        'cohort_completed': c,
        'cohort_not_completed_by_4200': n - c,
        'cohort_completion_rate': round(c / n, 12),
        'cohort_completed_waiting_s_DESCRIPTIVE': waiting,
        'cohort_restricted_scheduled_to_arrival_s': restricted,
        'full_demand_departed': int(row['departed_4200']),
        'full_demand_arrived': int(row['arrived_4200']),
        'full_demand_not_inserted': EXPECTED_ALL_DEMAND - int(row['departed_4200']),
        'full_demand_remaining': int(row['remaining_4200']),
        'full_demand_teleports': int(row['teleports_4200']),
        'xml_unfinished_written': len(xml_unfinished),
        'waiting_ranking_eligible': rankable,
        'missing_vehicle_ids_sample': missing[:5],
    }


# Populated after first complete reference tripinfo is loaded. Used to verify
# that planned departure times are controller independent even for incomplete runs.
reference_all_schedule = {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help='One validation seed and 2 policies only')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    base = root / '04_Experiments' / 'multi_agent_design'
    outdir = base / 'formal_preflight'
    grid = load_grid(base)
    print('=' * 95)
    print('STEP 5.20c — NONCOMPLETION / RIGHT-CENSORING METRIC AUDIT (VALIDATION ONLY)')
    print('=' * 95)
    config_ids = sorted({name for name, seed in grid})
    if not args.smoke and len(config_ids) != 14:
        raise AssertionError(f'Expected 14 configurations, got {len(config_ids)}')
    seeds = (62002,) if args.smoke else SEEDS
    references = {}
    for seed in seeds:
        refrow, refpath, _ = grid[(REFERENCE_ID, seed)]
        completed, _ = read_trips(refpath)
        reference_all_schedule[seed] = {vid: trip['scheduled_s'] for vid, trip in completed.items()}
        references[seed] = get_reference(grid, seed)
    ids = (REFERENCE_ID, 'FT_15_10') if args.smoke else tuple(config_ids)
    results = []
    for cid in ids:
        for seed in seeds:
            if (cid, seed) not in grid:
                raise AssertionError(f'Missing validation configuration/seed {cid} {seed}')
            results.append(evaluate(grid, references[seed], cid, seed))
    for row in results:
        print(f'{row["config_id"]:12s} seed={row["demand_seed"]} '
              f'cohort={row["cohort_completed"]}/{row["cohort_demanded"]} '
              f'waiting_completed={row["cohort_completed_waiting_s_DESCRIPTIVE"]!s:>9} '
              f'restricted_scheduled_to_arrival={row["cohort_restricted_scheduled_to_arrival_s"]:9.2f}s '
              f'rankable={row["waiting_ranking_eligible"]}')
    if args.smoke:
        assert results[0]['waiting_ranking_eligible'], 'Expected complete reference'
        assert not results[1]['waiting_ranking_eligible'], 'Expected incomplete FT_15_10 62002'
        assert results[1]['cohort_not_completed_by_4200'] > 0
        print('PASS: incomplete controller cannot enter completed-trip-waiting ranking')
        print('PASS: missing cohort vehicles contribute to restricted exposure, never zero waiting')
        print('Held-out test files accessed: NO')
        print('STEP 5.20c SMOKE COMPLETED (NO FINAL METRIC FREEZE)')
        return
    if len(results) != 14 * 3:
        raise AssertionError('Incomplete validation audit grid')
    for cid in config_ids:
        if sorted(r['demand_seed'] for r in results if r['config_id'] == cid) != list(SEEDS):
            raise AssertionError(f'Incomplete validation seed grid: {cid}')
    eligible = sorted(cid for cid in config_ids if all(
        r['waiting_ranking_eligible'] for r in results if r['config_id'] == cid))
    if eligible != ['FT_10_10', 'MP_H0p20']:
        raise AssertionError(f'Unexpected eligible list: {eligible}')
    ft = [r for r in results if r['config_id'] == 'FT_10_10']
    mp = [r for r in results if r['config_id'] == 'MP_H0p20']
    if not all(r['waiting_ranking_eligible'] for r in ft + mp):
        raise AssertionError('Selected baselines no longer eligible')
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / 'unfinished_vehicle_metric_audit_validation.csv'
    fields = [k for k in results[0] if k != 'missing_vehicle_ids_sample']
    with csv_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in fields})
    contract = {
        'status': 'NONCOMPLETION_METRIC_CONTRACT_CANDIDATE_VALIDATION_ONLY',
        'selected_baselines': {'FIXED_TIME': 'FT_10_10', 'SIGNED_PHASE_MP': 'MP_H0p20'},
        'warmup_s': 300,
        'scheduled_departure_cohort': '[300,3600)',
        'cohort_duration_s': 3300,
        'horizon_s': 4200,
        'reference_universe_method_validation_only': 'Complete FT_10_10 validation tripinfo IDs, scheduled time=depart-departDelay; matched by seed and route hash',
        'primary_completed_trip_waiting_s': 'Mean waitingTime among cohort trips arrived by horizon. CONDITIONAL on completion; rank only if ALL demanded vehicles arrived and zero teleport.',
        'ranking_guard': 'Noncompletion or teleport -> INELIGIBLE for waiting-time ranking; never use a low completed-trip mean to claim superiority.',
        'mandatory_demand_accounting': 'Report full-demand demanded, departed/inserted, arrived, not-inserted, remaining, teleport; report cohort demanded, completed, missing. Cohort-level inserted counts unavailable from arrival-only tripinfo.',
        'mandatory_secondary_sensitivity_metric': 'Horizon-restricted mean scheduled-to-arrival seconds: for completed (arrival - scheduled departure), for not completed (4200 - scheduled departure). Right-censored lower bound on unrestricted full journey duration, NOT waitingTime, NOT zero-imputation.',
        'teleport_caution': 'Teleports counted as an adverse outcome; restrict arrival-time interpretation if teleport could alter an individual trip. Controller with teleport is waiting-ranking-ineligible.',
        'simulation_specific_warning': 'SUMO 4x scaling creates expanded IDs; a complete validation reference provides them here. For final test, fix a policy-independent expanded-demand vehicle-ID/scheduled-depart manifest BEFORE first held-out test evaluation, not from results of a chosen controller.',
        'additional_logging_required': 'Enable per-depart/per-arrival/teleport tracking and unfinished/uninserted diagnostics to separate cohort non-inserted vs in-network at cutoff. Default arrival-only tripinfo is insufficient.',
        'eligible_validation_configs': eligible,
        'selected_baseline_mean_per_seed_waiting_s': {
            'FT_10_10': mean(r['cohort_completed_waiting_s_DESCRIPTIVE'] for r in ft),
            'MP_H0p20': mean(r['cohort_completed_waiting_s_DESCRIPTIVE'] for r in mp),
        },
        'n_validation_runs_audited': len(results),
        'test_files_accessed': False,
        'frozen_formal_protocol': False,
    }
    json_path = outdir / 'noncompletion_metric_contract_CANDIDATE_v1.json'
    json_path.write_text(json.dumps(contract, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('PASS: 42 validation runs audited on reference scheduled-departure cohorts')
    print(f'PASS: waiting-ranking eligible configurations: {eligible}')
    print('PASS: incomplete runs flagged, and noncompletion sensitivity metric computed')
    print('Saved:', csv_path)
    print('Saved:', json_path)
    print('Held-out test files accessed: NO')
    print('Formal metric/protocol freeze: NOT YET (independent test demand manifest / logging pending)')
    print('STEP 5.20c NONCOMPLETION AUDIT COMPLETED')


if __name__ == '__main__':
    main()
