"""STEP 5.20l: read-only, vehicle-level paired retrospective diagnostic of validation 62002.

Run from . (Windows CMD):
  .\\.venv\\Scripts\\python.exe tests\\diagnose_validation_62002_vehicle_pairs.py --self-test
  .\\.venv\\Scripts\\python.exe tests\\diagnose_validation_62002_vehicle_pairs.py --dry-run
  .\\.venv\\Scripts\\python.exe tests\\diagnose_validation_62002_vehicle_pairs.py

REQUIREMENTS: keep Step 5.20k diagnose_beta_validation_failures.py in tests/.
READ-ONLY INPUTS: 54 frozen validation run JSONs, their hashed tripinfo XMLs,
Step 5.20j frozen beta-selection result, and Step 5.20d validation 62002
route-derived cohort CSV. Does NOT access train/test routes, run SUMO, retrain,
change beta selection, or use completed-only waiting for selection.
OUTPUT: new folder formal_preflight/beta_failure_vehicle_audit_v1 (never overwrite).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

import diagnose_beta_validation_failures as prev

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / '04_Experiments' / 'multi_agent_design'
COHORT_PATH = BASE / 'formal_preflight' / 'route_cohorts_v1' / 'validation_seed62002_scheduled_cohort.csv'
OUT = BASE / 'formal_preflight' / 'beta_failure_vehicle_audit_v1'
DEMAND = 62002
HORIZON = 4200.0
EXPECTED_COHORT = 1200
EXPECTED_FLEET = 1312
BINS = list(range(300, 3601, 300))


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_cohort():
    require(COHORT_PATH.is_file(), f'Missing policy-independent cohort: {COHORT_PATH}')
    cohort, all_ids = {}, set()
    with COHORT_PATH.open('r', encoding='utf-8-sig', newline='') as fh:
        for row in csv.DictReader(fh):
            vid = row['vehicle_id']
            require(vid and vid not in all_ids, f'Duplicate cohort ID: {vid}')
            all_ids.add(vid)
            scheduled = float(row['scheduled_depart_s'])
            require(math.isfinite(scheduled) and 0 <= scheduled < 3600,
                    f'Invalid scheduled departure: {vid}')
            flag = row['in_cohort'].strip().lower()
            require(flag in ('true', 'false', '0', '1'), f'Invalid in_cohort: {vid}')
            in_cohort = flag in ('true', '1')
            require(in_cohort == (300 <= scheduled < 3600),
                    f'Cohort boundary mismatch: {vid}')
            if in_cohort:
                cohort[vid] = scheduled
    require(len(all_ids) == EXPECTED_FLEET and len(cohort) == EXPECTED_COHORT,
            f'Incorrect source universe: fleet={len(all_ids)}, cohort={len(cohort)}')
    return cohort, all_ids


def read_trip(path: Path, fleet_ids: set[str], required_hash: str) -> dict:
    require(path.is_file() and sha256(path) == required_hash,
            f'Tripinfo changed since frozen validation: {path.name}')
    complete = {}
    for _event, el in ET.iterparse(path, events=('end',)):
        if el.tag != 'tripinfo':
            continue
        vid = el.get('id')
        require(vid in fleet_ids and vid not in complete,
                f'Unknown/duplicate completed vehicle: {vid}: {path.name}')
        arrival = float(el.attrib['arrival'])
        depart = float(el.attrib['depart'])
        delay = float(el.attrib['departDelay'])
        waiting = float(el.attrib['waitingTime'])
        travel = float(el.attrib['duration'])
        require(all(math.isfinite(n) for n in (arrival, depart, delay, waiting, travel))
                and 0 <= arrival <= HORIZON + .01 and waiting >= 0 and travel >= 0,
                f'Invalid TripInfo time in {vid}')
        complete[vid] = {'arrival': arrival, 'waiting': waiting,
                         'duration': travel, 'scheduled_from_trip': depart - delay}
        el.clear()
    return complete


def outcomes(qp, qpn, scheduled, horizon=HORIZON):
    """Return policy-agnostic, paired status and restricted exposure.

    Restricted exposure is (arrival_if_completed_else_horizon)-scheduled.
    It is a lower bound for *scheduled-to-arrival* time if unfinished and
    must never be treated as completed-trip waiting time or exact travel time.
    """
    a_done, b_done = qp is not None, qpn is not None
    status = ('both_completed' if a_done and b_done else
              'QP_only_completed' if a_done else
              'QPN_only_completed' if b_done else 'neither_completed')
    a_exposure = (qp['arrival'] if a_done else horizon) - scheduled
    b_exposure = (qpn['arrival'] if b_done else horizon) - scheduled
    return status, a_exposure, b_exposure, b_exposure - a_exposure


def bin_start(scheduled: float) -> int:
    require(300 <= scheduled < 3600, f'Out-of-cohort departure {scheduled}')
    return int((scheduled - 300) // 300) * 300 + 300


def aggregate(rows, trip_reader, cohort):
    """Run same logic on production or synthetic data; pure metric core."""
    bykey = {(round(float(r['beta']), 2), int(r['training_seed']), r['variant']): r
             for r in rows if r['validation_demand_seed'] == DEMAND}
    require(len(bykey) == 18, 'Expected exactly 18 unique validation62002 results')
    pair_rows, vehicle_rows = [], []
    failed_vehicle_rows, bin_rows = [], []
    unfinished_freq = Counter()
    failure_n = 0
    for beta in prev.BETAS:
        for seed in prev.TRAIN_SEEDS:
            a = bykey[(beta, seed, 'PPO-QP')]
            b = bykey[(beta, seed, 'PPO-QPN')]
            ra, rb = trip_reader(a), trip_reader(b)
            require(len(ra) == a['arrived_4200'] and len(rb) == b['arrived_4200'],
                    'Inconsistent TripInfo arrival count')
            require(sum(vid in ra for vid in cohort) == a['cohort_completed'] and
                    sum(vid in rb for vid in cohort) == b['cohort_completed'],
                    'Inconsistent cohort completion count')
            counts = Counter()
            bin_counts = defaultdict(Counter)
            gap_sum = 0.0
            for vid, scheduled in cohort.items():
                x, y = ra.get(vid), rb.get(vid)
                for t in (x, y):
                    if t is not None:
                        require(abs(t['scheduled_from_trip'] - scheduled) <= 0.035,
                                f'Scheduled-depart mismatch: {vid}')
                status, ax, bx, gap = outcomes(x, y, scheduled)
                counts[status] += 1
                bucket = bin_start(scheduled)
                bin_counts[bucket][status] += 1
                gap_sum += gap
                if not a['waiting_ranking_eligible'] or not b['waiting_ranking_eligible']:
                    rec = {
                        'beta': f'{beta:.2f}', 'training_seed': seed,
                        'vehicle_id': vid, 'source_vehicle_id': vid.rsplit('.', 1)[0]
                        if vid.rsplit('.', 1)[-1] in ('1', '2', '3') else vid,
                        'scheduled_depart_s': scheduled,
                        'scheduled_depart_bin': f'{bucket}-{bucket + 300}',
                        'paired_completion_status': status,
                        'QP_arrival_s': '' if x is None else x['arrival'],
                        'QPN_arrival_s': '' if y is None else y['arrival'],
                        'QP_restricted_s': round(ax, 5),
                        'QPN_restricted_s': round(bx, 5),
                        'QPN_minus_QP_restricted_s_DESCRIPTIVE': round(gap, 5),
                    }
                    failed_vehicle_rows.append(rec)
                    if x is None or y is None:
                        unfinished_freq[vid] += 1
            require(sum(counts.values()) == EXPECTED_COHORT, 'Unmatched cohort vehicle')
            require(counts['both_completed'] + counts['QP_only_completed'] == a['cohort_completed'],
                    'QP matched count mismatch')
            require(counts['both_completed'] + counts['QPN_only_completed'] == b['cohort_completed'],
                    'QPN matched count mismatch')
            pair_rows.append({
                'beta': f'{beta:.2f}', 'training_seed': seed,
                'validation_demand_seed': DEMAND,
                'QP_eligible': bool(a['waiting_ranking_eligible']),
                'QPN_eligible': bool(b['waiting_ranking_eligible']),
                'QP_arrived_all_1312': a['arrived_4200'],
                'QPN_arrived_all_1312': b['arrived_4200'],
                'QP_teleports': a['teleports_4200'],
                'QPN_teleports': b['teleports_4200'],
                'both_completed_cohort': counts['both_completed'],
                'QP_only_completed_cohort': counts['QP_only_completed'],
                'QPN_only_completed_cohort': counts['QPN_only_completed'],
                'neither_completed_cohort': counts['neither_completed'],
                'mean_QPN_minus_QP_restricted_s_DESCRIPTIVE': round(gap_sum / EXPECTED_COHORT, 5),
            })
            for bucket in BINS[:-1]:
                n = bin_counts[bucket]
                bin_rows.append({
                    'beta': f'{beta:.2f}', 'training_seed': seed,
                    'scheduled_depart_bin': f'{bucket}-{bucket+300}',
                    'both_completed': n['both_completed'],
                    'QP_only_completed': n['QP_only_completed'],
                    'QPN_only_completed': n['QPN_only_completed'],
                    'neither_completed': n['neither_completed'],
                    'cohort_count': sum(n.values()),
                })
            failure_n += int(not a['waiting_ranking_eligible']) + int(not b['waiting_ranking_eligible'])
    require(len(pair_rows) == 9 and len(bin_rows) == 99, 'Unexpected pair/bin count')
    require(failure_n == 10, f'Unexpected validation 62002 failure count {failure_n}')
    freq = [{'vehicle_id': vid,
             'not_completed_in_failed_paired_runs': cnt,
             'scheduled_depart_s': cohort[vid]}
            for vid, cnt in sorted(unfinished_freq.items(), key=lambda item: (-item[1], item[0]))]
    return pair_rows, bin_rows, failed_vehicle_rows, freq


def write_csv(path: Path, rows: list[dict]) -> None:
    require(rows, f'Empty output: {path.name}')
    require(not path.exists(), f'Refuse to overwrite: {path}')
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def self_test():
    a = {'arrival': 600}
    b = {'arrival': 950}
    for left, right, expected in [
        (a, b, 'both_completed'), (a, None, 'QP_only_completed'),
        (None, b, 'QPN_only_completed'), (None, None, 'neither_completed'),
    ]:
        label, ax, bx, diff = outcomes(left, right, 350)
        require(label == expected and math.isclose(diff, bx-ax), 'Bad paired outcomes')
    require(bin_start(300) == 300 and bin_start(599.999) == 300 and
            bin_start(600) == 600 and bin_start(3599.999) == 3300,
            'Incorrect 300-second demand bins')
    # Explicitly test that worse completion still yields a finite, descriptive lower bound.
    status, ax, bx, diff = outcomes({'arrival': 500}, None, 300)
    require(status == 'QP_only_completed' and bx == 3900 and diff == 3700,
            'Censoring lower bound regression')
    print('PASS: matched-vehicle 4-state completion classification and 300s departure bins')
    print('PASS: unfinished vehicle horizon exposure is a LOWER BOUND, not waiting time')
    print('PASS: self-test reads no project files and writes no files')
    print('STEP 5.20l SELF-TEST COMPLETED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    print('='*93)
    print('STEP 5.20l — PAIRED VEHICLE OUTCOMES ON HARD VALIDATION 62002 (READ ONLY)')
    print('='*93)
    if args.self_test:
        return self_test()

    rows, selection = prev.audit_rows()
    require(selection['status'] == 'NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT'
            and selection['selected_beta'] is None, 'Original beta STOP status changed')
    require(sum(not r['waiting_ranking_eligible'] for r in rows) == 10,
            'Unexpected failure count in frozen validation')
    cohort, fleet_ids = read_cohort()
    cohort_hash = sha256(COHORT_PATH)
    selected = [r for r in rows if r['validation_demand_seed'] == DEMAND]
    require(all(r['cohort_csv_sha256'] == cohort_hash for r in selected),
            'Cohort CSV changed since validation')
    cache = {}

    def trip_reader(row):
        rid = row['run_id']
        if rid not in cache:
            path = prev.TRIPS / (rid + '.xml')
            cache[rid] = read_trip(path, fleet_ids, row['tripinfo_sha256'])
        return cache[rid]

    pairs, bins, details, freq = aggregate(selected, trip_reader, cohort)
    print('PASS: 54/54 validation JSON/TripInfo hashes verified by Step 5.20k logic')
    print('PASS: route-derived 62002 cohort=1200/1312; cohort SHA256 verified')
    print('PAIRED VALIDATION 62002:')
    for p in pairs:
        print(f'  beta={p["beta"]} seed={p["training_seed"]:2d} | '
              f'QP arrived={p["QP_arrived_all_1312"]:4d} tele={p["QP_teleports"]:3d} | '
              f'QPN arrived={p["QPN_arrived_all_1312"]:4d} tele={p["QPN_teleports"]:3d} | '
              f'QP_only={p["QP_only_completed_cohort"]:3d} '
              f'QPN_only={p["QPN_only_completed_cohort"]:3d} '
              f'neither={p["neither_completed_cohort"]:3d}')
    print('Failed-run vehicle details:', len(details), '| recurrent unfinished IDs:', len(freq))
    print('Top recurrent unfinished IDs (descriptive; no spatial attribution):')
    for r in freq[:10]:
        print(f'  {r["vehicle_id"]}: {r["not_completed_in_failed_paired_runs"]} '
              f'failed pairs, scheduled={r["scheduled_depart_s"]:.2f}s')
    if args.dry_run:
        print('DRY RUN: no files written; beta remains unselected; held-out test untouched')
        print('STEP 5.20l DRY-RUN COMPLETED')
        return
    require(not OUT.exists(), f'Output already exists; refusing overwrite: {OUT}')
    OUT.mkdir(parents=True, exist_ok=False)
    write_csv(OUT / 'matched_QP_QPN_validation62002_v1.csv', pairs)
    write_csv(OUT / 'departure_bins_62002_v1.csv', bins)
    write_csv(OUT / 'vehicle_outcomes_in_failed_pairs_62002_v1.csv', details)
    if freq:
        write_csv(OUT / 'recurrent_unfinished_vehicle_ids_62002_v1.csv', freq)
    summary = {
        'status': 'POST_HOC_DIAGNOSTIC_ONLY_NO_BETA_RESELECTION',
        'selected_beta': None,
        'original_selection_status': selection['status'],
        'validation_demand_seed': DEMAND,
        'validation_sumoseed': 2028,
        'matched_variant_pairs': len(pairs),
        'failed_validation_runs': 10,
        'cohort_size_each_run': len(cohort),
        'total_all_demand': len(fleet_ids),
        'failed_pair_vehicle_records': len(details),
        'recurrent_unfinished_vehicle_ids': len(freq),
        'cohort_csv_sha256': cohort_hash,
        'frozen_selection_sha256': sha256(prev.SELECTION),
        'analysis_cautions': [
            'Retrospective, descriptive only; does not establish causality.',
            'Unfinished records use horizon minus route-scheduled departure as a lower bound, NOT waiting time.',
            'No spatial link or junction attribution possible from summary and TripInfo alone.',
            'QP/QPN differences may interact with beta, training seed, and hard-demand scenario.',
            'Do not exclude validation62002, reselect beta, or view held-out test outcomes.',
        ],
        'held_out_test_accessed': False,
    }
    (OUT / 'analysis_metadata_v1.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print('Saved:', OUT)
    print('Selected common beta: None (UNCHANGED); held-out test routes/outcomes accessed: NO')
    print('STEP 5.20l PAIRED VEHICLE DIAGNOSTIC COMPLETED')


if __name__ == '__main__':
    main()
