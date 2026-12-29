"""Step 5.20a: read-only cohort audit for the TWO selected validation baselines.

Run from project root (Windows CMD):
  python tests/audit_formal_cohort_validation.py

No SUMO run, no train/test route access, no baseline retuning.
Inputs: baseline_candidates_provisional_v2.json, validation CSVs and tripinfo XML.
Outputs are CANDIDATE protocol/metrics, NOT final protocol freeze.
"""
from __future__ import annotations

from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / '04_Experiments' / 'multi_agent_design'
PREFLIGHT = BASE / 'formal_preflight'
LOCK = PREFLIGHT / 'baseline_candidates_provisional_v2.json'
INPUT_CSVS = {
    'v1': BASE / 'baseline_validation_v1' / 'validation_runs.csv',
    'v2_ft_supplementary': BASE / 'baseline_validation_v2_diagnostic' / 'extra_ft_runs.csv',
}
TRIP_DIRS = {
    'v1': BASE / 'baseline_validation_v1' / 'tripinfo',
    'v2_ft_supplementary': BASE / 'baseline_validation_v2_diagnostic' / 'tripinfo',
}
OUT_CSV = PREFLIGHT / 'cohort_validation_selected_baselines.csv'
OUT_JSON = PREFLIGHT / 'cohort_protocol_CANDIDATE_v1.json'
SEEDS = (62001, 62002, 62003)
EXPECTED = 1312
WARMUP_END_S = 300.0
# All source demand is scheduled in [0, 3600], and actual runs end at 4200.
# Defining a cohort in [300, 3600) gives 3300 s of scheduled departures.
COHORT_END_S = 3600.0
CLEARING_END_S = 4200.0


def file_sha(path: Path) -> str:
    h = sha256()
    with path.open('rb') as fp:
        for part in iter(lambda: fp.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def read_csv_index(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    return {(r['config_id'], int(r['demand_seed'])): r for r in records}


def read_trips(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(
            f'Missing validation tripinfo: {path}\n'
            'This script only reads previously generated validation output. '
            'Do not substitute test files.'
        )
    trips = {}
    # Iterparse is friendly to large XML tripinfo files.
    for _event, el in ET.iterparse(path, events=('end',)):
        if el.tag != 'tripinfo':
            continue
        att = el.attrib
        vid = att['id']
        if vid in trips:
            raise ValueError(f'Duplicate vehicle ID {vid!r} in {path}')
        required = ('depart', 'departDelay', 'arrival', 'waitingTime', 'duration', 'timeLoss')
        missing = [k for k in required if k not in att]
        if missing:
            raise ValueError(f'Missing tripinfo attrs {missing}: {vid}, {path}')
        depart = float(att['depart'])
        delay = float(att['departDelay'])
        # TripInfo 'depart' is actual insertion and departDelay is delay relative
        # to the planned/scheduled departure. SUMO writes these to 2 decimals.
        planned = round(depart - delay, 2)
        trips[vid] = {
            'scheduled_depart_s': planned,
            'actual_depart_s': depart,
            'arrival_s': float(att['arrival']),
            'depart_delay_s': delay,
            'waiting_s': float(att['waitingTime']),
            'travel_s': float(att['duration']),
            'time_loss_s': float(att['timeLoss']),
        }
        el.clear()
    return trips


def summarize_tripinfo(trips: dict) -> tuple[dict, dict]:
    cohort = {
        vid: t for vid, t in trips.items()
        if WARMUP_END_S <= t['scheduled_depart_s'] < COHORT_END_S
    }
    warm = sum(t['scheduled_depart_s'] < WARMUP_END_S for t in trips.values())
    post = sum(t['scheduled_depart_s'] >= COHORT_END_S for t in trips.values())

    def m(key: str) -> float:
        return mean(t[key] for t in cohort.values()) if cohort else float('nan')

    return {
        'tripinfo_total_completed_4200': len(trips),
        'warmup_scheduled_depart_count': warm,
        'cohort_scheduled_depart_count': len(cohort),
        'post_cohort_scheduled_depart_count': post,
        'cohort_arrived_by_3600': sum(t['arrival_s'] <= COHORT_END_S for t in cohort.values()),
        'cohort_arrived_by_4200': sum(t['arrival_s'] <= CLEARING_END_S for t in cohort.values()),
        'cohort_mean_waiting_s': m('waiting_s'),
        'cohort_mean_travel_s': m('travel_s'),
        'cohort_mean_time_loss_s': m('time_loss_s'),
        'cohort_mean_depart_delay_s': m('depart_delay_s'),
        'cohort_p95_waiting_s': p95([t['waiting_s'] for t in cohort.values()]),
    }, cohort


def p95(values: list[float]) -> float:
    if not values:
        return float('nan')
    values = sorted(values)
    i = 0.95 * (len(values) - 1)
    lo = int(i)
    hi = min(len(values) - 1, lo + 1)
    return values[lo] + (values[hi] - values[lo]) * (i - lo)


def check_cohorts_match(a: dict, b: dict, seed: int):
    if a.keys() != b.keys():
        missing_a = sorted(b.keys() - a.keys())[:5]
        missing_b = sorted(a.keys() - b.keys())[:5]
        raise AssertionError(
            f'Incomplete cross-controller cohort at seed {seed}: '
            f'FT missing {missing_a}, MP missing {missing_b}'
        )
    diffs = [(vid, a[vid]['scheduled_depart_s'], b[vid]['scheduled_depart_s'])
             for vid in a if a[vid]['scheduled_depart_s'] != b[vid]['scheduled_depart_s']]
    if diffs:
        raise AssertionError(f'Scheduled depart mismatch at seed {seed}: {diffs[:5]}')


def main():
    print('=' * 90)
    print('STEP 5.20a — VALIDATION COHORT AUDIT (READ-ONLY; NOT FINAL FREEZE)')
    print('=' * 90)
    if not LOCK.is_file():
        raise FileNotFoundError(LOCK)
    candidate = json.loads(LOCK.read_text(encoding='utf-8'))
    selected = candidate['selected']
    if set(selected) != {'FIXED_TIME', 'SIGNED_PHASE_MP'}:
        raise AssertionError(f'Unexpected selected families: {sorted(selected)}')
    if tuple(candidate['validation_demand_seeds']) != SEEDS:
        raise AssertionError('Selected baselines use unexpected validation seeds')
    if int(candidate['sumo_seed']) != 2028 or float(candidate['demand_scale']) != 4.0:
        raise AssertionError('Selected baselines have a different simulator configuration')
    if int(candidate['episode_end_s']) != CLEARING_END_S:
        raise AssertionError('Selected baselines were not run to clearing end')
    indexes = {key: read_csv_index(path) for key, path in INPUT_CSVS.items()}
    records = []
    comparisons = {}
    input_hashes = {'baseline_selection_json': file_sha(LOCK)}
    for family, chosen in selected.items():
        if not chosen['eligible']:
            raise AssertionError(f'Selected baseline {family} is not eligible in provisional audit')
        cid = chosen['config_id']
        source = chosen['source_grid']
        if source not in TRIP_DIRS:
            raise ValueError(f'Unknown source grid {source}')
        for seed in SEEDS:
            row = indexes[source].get((cid, seed))
            if row is None:
                raise ValueError(f'Missing validation CSV row for {cid}, seed {seed}')
            if row['demand_split'] != 'validation' or int(row['sumo_seed']) != 2028:
                raise AssertionError(f'Non-validation or simulator mismatch: {cid} {seed}')
            if any(int(row[k]) != expected for k, expected in (
                ('arrived_4200', EXPECTED), ('departed_4200', EXPECTED),
                ('completed_trips', EXPECTED), ('remaining_4200', 0),
                ('teleports_4200', 0)
            )):
                raise AssertionError(f'Not a fully completed, no-teleport run: {cid} {seed}')
            trip_path = TRIP_DIRS[source] / f'tripinfo_{cid}_validation_{seed}.xml'
            trips = read_trips(trip_path)
            if len(trips) != EXPECTED:
                raise AssertionError(f'Unexpected XML trip count: {cid} {seed}: {len(trips)}')
            summary, cohort = summarize_tripinfo(trips)
            if summary['cohort_arrived_by_4200'] != len(cohort):
                raise AssertionError(f'Cohort not fully completed by 4200: {cid} {seed}')
            if summary['warmup_scheduled_depart_count'] + len(cohort) + summary['post_cohort_scheduled_depart_count'] != EXPECTED:
                raise AssertionError('Invalid departure-cohort partition')
            # Confirm we reproduce previously logged all-completed mean before
            # altering the inclusion criterion.
            full_wait = mean(t['waiting_s'] for t in trips.values())
            if abs(full_wait - float(row['mean_waiting_s'])) > 0.0001:
                raise AssertionError(
                    f'Tripinfo/CSV mismatch for {cid} {seed}: '
                    f'{full_wait} versus {row["mean_waiting_s"]}'
                )
            comparisons[(family, seed)] = cohort
            records.append({
                'family': family, 'config_id': cid, 'demand_seed': seed,
                'route_sha256': row['route_sha256'],
                'tripinfo_sha256': file_sha(trip_path),
                'completed_4200': int(row['arrived_4200']),
                'remaining_4200': int(row['remaining_4200']),
                'teleports_4200': int(row['teleports_4200']),
                'legacy_mean_waiting_s': full_wait,
                **summary,
            })
    for seed in SEEDS:
        check_cohorts_match(comparisons[('FIXED_TIME', seed)],
                            comparisons[('SIGNED_PHASE_MP', seed)], seed)
    print('PASS: all 6 selected-baseline tripinfo XML files match validation CSVs')
    print('PASS: same scheduled-departure vehicle IDs and times for paired controllers')
    print('PASS: each selected baseline completes all 1312 vehicles, zero teleport')
    print(f'Cohort rule: {WARMUP_END_S:.0f} <= scheduled_depart < {COHORT_END_S:.0f} s; observe to {CLEARING_END_S:.0f} s')
    for seed in SEEDS:
        rows = {r['family']: r for r in records if r['demand_seed'] == seed}
        ft, mp = rows['FIXED_TIME'], rows['SIGNED_PHASE_MP']
        diff = mp['cohort_mean_waiting_s'] - ft['cohort_mean_waiting_s']
        print(f'  seed {seed} | cohort={ft["cohort_scheduled_depart_count"]:4d} | '
              f'FT waiting={ft["cohort_mean_waiting_s"]:8.3f}s | '
              f'MP waiting={mp["cohort_mean_waiting_s"]:8.3f}s | '
              f'MP-FT={diff:+8.3f}s')
    means = {f: mean(r['cohort_mean_waiting_s'] for r in records if r['family'] == f)
             for f in selected}
    print('Mean of per-seed cohort waiting [validation only]: '
          f'FT={means["FIXED_TIME"]:.3f}s; MP={means["SIGNED_PHASE_MP"]:.3f}s')
    PREFLIGHT.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    report = {
        'status': 'COHORT_CANDIDATE_VALIDATION_ONLY_NOT_FINAL_PROTOCOL',
        'timeline_seconds': {
            'warmup': [0, 300],
            'scheduled_departure_measurement': '[300,3600)',
            'departure_measurement_duration_s': 3300,
            'clearing_to_s': 4200,
        },
        'cohort_rule': '300 <= round(tripinfo.depart - tripinfo.departDelay, 2) < 3600',
        'cohort_rationale': 'Match same scheduled-departure vehicle IDs across controllers; '
                            'do not select based on actual departure or arrival.',
        'primary_metric_candidate': 'Mean completed-trip waitingTime for scheduled-departure cohort, '
                                    'paired by exact vehicle IDs; only interpretable as '
                                    'comparable when completion is equivalent.',
        'co_primary_reporting': 'completed/inserted/demanded, unfinished/uninserted, '
                                'teleport counts; report arrival by 3600 and by 4200',
        'full_completion_confirmed_for_selected_validation_baselines': True,
        'selected': {f: selected[f]['config_id'] for f in selected},
        'mean_of_seed_means_waiting_s': means,
        'metrics_by_run': records,
        'input_sha256': input_hashes,
        'verification': 'selected validation tripinfo and summary cross-check; '
                        'test routes never opened',
        'critical_limitations': [
            'Actual departure minus departDelay reconstructs scheduled departure '
            'from completed TripInfo; uninserted vehicles produce no TripInfo and '
            'need route/summary-based accounting.',
            'When a policy has unfinished/teleported vehicles, completed-trip averages '
            'are selection-biased and may not support performance rankings.',
            'Existing runs end at 4200: [300,3600) is a 3300-second demand cohort, '
            'NOT a 3600-second monitoring window after warm-up.',
            'Fixed-Time grid was expanded adaptively using validation.',
            'Not a final freeze of lane-level queue metrics or action/reward definitions.',
        ],
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('Saved:', OUT_CSV)
    print('Saved:', OUT_JSON)
    print('Held-out test files read: NO')
    print('STEP 5.20a COHORT AUDIT COMPLETED')


if __name__ == '__main__':
    main()
