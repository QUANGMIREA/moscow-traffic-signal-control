"""Step 5.19d: recompute provisional baseline selections from validation CSVs.

Place in tests/. Uses ONLY previous validation summaries/runs (no test files).
Never overwrites v1/v2 validation results. This is NOT final protocol freeze.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / '04_Experiments' / 'multi_agent_design'
INPUTS = {
    'v1': BASE / 'baseline_validation_v1' / 'validation_runs.csv',
    'v2_ft_supplementary': BASE / 'baseline_validation_v2_diagnostic' / 'extra_ft_runs.csv',
}
OUT = BASE / 'formal_preflight' / 'baseline_candidates_provisional_v2.json'
SEEDS = {62001, 62002, 62003}
EXPECTED_VEHICLES = 1312


def sha(path):
    h = sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def load_csv(path, source):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f'Empty input file: {path}')
    return [(source, row) for row in rows]


def main():
    records = []
    for source, path in INPUTS.items():
        records.extend(load_csv(path, source))

    grouped = defaultdict(list)
    for source, row in records:
        config_id = row['config_id']
        seed = int(row['demand_seed'])
        if seed not in SEEDS:
            raise RuntimeError(f'Unexpected validation seed: {seed}')
        if row['demand_split'] != 'validation':
            raise RuntimeError(f'Non-validation record: {config_id}')
        if int(row['sumo_seed']) != 2028:
            raise RuntimeError(f'Wrong SUMO seed: {config_id}, {seed}')
        if row['family'] not in ('FIXED_TIME', 'SIGNED_PHASE_MP'):
            raise RuntimeError(f'Unexpected policy family: {row["family"]}')
        grouped[config_id].append((source, row))

    summary = []
    for config_id, items in sorted(grouped.items()):
        sources = {source for source, _ in items}
        seeds = [int(r['demand_seed']) for _, r in items]
        if set(seeds) != SEEDS or len(seeds) != 3:
            raise RuntimeError(f'Incomplete or duplicate seeds: {config_id}: {seeds}')
        if len(sources) != 1:
            raise RuntimeError(f'Configuration occurs in both grids: {config_id}')
        rows = [r for _, r in items]
        family = rows[0]['family']
        if any(r['family'] != family for r in rows):
            raise RuntimeError(f'Mixed families: {config_id}')
        if len({r['route_sha256'] for r in rows}) != 3:
            raise RuntimeError(f'Demand files not distinct: {config_id}')
        eligible = all(
            int(r['arrived_4200']) == EXPECTED_VEHICLES
            and int(r['remaining_4200']) == 0
            and int(r['teleports_4200']) == 0
            and int(r['completed_trips']) == EXPECTED_VEHICLES
            for r in rows
        )
        summary.append({
            'config_id': config_id,
            'family': family,
            'source_grid': next(iter(sources)),
            'eligible': eligible,
            'green0_s': int(rows[0]['green0']) if rows[0]['green0'] else None,
            'green2_s': int(rows[0]['green2']) if rows[0]['green2'] else None,
            'hysteresis': float(rows[0]['hysteresis']) if rows[0]['hysteresis'] else None,
            'mean_waiting_s': mean(float(r['mean_waiting_s']) for r in rows),
            'mean_travel_s': mean(float(r['mean_travel_s']) for r in rows),
            'mean_time_loss_s': mean(float(r['mean_time_loss_s']) for r in rows),
            'min_arrived_4200': min(int(r['arrived_4200']) for r in rows),
            'max_remaining_4200': max(int(r['remaining_4200']) for r in rows),
            'teleports_total': sum(int(r['teleports_4200']) for r in rows),
            'seed_results': [
                {
                    'seed': int(r['demand_seed']),
                    'waiting_s': float(r['mean_waiting_s']),
                    'travel_s': float(r['mean_travel_s']),
                    'arrived_4200': int(r['arrived_4200']),
                    'teleports_4200': int(r['teleports_4200']),
                }
                for r in sorted(rows, key=lambda x: int(x['demand_seed']))
            ]
        })

    selected = {}
    for family in ('FIXED_TIME', 'SIGNED_PHASE_MP'):
        eligible = [r for r in summary if r['family'] == family and r['eligible']]
        if not eligible:
            raise RuntimeError(f'No eligible configuration for {family}')
        selected[family] = min(
            eligible,
            key=lambda x: (x['mean_waiting_s'], x['mean_travel_s'], x['config_id'])
        )

    if selected['FIXED_TIME']['config_id'] != 'FT_10_10':
        raise RuntimeError('Unexpected FT selection')
    if selected['SIGNED_PHASE_MP']['config_id'] != 'MP_H0p20':
        raise RuntimeError('Unexpected MP selection')

    document = {
        'status': 'PROVISIONAL_VALIDATION_SELECTION_NOT_FINAL_TEST',
        'validation_demand_seeds': sorted(SEEDS),
        'sumo_seed': 2028,
        'demand_scale': 4.0,
        'episode_end_s': 4200,
        'measurement_cohort': 'ALL_COMPLETED_TRIPS_0_TO_4200_PROVISIONAL',
        'eligible_if': '1312 arrived and 0 remaining and 0 teleport for EACH validation realization',
        'selection_rule': 'minimum mean waiting time within each eligible family, then mean travel time, then config ID',
        'fixed_time_search': 'adaptive supplementary grid informed by v1 validation failure, not preregistered',
        'pressure_baseline_type': 'signed-phase pressure proxy, not calibrated Max-Pressure',
        'selected': selected,
        'all_candidates': summary,
        'inputs_sha256': {label: sha(path) for label, path in INPUTS.items()},
        'caveats': [
            'No held-out test route was accessed',
            'Validation routes synthesized from source route templates, not independent observed OD',
            'Warm-up and trip cohort are not finalized; revise selections if formal metric definition changes',
            'Fixed-Time 10/10 was found in an adaptively expanded validation grid',
            'Both candidates were evaluated using a single SUMO seed 2028 for each route',
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(document, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    print('=' * 77)
    print('STEP 5.19d — PROVISIONAL BASELINE SELECTION (VALIDATION ONLY)')
    print('=' * 77)
    print('Configurations checked:', len(summary))
    for family in selected:
        s = selected[family]
        print(f'{family}: {s["config_id"]} | waiting={s["mean_waiting_s"]:.3f}s | '
              f'travel={s["mean_travel_s"]:.3f}s | eligible={s["eligible"]}')
    print('FT selection used adaptive validation extension: YES')
    print('Held-out test routes accessed: NO')
    print('Status: PROVISIONAL (metric cohort/protocol not yet frozen)')
    print('Saved:', OUT)
    print('STEP 5.19d BASELINE CANDIDATE SELECTION COMPLETED')


if __name__ == '__main__':
    main()
