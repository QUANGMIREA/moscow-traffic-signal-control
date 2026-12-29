"""STEP 5.20b: reconcile validation baseline selection after applying the cohort rule.

Read-only inputs:
  04_Experiments/multi_agent_design/formal_preflight/
    baseline_candidates_provisional_v2.json
    cohort_validation_selected_baselines.csv
    cohort_protocol_CANDIDATE_v1.json
  04_Experiments/multi_agent_design/baseline_validation_v1/validation_runs.csv
  04_Experiments/multi_agent_design/baseline_validation_v2_diagnostic/extra_ft_runs.csv

Writes a new review artifact in formal_preflight; NEVER touches held-out test data.
Does not re-run SUMO, train, or silently certify untested model/controller variants.
"""
from __future__ import annotations

import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / '04_Experiments' / 'multi_agent_design'
PREFLIGHT = BASE / 'formal_preflight'
SELECTION = PREFLIGHT / 'baseline_candidates_provisional_v2.json'
COHORT_CSV = PREFLIGHT / 'cohort_validation_selected_baselines.csv'
COHORT_JSON = PREFLIGHT / 'cohort_protocol_CANDIDATE_v1.json'
RUN_FILES = (
    BASE / 'baseline_validation_v1' / 'validation_runs.csv',
    BASE / 'baseline_validation_v2_diagnostic' / 'extra_ft_runs.csv',
)
OUTPUT = PREFLIGHT / 'cohort_baseline_reconciliation_CANDIDATE_v1.json'
SEEDS = (62001, 62002, 62003)
FAMILIES = ('FIXED_TIME', 'SIGNED_PHASE_MP')
EXPECTED_VEHICLES = 1312


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fd:
        for block in iter(lambda: fd.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f'Missing input: {path}; complete Step 5.20a first')
    with path.open(newline='', encoding='utf-8-sig') as fd:
        rows = list(csv.DictReader(fd))
    if not rows:
        raise ValueError(f'Empty input CSV: {path}')
    return rows


def get_integer(row: dict, key: str) -> int:
    return int(row[key])


def get_float(row: dict, key: str) -> float:
    val = float(row[key])
    if not math.isfinite(val):
        raise ValueError(f'Nonfinite {key}: {val}')
    return val


def assert_close(a: float, b: float, message: str, atol: float = 0.00001) -> None:
    if not math.isclose(a, b, abs_tol=atol, rel_tol=0):
        raise AssertionError(f'{message}: {a} vs {b}')


def main() -> None:
    print('=' * 88)
    print('STEP 5.20b — VALIDATION COHORT / BASELINE SELECTION RECONCILIATION')
    print('=' * 88)
    for path in (SELECTION, COHORT_CSV, COHORT_JSON, *RUN_FILES):
        if not path.is_file():
            raise FileNotFoundError(path)

    selected_doc = json.loads(SELECTION.read_text(encoding='utf-8'))
    cohort_doc = json.loads(COHORT_JSON.read_text(encoding='utf-8'))
    selected = selected_doc['selected']
    if set(selected) != set(FAMILIES):
        raise AssertionError(f'Unexpected baseline families: {list(selected)}')
    if tuple(selected_doc['validation_demand_seeds']) != SEEDS:
        raise AssertionError('Validation seed set mismatch')
    if int(selected_doc['sumo_seed']) != 2028 or float(selected_doc['demand_scale']) != 4.0:
        raise AssertionError('SUMO seed / demand scale mismatch')
    if int(selected_doc['episode_end_s']) != 4200:
        raise AssertionError('Episode end mismatch')
    if not cohort_doc.get('full_completion_confirmed_for_selected_validation_baselines', False):
        raise AssertionError('Selected-baseline complete trips not confirmed by 5.20a')
    timeline = cohort_doc['timeline_seconds']
    if timeline['scheduled_departure_measurement'] != '[300,3600)' or timeline['clearing_to_s'] != 4200:
        raise AssertionError('Candidate cohort timeline mismatch')

    # Recheck ALL 14 candidate families' eligibility using the original validation CSVs,
    # rather than assuming the earlier selection was correct.
    candidates: dict[str, list[dict[str, str]]] = defaultdict(list)
    for path in RUN_FILES:
        for row in csv_rows(path):
            if row['demand_split'] != 'validation':
                raise AssertionError('Forbidden non-validation row')
            if get_integer(row, 'demand_seed') not in SEEDS:
                raise AssertionError('Unexpected validation seed')
            if get_integer(row, 'sumo_seed') != 2028:
                raise AssertionError('Unexpected SUMO seed')
            if row['family'] not in FAMILIES:
                raise AssertionError('Unknown baseline family')
            candidates[row['config_id']].append(row)
    if len(candidates) != 14:
        raise AssertionError(f'Expected 14 validation candidates, got {len(candidates)}')
    eligibility: dict[str, dict] = {}
    for config_id, rows in sorted(candidates.items()):
        seeds = [get_integer(r, 'demand_seed') for r in rows]
        if sorted(seeds) != list(SEEDS):
            raise AssertionError(f'Incomplete/duplicate validation seed: {config_id}: {seeds}')
        if len({r['family'] for r in rows}) != 1:
            raise AssertionError(f'Multiple families for {config_id}')
        eligible = all(
            get_integer(r, 'arrived_4200') == EXPECTED_VEHICLES
            and get_integer(r, 'departed_4200') == EXPECTED_VEHICLES
            and get_integer(r, 'completed_trips') == EXPECTED_VEHICLES
            and get_integer(r, 'remaining_4200') == 0
            and get_integer(r, 'teleports_4200') == 0
            for r in rows
        )
        eligibility[config_id] = {
            'family': rows[0]['family'],
            'eligible': eligible,
            'min_arrived_4200': min(get_integer(r, 'arrived_4200') for r in rows),
            'total_teleports': sum(get_integer(r, 'teleports_4200') for r in rows),
        }
    eligible_ids = sorted(k for k, v in eligibility.items() if v['eligible'])
    original_ids = sorted(selected[f]['config_id'] for f in FAMILIES)
    if eligible_ids != original_ids:
        raise AssertionError(f'Eligible grid changed: {eligible_ids} != {original_ids}')
    print(f'PASS: all {len(candidates)} validation candidates rechecked; only {eligible_ids} satisfy complete/no-teleport eligibility')

    # The 5.20a audit already parsed XML and compared scheduled departure IDs between
    # controllers; this step independently checks its per-seed numerical output.
    cohort_rows = csv_rows(COHORT_CSV)
    if len(cohort_rows) != 6:
        raise AssertionError(f'Expected 6 selected-controller validation rows, found {len(cohort_rows)}')
    indexed = {}
    result = {}
    for row in cohort_rows:
        family, seed = row['family'], get_integer(row, 'demand_seed')
        if family not in FAMILIES or seed not in SEEDS:
            raise AssertionError('Invalid cohort family or validation seed')
        key = (family, seed)
        if key in indexed:
            raise AssertionError(f'Duplicate cohort record: {key}')
        if row['config_id'] != selected[family]['config_id']:
            raise AssertionError(f'Config mismatch for {key}')
        if get_integer(row, 'completed_4200') != EXPECTED_VEHICLES:
            raise AssertionError(f'Incomplete selected baseline: {key}')
        if get_integer(row, 'remaining_4200') != 0 or get_integer(row, 'teleports_4200') != 0:
            raise AssertionError(f'Incomplete/teleport cohort controller: {key}')
        if get_integer(row, 'tripinfo_total_completed_4200') != EXPECTED_VEHICLES:
            raise AssertionError(f'Unexpected tripinfo count for {key}')
        cohort_n = get_integer(row, 'cohort_scheduled_depart_count')
        if get_integer(row, 'cohort_arrived_by_4200') != cohort_n:
            raise AssertionError(f'Incomplete selected cohort: {key}')
        if cohort_n not in (1196, 1200):
            raise AssertionError(f'Unexpected cohort count: {cohort_n}')
        indexed[key] = row

    if len(indexed) != 6:
        raise AssertionError('Incomplete paired cohort grid')
    by_seed = []
    for seed in SEEDS:
        ft = indexed[('FIXED_TIME', seed)]
        mp = indexed[('SIGNED_PHASE_MP', seed)]
        if get_integer(ft, 'cohort_scheduled_depart_count') != get_integer(mp, 'cohort_scheduled_depart_count'):
            raise AssertionError(f'Unpaired cohort counts at seed {seed}')
        if ft['route_sha256'] != mp['route_sha256']:
            raise AssertionError(f'Unpaired route hashes at seed {seed}')
        a = get_float(ft, 'cohort_mean_waiting_s')
        b = get_float(mp, 'cohort_mean_waiting_s')
        by_seed.append({
            'demand_seed': seed,
            'cohort_vehicles': get_integer(ft, 'cohort_scheduled_depart_count'),
            'ft_waiting_s': a, 'mp_waiting_s': b,
            'mp_minus_ft_waiting_s': b - a,
        })
        print(f'  seed {seed}: cohort={by_seed[-1]["cohort_vehicles"]}, FT={a:.3f}s, MP={b:.3f}s, MP-FT={b-a:+.3f}s')

    for family in FAMILIES:
        rows = [indexed[(family, seed)] for seed in SEEDS]
        result[family] = {
            'config_id': selected[family]['config_id'],
            'eligible_on_all_validation_runs': True,
            'mean_per_seed_cohort_waiting_s': mean(get_float(r, 'cohort_mean_waiting_s') for r in rows),
            'mean_per_seed_cohort_travel_s': mean(get_float(r, 'cohort_mean_travel_s') for r in rows),
            'mean_per_seed_cohort_time_loss_s': mean(get_float(r, 'cohort_mean_time_loss_s') for r in rows),
            'mean_per_seed_cohort_depart_delay_s': mean(get_float(r, 'cohort_mean_depart_delay_s') for r in rows),
            'mean_per_seed_cohort_p95_waiting_s': mean(get_float(r, 'cohort_p95_waiting_s') for r in rows),
            'seed_cohort_sizes': [get_integer(r, 'cohort_scheduled_depart_count') for r in rows],
        }
        assert_close(
            result[family]['mean_per_seed_cohort_waiting_s'],
            float(cohort_doc['mean_of_seed_means_waiting_s'][family]),
            f'Cohort output disagrees with 5.20a for {family}',
        )
        print(f'PASS: {family} {result[family]["config_id"]}: cohort waiting={result[family]["mean_per_seed_cohort_waiting_s"]:.3f}s')

    diff = result['SIGNED_PHASE_MP']['mean_per_seed_cohort_waiting_s'] - result['FIXED_TIME']['mean_per_seed_cohort_waiting_s']
    out = {
        'status': 'COHORT_METRIC_CANDIDATE_RECONCILED__NOT_FULL_PROTOCOL_FREEZE',
        'validation_only': True,
        'rechecked_candidate_count': len(candidates),
        'fully_completed_zero_teleport_candidates': eligible_ids,
        'baseline_selected_ids': {f: selected[f]['config_id'] for f in FAMILIES},
        'baseline_selection_stable_under_candidate_cohort': True,
        'selection_stability_reason': 'Only one eligible configuration in each baseline family. No claim about other configurations under a cohort metric where completion differs.',
        'common_seed_cohort_rule': '300 <= planned departure (tripinfo.depart - tripinfo.departDelay) < 3600',
        'warmup_seconds': 300,
        'scheduled_departure_cohort_seconds': 3300,
        'measurement_cutoff_seconds': 3600,
        'clearing_end_seconds': 4200,
        'primary_outcome_candidate': 'Mean SUMO tripinfo.waitingTime (seconds) among COMPLETED vehicles belonging to fixed planned-departure cohort; only rank when completion eligibility is satisfied',
        'validation_selection_eligibility': 'All 1312 vehicles departed & arrived by 4200 and zero pending/remaining and zero teleports on every validation realization',
        'noncompletion_reporting_policy_candidate': 'Never treat missing tripinfo as zero waiting. In any incomplete run, flag selection bias, report demanded/departed/arrived/unfinished/uninserted/teleported and provide an explicitly defined censored/demand-level sensitivity analysis before final testing. No arbitrary penalty is computed here.',
        'per_seed': by_seed,
        'selected_metrics_by_family': result,
        'mp_minus_ft_mean_waiting_s': diff,
        'all_candidates_eligibility': eligibility,
        'input_sha256': {
            'selection': hash_file(SELECTION),
            'cohort_csv': hash_file(COHORT_CSV),
            'cohort_json': hash_file(COHORT_JSON),
            'original_validation': hash_file(RUN_FILES[0]),
            'supplementary_validation': hash_file(RUN_FILES[1]),
        },
        'remaining_pre_formal_decisions': [
            'Choose and implement a precise unfinished/uninserted vehicle outcome and sensitivity analysis; completed-trip means alone cannot rank incomplete controllers.',
            'Implement identical observation and logging windows for all variants; time-averaged halted lane count is not recoverable from tripinfo alone.',
            'Reconcile local vs neighbor observation and model-capacity confound.',
            'Validate and select one shared positive beta for QP and QPN using training/validation only.',
            'Document scope: A2/A3/A4 are three TLS at two physical intersections, not three intersections.',
            'Freeze training-seed schedule, common budget, and final evaluation statistical method.',
            'Do not use held-out test routes until all decisions are frozen.',
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'MP minus FT, mean of validation-seed cohort waiting: {diff:+.3f}s')
    print('PASS: baseline choice stable under completed and comparable cohort evaluation')
    print('Held-out test files accessed: NO')
    print('Formal metric/protocol freeze: NOT YET (unfinished-vehicle rule pending)')
    print('Saved:', OUTPUT)
    print('STEP 5.20b COHORT RECONCILIATION COMPLETED')


if __name__ == '__main__':
    main()
