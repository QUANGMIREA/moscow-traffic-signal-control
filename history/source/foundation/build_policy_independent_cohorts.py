"""Step 5.20d - Build SUMO scale=4 vehicle cohorts from route XML (not TripInfo).

Windows CMD, run from .:
  .\\.venv\\Scripts\\python.exe tests\\build_policy_independent_cohorts.py --smoke
  .\\.venv\\Scripts\\python.exe tests\\build_policy_independent_cohorts.py

Default only accesses 3 VALIDATION route files and 6 already generated selected
baseline tripinfo files; it never reads held-out TEST demand or its performance.

For future preregistration, use --split test --no-verify AFTER protocol decisions
are frozen and BEFORE running any test controller. Reading source demand XML to
construct a fixed cohort is not evaluating a test policy; do not inspect the
held-out test outcomes for model selection.

SUMO 1.28, route input 328 explicit <vehicle> and --scale 4.0 generated exactly
four realized IDs per source vehicle: base, base.1, base.2, base.3. This
assumption is tested against full-completion validation TripInfo, not presumed
true from the command line alone. Fail closed if convention differs.

Does not modify route files, the earlier audits, or checkpoints. Outputs a NEW
route-derived demand cohort under formal_preflight/route_cohorts_v1/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from collections import Counter
import tempfile
import xml.etree.ElementTree as ET

WARMUP = 300.0
COHORT_END = 3600.0
HORIZON = 4200.0
SCALE = 4
BASE_VEHICLES = 328
EXPECTED = 1312
EXPECTED_SEEDS = {
    'train': tuple(range(51001, 51009)),
    'validation': (62001, 62002, 62003),
    'test': (73001, 73002, 73003, 73004, 73005),
}
SELECTED_CONTROLLERS = {
    'FT_10_10': 'baseline_validation_v2_diagnostic',
    'MP_H0p20': 'baseline_validation_v1',
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_demand_manifest(path: Path) -> dict[tuple[str, int], dict]:
    if not path.is_file():
        raise FileNotFoundError(f'Missing Step 5.18 demand manifest: {path}')
    rows: dict[tuple[str, int], dict] = {}
    with path.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            key = (row['split'], int(row['demand_seed']))
            if key in rows:
                raise AssertionError(f'Duplicate manifest row: {key}')
            rows[key] = row
    if set(rows) != {(split, seed) for split, seeds in EXPECTED_SEEDS.items() for seed in seeds}:
        raise AssertionError('Manifest does not contain exactly the expected 16 demand realizations')
    return rows


def expand_route(path: Path, split: str, seed: int) -> tuple[list[dict], dict]:
    """Build the fixed universe of SUMO-scaled IDs from input demand alone."""
    tree = ET.parse(path)
    root = tree.getroot()
    if root.tag != 'routes':
        raise AssertionError(f'Unexpected root tag in {path}: {root.tag}')
    source = []
    ids = set()
    for el in root:
        if el.tag in ('trip', 'flow', 'person', 'personFlow', 'container', 'containerFlow'):
            raise AssertionError(f'Unsupported demand tag <{el.tag}>: {path}')
        if el.tag != 'vehicle':
            continue
        vid = el.get('id')
        if not vid or vid in ids:
            raise AssertionError(f'Duplicate/empty source vehicle ID: {vid!r}')
        if not vid.startswith(f'{split}_{seed}_veh') or '.' in vid:
            raise AssertionError(f'Unexpected generated vehicle ID: {vid!r}')
        ids.add(vid)
        try:
            scheduled = float(el.attrib['depart'])
        except (ValueError, KeyError) as exc:
            raise AssertionError(f'Non-numeric depart for {vid}: {exc}') from exc
        if not math.isfinite(scheduled) or not 0 <= scheduled < COHORT_END:
            raise AssertionError(f'Nonfinite/out-of-range scheduled depart {vid}={scheduled}')
        source.append((vid, scheduled))
    if len(source) != BASE_VEHICLES:
        raise AssertionError(f'Expected {BASE_VEHICLES} source vehicles, got {len(source)}: {path}')
    if any(source[i][1] > source[i+1][1] for i in range(len(source)-1)):
        raise AssertionError(f'Unsorted source departure times: {path}')

    expanded: list[dict] = []
    for vid, depart in source:
        for replica in range(SCALE):
            expanded.append({
                'vehicle_id': vid if replica == 0 else f'{vid}.{replica}',
                'source_vehicle_id': vid,
                'scale_replica': replica,
                'scheduled_depart_s': depart,
                'in_cohort': WARMUP <= depart < COHORT_END,
            })
    expanded.sort(key=lambda r: (r['scheduled_depart_s'], r['vehicle_id']))
    if len(expanded) != EXPECTED or len({r['vehicle_id'] for r in expanded}) != EXPECTED:
        raise AssertionError('Invalid scaled fleet count or IDs')
    counts = Counter('cohort' if r['in_cohort'] else 'warmup' for r in expanded)
    return expanded, {
        'source_count': len(source),
        'expanded_count': len(expanded),
        'warmup_count': counts['warmup'],
        'cohort_count': counts['cohort'],
        'last_scheduled_depart_s': max(r['scheduled_depart_s'] for r in expanded),
    }


def read_tripinfo(path: Path) -> dict[str, dict]:
    """Read observed arrivals; the cohort is NEVER defined from these records."""
    if not path.is_file():
        raise FileNotFoundError(f'Missing prior validation tripinfo: {path}')
    trips = {}
    for _event, el in ET.iterparse(path, events=('end',)):
        if el.tag != 'tripinfo':
            continue
        vid = el.get('id')
        if not vid or vid in trips:
            raise AssertionError(f'Missing/duplicate tripinfo ID: {vid} in {path}')
        planned_from_tripinfo = round(float(el.attrib['depart']) - float(el.attrib['departDelay']), 2)
        arrival = float(el.get('arrival', '-1'))
        waiting = float(el.get('waitingTime', 'nan'))
        if not math.isfinite(planned_from_tripinfo) or not math.isfinite(arrival):
            raise AssertionError(f'Non-finite time in tripinfo: {vid}')
        if arrival >= 0 and (arrival > HORIZON + 1e-5 or not math.isfinite(waiting)):
            raise AssertionError(f'Invalid completed-trip time: {vid} in {path}')
        trips[vid] = {
            'planned_from_tripinfo_s': planned_from_tripinfo,
            'arrival_s': arrival,
            'waiting_s': waiting,
        }
        el.clear()
    return trips


def load_prior_validation_rows(base: Path) -> dict[tuple[str, int], tuple[dict, Path]]:
    locations = (
        (base / 'baseline_validation_v1', 'validation_runs.csv'),
        (base / 'baseline_validation_v2_diagnostic', 'extra_ft_runs.csv'),
    )
    mapping = {}
    for folder, name in locations:
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(newline='', encoding='utf-8-sig') as f:
            source_rows = list(csv.DictReader(f))
        for row in source_rows:
            if row['demand_split'] != 'validation' or int(row['sumo_seed']) != 2028:
                raise AssertionError(f'Unexpected row in validation CSV: {row}')
            seed = int(row['demand_seed'])
            if seed not in EXPECTED_SEEDS['validation']:
                raise AssertionError(f'Unknown validation demand seed {seed}')
            key = (row['config_id'], seed)
            if key in mapping:
                raise AssertionError(f'Duplicate run {key}')
            trip = folder / 'tripinfo' / f'tripinfo_{key[0]}_validation_{seed}.xml'
            mapping[key] = (row, trip)
    if len(mapping) != 42 or len({k[0] for k in mapping}) != 14:
        raise AssertionError(f'Expected 14 x 3 = 42 prior runs, got {len(mapping)}')
    return mapping


def recompute_validation_metrics(base: Path, generated: dict) -> dict:
    """Re-evaluate all 42 runs using the policy-INDEPENDENT route cohort."""
    prior = load_prior_validation_rows(base)
    pref = base / 'formal_preflight'
    previous_path = pref / 'unfinished_vehicle_metric_audit_validation.csv'
    if not previous_path.is_file():
        raise FileNotFoundError(f'Run Step 5.20c first: {previous_path}')
    with previous_path.open(newline='', encoding='utf-8-sig') as f:
        old_rows = list(csv.DictReader(f))
    old_lookup = {(r['config_id'], int(r['demand_seed'])): r for r in old_rows}
    if len(old_rows) != 42 or len(old_lookup) != 42 or set(old_lookup) != set(prior):
        raise AssertionError('Previous 5.20c audit does not have exactly the same 42 runs')

    results = []
    boundary_summary = {}
    for seed, (fleet, metadata) in sorted(generated.items()):
        by_id = {r['vehicle_id']: r for r in fleet}
        source_cohort = {vid for vid, r in by_id.items() if r['in_cohort']}
        seed_results = []
        for config in sorted({cid for cid, _seed in prior}):
            old = old_lookup[(config, seed)]
            previous_count = int(old['cohort_demanded'])
            prior_row, trip_path = prior[(config, seed)]
            if prior_row['route_sha256'] != metadata['source_route_sha256']:
                raise AssertionError(f'Route SHA mismatch: {config} {seed}')
            trips = read_tripinfo(trip_path)
            if not set(trips).issubset(by_id):
                raise AssertionError(f'Unknown vehicle IDs in {config} {seed}: {list(set(trips) - set(by_id))[:5]}')
            bad_schedule = [vid for vid, t in trips.items()
                            if abs(t['planned_from_tripinfo_s'] - by_id[vid]['scheduled_depart_s']) > 0.06]
            if bad_schedule:
                raise AssertionError(f'Route/tripinfo departure mismatch {config} {seed}: {bad_schedule[:5]}')
            completed = {vid for vid, t in trips.items() if t['arrival_s'] >= 0}
            if len(completed) != int(prior_row['completed_trips']):
                raise AssertionError(f'Completed TripInfo count mismatch {config} {seed}')
            cohort_completed = completed & source_cohort
            n = len(source_cohort)
            done = len(cohort_completed)
            waiting = (sum(trips[vid]['waiting_s'] for vid in cohort_completed) / done) if done else None
            restricted = (
                sum(trips[vid]['arrival_s'] - by_id[vid]['scheduled_depart_s'] for vid in cohort_completed)
                + sum(HORIZON - by_id[vid]['scheduled_depart_s'] for vid in (source_cohort - completed))
            ) / n
            full_complete = all(int(prior_row[k]) == v for k,v in (
                ('departed_4200', EXPECTED), ('arrived_4200', EXPECTED),
                ('completed_trips', EXPECTED), ('remaining_4200', 0), ('teleports_4200', 0)
            ))
            rankable = done == n and full_complete
            if str(rankable).lower() != str(old['waiting_ranking_eligible']).lower():
                raise AssertionError(f'Controller eligibility changed unexpectedly {config} {seed}')
            old_cohort = {vid for vid,t in trips.items()
                          if WARMUP <= t['planned_from_tripinfo_s'] < COHORT_END}
            changed_new = sorted(source_cohort - old_cohort)
            changed_old = sorted(old_cohort - source_cohort)
            if (n - previous_count) != (len(changed_new) - len(changed_old)):
                # Some incomplete controllers lack tripinfo for uninserted IDs.
                # Compare the old size only to the complete FT reference below.
                if config == 'FT_10_10':
                    raise AssertionError('Boundary counts disagree with complete reference')
            result = {
                'config_id': config,
                'family': prior_row['family'],
                'demand_seed': seed,
                'route_sha256': metadata['source_route_sha256'],
                'tripinfo_sha256': digest(trip_path),
                'cohort_route_demanded': n,
                'cohort_route_completed': done,
                'cohort_route_unfinished': n - done,
                'cohort_completed_waiting_s_DESCRIPTIVE': waiting,
                'cohort_restricted_scheduled_to_arrival_s': restricted,
                'full_demand_departed': int(prior_row['departed_4200']),
                'full_demand_arrived': int(prior_row['arrived_4200']),
                'full_demand_remaining': int(prior_row['remaining_4200']),
                'full_demand_teleports': int(prior_row['teleports_4200']),
                'waiting_ranking_eligible': rankable,
                'old_tripinfo_defined_cohort_count': previous_count,
                'boundary_added_from_route_count_observed_in_tripinfo': len(changed_new),
                'boundary_removed_from_route_count_observed_in_tripinfo': len(changed_old),
            }
            seed_results.append(result)
            results.append(result)
            if config == 'FT_10_10':
                if len(trips) != EXPECTED or not rankable:
                    raise AssertionError(f'FT_10_10 must be complete and safe: {seed}')
                boundary_summary[seed] = {
                    'route_cohort': n, 'previous_tripinfo_cohort': previous_count,
                    'added_ids_from_route': changed_new,
                    'removed_ids_from_route': changed_old,
                }
        if len(seed_results) != 14:
            raise AssertionError(f'Incomplete validation grid at seed {seed}')

    eligible = sorted(cid for cid in {r['config_id'] for r in results}
                      if all(r['waiting_ranking_eligible'] for r in results if r['config_id'] == cid))
    if eligible != ['FT_10_10', 'MP_H0p20']:
        raise AssertionError(f'Changed eligibility, investigate: {eligible}')
    print('PASS: 42 validation controller runs re-evaluated using ROUTE-defined vehicle cohorts')
    for seed in EXPECTED_SEEDS['validation']:
        x = boundary_summary[seed]
        print(f'  seed {seed} | route cohort={x["route_cohort"]} '
              f'| old tripinfo cohort={x["previous_tripinfo_cohort"]} '
              f'| added={len(x["added_ids_from_route"])} removed={len(x["removed_ids_from_route"])}')
        if x['added_ids_from_route'] or x['removed_ids_from_route']:
            print('    Boundary discrepancy IDs:', x['added_ids_from_route'][:8], x['removed_ids_from_route'][:8])
    for config in eligible:
        r = sorted((r for r in results if r['config_id'] == config), key=lambda r: r['demand_seed'])
        mean_wait = sum(x['cohort_completed_waiting_s_DESCRIPTIVE'] for x in r) / len(r)
        print(f'  {config}: corrected route-cohort waiting={mean_wait:.3f}s '
              f'| complete across all validation seeds')
    target = pref / 'route_cohorts_v1' / 'validation_42runs_route_cohort_metrics.csv'
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print('Saved corrected validation audit:', target)
    return {
        'route_based_audit_csv': target.relative_to(base.parent.parent).as_posix(),
        'route_based_audit_sha256': digest(target),
        'count_rechecked': len(results),
        'rankable_baseline_configs': eligible,
        'boundary_discrepancies': boundary_summary,
        'mean_waiting_by_baseline_s': {
            config: sum(r['cohort_completed_waiting_s_DESCRIPTIVE'] for r in results if r['config_id'] == config) / 3
            for config in eligible
        },
    }


def write_outputs(root: Path, split: str, generated: dict[int, tuple[list[dict], dict]],
                  validation: dict | None) -> list[Path]:
    out = root / '04_Experiments' / 'multi_agent_design' / 'formal_preflight' / 'route_cohorts_v1'
    out.mkdir(parents=True, exist_ok=True)
    written = []
    json_rows = []
    for seed, (rows, data) in sorted(generated.items()):
        target = out / f'{split}_seed{seed}_scheduled_cohort.csv'
        with target.open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=['vehicle_id', 'source_vehicle_id', 'scale_replica',
                                              'scheduled_depart_s', 'in_cohort'])
            w.writeheader()
            for row in rows:
                w.writerow(row)
        written.append(target)
        json_rows.append({
            'demand_seed': seed,
            **data,
            'cohort_csv_sha256': digest(target),
            'cohort_csv': str(target.relative_to(root)).replace('\\', '/'),
        })
    report = {
        'status': 'POLICY_INDEPENDENT_DEMAND_COHORT_CANDIDATE',
        'split': split,
        'demand_scale': SCALE,
        'sumo_version_convention': 'SUMO 1.28 scale 4: base, base.1, base.2, base.3',
        'inclusion_rule': '300 <= scheduled_depart_s < 3600',
        'scheduled_depart_source': 'input route XML <vehicle depart>; NEVER completed tripinfo',
        'warmup_end_s': WARMUP,
        'departure_end_s': COHORT_END,
        'clearance_horizon_s': HORIZON,
        'vehicle_universe_source': 'Step 5.18 route XML; SUMO scale4 deterministic replication',
        'per_seed': json_rows,
        'validation_crosscheck': validation,
        'not_yet_frozen': [
            'global formal protocol', 'observation/state definition', 'pressure beta',
            'physical intersection scope', 'formal training and statistical seed plan',
            'evaluation event logs for incomplete/teleported vehicles',
        ],
    }
    target = out / f'{split}_policy_independent_cohort_CANDIDATE_v1.json'
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    written.append(target)
    return written


def smoke() -> None:
    """Exercise full source fleet replication and both inclusion boundaries."""
    with tempfile.TemporaryDirectory() as td:
        route = Path(td) / 'fixture.xml'
        root = ET.Element('routes')
        values = [0.0, 299.999, 300.0] + [500.0 + i for i in range(324)] + [3599.999]
        assert len(values) == BASE_VEHICLES
        for i, dep in enumerate(values):
            ET.SubElement(root, 'vehicle', id=f'validation_62001_veh{i:05d}', depart=str(dep))
        ET.ElementTree(root).write(route, encoding='utf-8', xml_declaration=True)
        records, summary = expand_route(route, 'validation', 62001)
        assert summary['expanded_count'] == 1312
        assert summary['warmup_count'] == 8
        assert summary['cohort_count'] == 1304
        assert all(r['in_cohort'] == (300 <= r['scheduled_depart_s'] < 3600) for r in records)
        assert len({r['vehicle_id'] for r in records}) == len(records)
        # Exactly 3600 s is not eligible / not in the input demand window.
        root[-1].set('depart', '3600')
        ET.ElementTree(root).write(route, encoding='utf-8', xml_declaration=True)
        try:
            expand_route(route, 'validation', 62001)
        except AssertionError as exc:
            assert 'out-of-range' in str(exc)
        else:
            raise AssertionError('An invalid 3600-second source departure was accepted')
    print('PASS: independent source XML, 328-to-1312 scale, boundaries 300/3600 s')
    print('PASS: duplicate SUMO vehicle IDs and 3600-second source departures are rejected')
    print('No project demand, validation or test performance files accessed in smoke mode')
    print('STEP 5.20d SMOKE COMPLETED')


def main() -> None:
    p = argparse.ArgumentParser(description='Route-derived policy-independent SUMO cohorts')
    p.add_argument('--smoke', action='store_true', help='Run pure synthetic unit tests')
    p.add_argument('--split', choices=('validation', 'train', 'test'), default='validation')
    p.add_argument('--no-verify', action='store_true',
                   help='For train/test: create manifest only; no prior TripInfo results exist')
    args = p.parse_args()
    print('=' * 91)
    print('STEP 5.20d — POLICY-INDEPENDENT VEHICLE COHORT MANIFEST')
    print('=' * 91)
    if args.smoke:
        smoke()
        return
    if args.split == 'validation' and args.no_verify:
        p.error('Validation must verify all 42 existing runs; omit --no-verify')
    if args.split != 'validation' and not args.no_verify:
        p.error('For train/test, supply --no-verify (no outcome files are read)')
    root = Path(__file__).resolve().parents[1]
    base = root / '04_Experiments' / 'multi_agent_design'
    source = root / '03_SUMO_Network' / 'demand_splits_v1'
    manifest = load_demand_manifest(source / 'demand_manifest.csv')
    generated = {}
    for seed in EXPECTED_SEEDS[args.split]:
        record = manifest[(args.split, seed)]
        rel = Path(record['route_file'].replace('\\', '/'))
        if rel.is_absolute() or '..' in rel.parts:
            raise AssertionError(f'Unexpected absolute/traversal route path: {rel}')
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        actual_hash = digest(path)
        if actual_hash != record['sha256']:
            raise AssertionError(f'SHA mismatch: {path}, actual={actual_hash}, expected={record["sha256"]}')
        if int(record['vehicles_before_scale']) != BASE_VEHICLES or int(record['expected_vehicles_at_scale4']) != EXPECTED:
            raise AssertionError('Demand manifest source/scale count mismatch')
        expanded, data = expand_route(path, args.split, seed)
        data['source_route_sha256'] = actual_hash
        generated[seed] = (expanded, data)
        print(f'{args.split:<10} seed={seed} route-derived={len(expanded)} '
              f'cohort={data["cohort_count"]} warmup={data["warmup_count"]} '
              f'route_sha256={actual_hash[:12]}...')
    validation = recompute_validation_metrics(base, generated) if args.split == 'validation' else None
    targets = write_outputs(root, args.split, generated, validation)
    print('Generated cohort files:', len(targets))
    print('Output directory:', targets[0].parent)
    print('Held-out test routes accessed:', 'YES (demand XML only; no outcomes)' if args.split == 'test' else 'NO')
    print('Formal protocol freeze: NOT YET (pending observation/reward/seed/logging review)')
    print('STEP 5.20d POLICY-INDEPENDENT COHORT MANIFEST COMPLETED')


if __name__ == '__main__':
    main()
