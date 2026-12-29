r"""STEP 5.20m — retrospective route/OD associations for validation 62002.

Install beside Step 5.20k / 5.20l in tests/. From project root:
 .\.venv\Scripts\python.exe tests\diagnose_validation_62002_route_associations.py --self-test
 .\.venv\Scripts\python.exe tests\diagnose_validation_62002_route_associations.py --dry-run
 .\.venv\Scripts\python.exe tests\diagnose_validation_62002_route_associations.py

Pure read-only analysis of existing validation results and original VALIDATION
route demand. No SUMO, retraining, beta reselection, or held-out test reads.
Outputs NEW folder formal_preflight/beta_route_association_v1, never overwrite.

CRUCIAL: Planned route edges are EXPOSURE, not actual vehicle trajectories.
Association is not evidence of a physical bottleneck or causal mechanism.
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

import diagnose_beta_validation_failures as prior

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / '04_Experiments' / 'multi_agent_design'
SOURCE = BASE / 'formal_preflight' / 'beta_failure_vehicle_audit_v1'
COHORT = BASE / 'formal_preflight' / 'route_cohorts_v1' / 'validation_seed62002_scheduled_cohort.csv'
VALIDATION_ROUTE = ROOT / '03_SUMO_Network' / 'demand_splits_v1' / 'validation' / 'moscow_validation_demand_seed62002.rou.xml'
MANIFEST = ROOT / '03_SUMO_Network' / 'demand_splits_v1' / 'demand_manifest.csv'
SELECTION = BASE / 'beta_probe_validation_v1' / 'beta_selection_validation_v1.json'
OUT = BASE / 'formal_preflight' / 'beta_route_association_v1'
PAIRS = SOURCE / 'matched_QP_QPN_validation62002_v1.csv'
DETAILS = SOURCE / 'vehicle_outcomes_in_failed_pairs_62002_v1.csv'
META = SOURCE / 'analysis_metadata_v1.json'
EXPECTED = 1200
EXPECTED_PAIRS = 9
VALID_STATES = ('both_completed', 'QP_only_completed', 'QPN_only_completed', 'neither_completed')


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_csv(path):
    require(path.is_file(), f'Missing input: {path}')
    with path.open('r', newline='', encoding='utf-8-sig') as fh:
        return list(csv.DictReader(fh))


def planned_routes(path):
    """Map base vehicle IDs to explicit or referenced edge sequences."""
    require(path.is_file(), f'Missing frozen validation route: {path}')
    root = ET.parse(path).getroot()
    require(root.tag == 'routes', 'Unexpected route XML root')
    named = {}
    for elem in root:
        if elem.tag == 'route' and elem.get('id'):
            edges = tuple((elem.get('edges') or '').split())
            require(edges and elem.get('id') not in named, 'Invalid named route definition')
            named[elem.get('id')] = edges
    result = {}
    for elem in root:
        if elem.tag != 'vehicle':
            continue
        vid = elem.get('id')
        require(vid and vid not in result, 'Missing or duplicate base vehicle ID')
        inline = elem.find('route')
        if inline is not None:
            edges = tuple((inline.get('edges') or '').split())
        else:
            ref = elem.get('route')
            require(ref in named, f'Invalid route reference for {vid}')
            edges = named[ref]
        require(edges and len(edges) <= 5000, f'Invalid route for {vid}')
        try:
            scheduled = float(elem.attrib['depart'])
        except (KeyError, ValueError) as exc:
            raise RuntimeError(f'Bad scheduled depart {vid}') from exc
        require(math.isfinite(scheduled) and 0 <= scheduled < 3600, f'Bad schedule {vid}')
        result[vid] = {'scheduled': scheduled, 'edges': edges, 'origin': edges[0],
                       'destination': edges[-1],
                       'route_hash': hashlib.sha256(' '.join(edges).encode()).hexdigest()[:16]}
    require(len(result) == 328, f'Expected 328 base vehicles, got {len(result)}')
    return result


def source_vehicle_id(s):
    base, dot, suffix = s.rpartition('.')
    return base if dot and suffix in ('1', '2', '3') else s


def get_route_manifest_sha():
    source = [r for r in load_csv(MANIFEST)
              if r['split'] == 'validation' and int(r['demand_seed']) == 62002]
    require(len(source) == 1, 'Missing/duplicate manifest validation 62002 row')
    r = source[0]
    require((ROOT / r['route_file']).resolve() == VALIDATION_ROUTE.resolve(),
            'Manifest route path mismatch')
    require(digest(VALIDATION_ROUTE) == r['sha256'], 'Demand route SHA mismatch')
    require(int(r['expected_vehicles_at_scale4']) == 1312,
            'Unexpected SUMO scale/fleet count')
    return r['sha256']


def analyze(pairs, details, cohort_rows, routes):
    """Pure analysis: returns aggregate OD, edge, and pair risk rows."""
    cohort = {}
    for row in cohort_rows:
        if row['in_cohort'].strip().lower() in ('true', '1'):
            vid = row['vehicle_id']
            require(vid not in cohort and source_vehicle_id(vid) in routes,
                    f'Bad cohort ID {vid}')
            cohort[vid] = float(row['scheduled_depart_s'])
    require(len(cohort) == EXPECTED, 'Expected 1200 cohort IDs')
    pair_ids = {(r['beta'], int(r['training_seed'])): r for r in pairs}
    require(len(pair_ids) == EXPECTED_PAIRS, 'Expected 9 beta x seed pairs')
    require({p[0] for p in pair_ids} == {'0.03', '0.10', '0.30'} and
            {p[1] for p in pair_ids} == {11, 22, 33}, 'Missing paired grid')
    counters = defaultdict(Counter)
    pair_tallies = defaultdict(Counter)
    seen = set()
    for r in details:
        pair = (r['beta'], int(r['training_seed']))
        vid = r['vehicle_id']
        require(pair in pair_ids and vid in cohort and (pair, vid) not in seen,
                f'Unexpected/duplicate paired vehicle: {pair}, {vid}')
        seen.add((pair, vid))
        require(abs(float(r['scheduled_depart_s']) - cohort[vid]) < 1e-7,
                f'Scheduled time mismatch {vid}')
        base = source_vehicle_id(vid)
        route = routes[base]
        require(abs(route['scheduled'] - cohort[vid]) < 1e-7,
                f'Route schedule mismatch {vid}')
        status = r['paired_completion_status']
        require(status in VALID_STATES, f'Bad status for {vid}: {status}')
        pair_tallies[pair][status] += 1
        qp_bad = int(status in ('QPN_only_completed', 'neither_completed'))
        qpn_bad = int(status in ('QP_only_completed', 'neither_completed'))
        for kind, item in [('OD', (route['origin'], route['destination'])),
                           ('ROUTE', (route['route_hash'], route['origin'], route['destination'])),
                           *[('EDGE', (e,)) for e in set(route['edges'])]]:
            key = (kind, item)
            counter = counters[key]
            counter['exposure'] += 1
            counter['QP_unfinished'] += qp_bad
            counter['QPN_unfinished'] += qpn_bad
            counter['QP_only'] += int(status == 'QP_only_completed')
            counter['QPN_only'] += int(status == 'QPN_only_completed')
    require(len(seen) == EXPECTED_PAIRS * EXPECTED,
            f'Expected {EXPECTED_PAIRS*EXPECTED} unique pair/vehicle rows, got {len(seen)}')
    pair_summary = []
    for pair, ref in sorted(pair_ids.items()):
        c = pair_tallies[pair]
        require(sum(c.values()) == EXPECTED, f'Incomplete cohort paired {pair}')
        for status, col in [('both_completed', 'both_completed_cohort'),
                            ('QP_only_completed', 'QP_only_completed_cohort'),
                            ('QPN_only_completed', 'QPN_only_completed_cohort'),
                            ('neither_completed', 'neither_completed_cohort')]:
            require(c[status] == int(ref[col]), f'5.20l paired counts changed: {pair} {status}')
        pair_summary.append({'beta': pair[0], 'training_seed': pair[1],
                             'both_completed': c['both_completed'],
                             'QP_only_completed': c['QP_only_completed'],
                             'QPN_only_completed': c['QPN_only_completed'],
                             'neither_completed': c['neither_completed']})
    results = []
    for (kind, item), c in counters.items():
        exposure = c['exposure']
        results.append({'group_type': kind,
                        'group_key': ' | '.join(item),
                        'cohort_vehicle_policy_pair_exposures': exposure,
                        'QP_unfinished': c['QP_unfinished'],
                        'QPN_unfinished': c['QPN_unfinished'],
                        'QP_unfinished_pct': round(100*c['QP_unfinished']/exposure, 3),
                        'QPN_unfinished_pct': round(100*c['QPN_unfinished']/exposure, 3),
                        'QPN_minus_QP_unfinished': c['QPN_unfinished']-c['QP_unfinished']})
    results.sort(key=lambda r: (r['group_type'],
                                -r['cohort_vehicle_policy_pair_exposures'], r['group_key']))
    return results, pair_summary


def self_test():
    # Synthetic end-to-end algebra, no project files read.
    require(source_vehicle_id('validation_62002_veh00001.2') ==
            'validation_62002_veh00001', 'Replica parser mismatch')
    require(source_vehicle_id('validation_62002_veh00001') ==
            'validation_62002_veh00001', 'Base parser mismatch')
    routes = {}
    cohort = []
    for n in range(328):
        base = f'validation_62002_veh{n:05d}'
        scheduled = 400.0 if n < 300 else 200.0
        routes[base] = {'scheduled': scheduled, 'edges': ('edge_a', f'edge_{n % 3}', 'edge_z'),
                        'origin': 'edge_a', 'destination': 'edge_z',
                        'route_hash': f'route_{n % 3}'}
        for replica in range(4):
            vid = base if replica == 0 else f'{base}.{replica}'
            cohort.append({'vehicle_id': vid, 'scheduled_depart_s': scheduled,
                           'in_cohort': str(n < 300)})
    pairs, details = [], []
    for beta in ('0.03', '0.10', '0.30'):
        for seed in (11, 22, 33):
            counts = Counter()
            for row in cohort:
                if row['in_cohort'] != 'True':
                    continue
                status = ('QP_only_completed' if row['vehicle_id'].endswith('veh00000')
                          else 'QPN_only_completed' if row['vehicle_id'].endswith('veh00001')
                          else 'both_completed')
                counts[status] += 1
                details.append({'beta': beta, 'training_seed': seed,
                                'vehicle_id': row['vehicle_id'],
                                'scheduled_depart_s': row['scheduled_depart_s'],
                                'paired_completion_status': status})
            pairs.append({'beta': beta, 'training_seed': seed,
                          **{f'{status}_cohort': counts[status] for status in VALID_STATES}})
    results, summary = analyze(pairs, details, cohort, routes)
    od = [r for r in results if r['group_type'] == 'OD']
    require(len(summary) == 9 and len(od) == 1 and
            od[0]['cohort_vehicle_policy_pair_exposures'] == 10800 and
            od[0]['QPN_unfinished'] == 9 and od[0]['QP_unfinished'] == 9,
            'Synthetic complete 9-pair route/OD aggregation failed')
    edge_a = next(r for r in results if r['group_type'] == 'EDGE'
                  and r['group_key'] == 'edge_a')
    require(edge_a['cohort_vehicle_policy_pair_exposures'] == 10800,
            'Edge exposure counting broken')
    print('PASS: 9-pair/1200-cohort synthetic OD, route, edge aggregation cross-check')
    print('PASS: exact vehicle-replica matching; 4-state unfinished classification')
    print('PASS: self-test reads NO project files; writes NO files')
    print('STEP 5.20m SELF-TEST COMPLETED')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--self-test', action='store_true')
    group.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    print('=' * 94)
    print('STEP 5.20m — ROUTE-BASED OD / EDGE EXPOSURE ASSOCIATIONS (VALIDATION 62002)')
    print('=' * 94)
    if args.self_test:
        return self_test()
    # Re-audit all 54 frozen outcome records and their TripInfo hashes.
    prior_rows, selection = prior.audit_rows()
    require(len(prior_rows) == 54 and selection['status'] == 'NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT'
            and selection['selected_beta'] is None, 'Frozen selection unexpectedly changed')
    require(SOURCE.is_dir(), 'Step 5.20l report not found')
    metadata = json.loads(META.read_text(encoding='utf-8'))
    require(metadata['selected_beta'] is None and
            metadata['original_selection_status'] == selection['status'] and
            metadata['cohort_csv_sha256'] == digest(COHORT) and
            metadata['frozen_selection_sha256'] == digest(SELECTION),
            'Step 5.20l metadata/hash mismatch')
    route_sha = get_route_manifest_sha()
    routes = planned_routes(VALIDATION_ROUTE)
    cohort_rows, pairs, details = load_csv(COHORT), load_csv(PAIRS), load_csv(DETAILS)
    results, pair_summary = analyze(pairs, details, cohort_rows, routes)
    require(sum(r['neither_completed'] for r in pair_summary) == 0,
            'Expected zero neither-completed cases from prior output')
    print(f'PASS: 54 frozen validation result hashes + 5.20l metadata + validation62002 route SHA verified')
    print(f'PASS: 9 matched policy pairs x 1200 route-derived cohort vehicles = 10800 records')
    print(f'PASS: no jointly unfinished vehicles in matched pairs; beta selection unchanged')
    print('TOP ROUTE-BASED OD ASSOCIATIONS (>=36 paired vehicle exposures, DESCRIPTIVE):')
    od = [r for r in results if r['group_type'] == 'OD' and
          r['cohort_vehicle_policy_pair_exposures'] >= 36]
    od.sort(key=lambda r: (-(r['QP_unfinished']+r['QPN_unfinished']), r['group_key']))
    for row in od[:8]:
        print(f'  {row["group_key"]} | exposure={row["cohort_vehicle_policy_pair_exposures"]} '
              f'| QP unfinished={row["QP_unfinished"]} '
              f'| QPN unfinished={row["QPN_unfinished"]}')
    print('TOP PLANNED-EDGE EXPOSURES (>=100 paired vehicle exposures, DESCRIPTIVE):')
    edge = [r for r in results if r['group_type'] == 'EDGE' and
            r['cohort_vehicle_policy_pair_exposures'] >= 100]
    edge.sort(key=lambda r: (-(r['QP_unfinished']+r['QPN_unfinished']), r['group_key']))
    for row in edge[:8]:
        print(f'  {row["group_key"]} | exposure={row["cohort_vehicle_policy_pair_exposures"]} '
              f'| QP unfinished={row["QP_unfinished"]} '
              f'| QPN unfinished={row["QPN_unfinished"]}')
    print('WARNING: edges are from planned routes, NOT actual congested/visited segments')
    if args.dry_run:
        print('DRY RUN: no files written; no SUMO; no test routes/outcomes opened')
        print('STEP 5.20m DRY-RUN COMPLETED')
        return
    require(not OUT.exists(), f'Refusing to overwrite existing directory: {OUT}')
    OUT.mkdir(parents=True, exist_ok=False)
    def save_csv(name, rows):
        require(rows, f'Empty output {name}')
        with (OUT / name).open('w', encoding='utf-8-sig', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for kind, file in [('OD', 'od_unfinished_associations_v1.csv'),
                       ('ROUTE', 'route_template_unfinished_associations_v1.csv'),
                       ('EDGE', 'planned_edge_exposure_associations_v1.csv')]:
        save_csv(file, [r for r in results if r['group_type'] == kind])
    save_csv('paired_completion_crosscheck_v1.csv', pair_summary)
    summary = {
        'status': 'POST_HOC_VALIDATION_ROUTE_ASSOCIATION_ONLY',
        'selection_status_unchanged': selection['status'], 'selected_beta': None,
        'validation_demand_seed': 62002, 'sumo_seed': 2028,
        'cohort_size': EXPECTED, 'number_of_pairs': EXPECTED_PAIRS,
        'matched_vehicle_rows': len(details),
        'validation_route_sha256': route_sha,
        'step_5_20l_analysis_sha256': digest(META),
        'input_csv_sha256': {p.name: digest(p) for p in (PAIRS, DETAILS, COHORT)},
        'limitations': [
            'Planned route-edge associations are not actual trajectories, lane occupancy, or bottlenecks.',
            'Repeated exposures across policies/seeds and SUMO replica vehicles are not independent samples.',
            'Post-hoc descriptive only; cannot establish causality or support beta reselection.',
            'Only validation62002 route XML was opened; held-out test demand and outcomes remain untouched.',
        ],
        'held_out_test_accessed': False,
    }
    (OUT / 'analysis_metadata_v1.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Saved:', OUT)
    print('Common beta: None (UNCHANGED); held-out test routes/outcomes accessed: NO')
    print('STEP 5.20m ROUTE ASSOCIATION DIAGNOSTIC COMPLETED')


if __name__ == '__main__':
    main()
