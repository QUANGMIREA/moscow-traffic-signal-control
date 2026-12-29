r"""STEP 5.20j: evaluate all 18 frozen MaskablePPO beta-probe checkpoints on
three VALIDATION demand realizations, never held-out TEST.

Copy beside the existing tests/ scripts. From PROJECT_ROOT on Windows CMD:
  .\.venv\Scripts\python.exe tests\evaluate_frozen_beta_validation.py --self-test
  .\.venv\Scripts\python.exe tests\evaluate_frozen_beta_validation.py --audit
  .\.venv\Scripts\python.exe tests\evaluate_frozen_beta_validation.py --next
  .\.venv\Scripts\python.exe tests\evaluate_frozen_beta_validation.py --all
  .\.venv\Scripts\python.exe tests\evaluate_frozen_beta_validation.py --audit
  .\.venv\Scripts\python.exe tests\evaluate_frozen_beta_validation.py --select

--audit is read only. --next and --all save per-run TripInfo XML + JSON in a new
folder and resume without overwriting any existing outputs. --select only after
all 54 runs are complete. Selection follows pre-validation frozen plan strictly.
Any partial/out-of-date result fails closed. No training or test route access.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT_BASE = ROOT / '04_Experiments' / 'multi_agent_design'
FORMAL = PROJECT_BASE / 'formal_preflight'
TRAIN_OUTPUT = PROJECT_BASE / 'beta_probe_train_v1'
OUTPUT = PROJECT_BASE / 'beta_probe_validation_v1'
RUNS = OUTPUT / 'runs'
TRIPS = OUTPUT / 'tripinfo'
DEMAND = ROOT / '03_SUMO_Network' / 'demand_splits_v1'
COHORT_DIR = FORMAL / 'route_cohorts_v1'
PLAN_PATH = FORMAL / 'beta_tuning_plan_FROZEN_BEFORE_VALIDATION_v1.json'
VALIDATION_SEEDS = (62001, 62002, 62003)
AGENTS = ('A2', 'A3', 'A4')
EXPECTED_FLEET = 1312
EXPECTED_COHORT = 1200
SUMO_SEED = 2028
HORIZON = 4200
MEASUREMENT_END = 3600
DECISION_INTERVAL = 5


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def isclose(a: float, b: float, tol: float = 1e-6) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol)


def read_manifest() -> dict[int, dict]:
    """Only read validation route files. Training and test XML are NEVER opened."""
    with (DEMAND / 'demand_manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    result = {}
    for row in rows:
        if row['split'] != 'validation':
            continue
        seed = int(row['demand_seed'])
        require(seed in VALIDATION_SEEDS and seed not in result,
                f'Unexpected/duplicate validation demand seed {seed}')
        path = (DEMAND / 'validation' / f'moscow_validation_demand_seed{seed}.rou.xml').resolve()
        require((ROOT / row['route_file']).resolve() == path,
                f'Validation manifest path mismatch: {seed}')
        require(path.is_file() and digest(path) == row['sha256'],
                f'Validation route checksum mismatch: {path}')
        require(int(row['vehicles_before_scale']) == 328 and
                int(row['expected_vehicles_at_scale4']) == EXPECTED_FLEET,
                f'Validation scale/vehicle count mismatch: {seed}')
        result[seed] = {'path': path, 'sha256': row['sha256']}
    require(set(result) == set(VALIDATION_SEEDS), 'Missing validation routes')
    return result


def read_cohorts(routes: dict[int, dict]) -> dict[int, dict]:
    """Cross-check route-independent 5.20d cohort CSV against exact input route.

    This prevents the tripinfo departure-rounding bug (validation 62003, 4 cars).
    """
    from build_policy_independent_cohorts import expand_route
    cohorts = {}
    for seed, route in sorted(routes.items()):
        csvpath = COHORT_DIR / f'validation_seed{seed}_scheduled_cohort.csv'
        require(csvpath.is_file(), f'Missing 5.20d cohort CSV: {csvpath}')
        with csvpath.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        expected, details = expand_route(route['path'], 'validation', seed)
        require(len(rows) == len(expected) == EXPECTED_FLEET,
                f'Invalid route-defined cohort size at seed={seed}')
        require(details['cohort_count'] == EXPECTED_COHORT,
                f'Unexpected route-cohort count: seed={seed}')
        by_id = {}
        for row in rows:
            vid = row['vehicle_id']
            require(vid not in by_id, f'Duplicate cohort ID: {vid}')
            by_id[vid] = row
        expected_ids = {r['vehicle_id'] for r in expected}
        require(set(by_id) == expected_ids,
                f'5.20d cohort IDs mismatch source demand: seed={seed}')
        members = {}
        scheduled = {}
        for r in expected:
            vid = r['vehicle_id']
            row = by_id[vid]
            require(isclose(float(row['scheduled_depart_s']), r['scheduled_depart_s'], 1e-7),
                    f'5.20d cohort depart mismatch: {vid}')
            in_csv = row['in_cohort'].strip().lower() in ('true', '1')
            require(in_csv == r['in_cohort'], f'5.20d cohort membership mismatch: {vid}')
            scheduled[vid] = float(r['scheduled_depart_s'])
            if r['in_cohort']:
                members[vid] = scheduled[vid]
        require(len(members) == EXPECTED_COHORT, 'Unexpected cohort size')
        cohorts[seed] = {
            'source': route['path'], 'route_sha256': route['sha256'],
            'cohort_csv': csvpath, 'cohort_csv_sha256': digest(csvpath),
            'all_scheduled': scheduled, 'members': members,
        }
    return cohorts


def frozen_jobs():
    """Reuse audited frozen-grid rules instead of declaring a new beta grid."""
    from audit_and_run_frozen_beta_grid import check_frozen, audit_job
    plan, jobs = check_frozen()
    for row in jobs:
        status, _meta = audit_job(plan, row, load_models=False)
        require(status == 'COMPLETE', f'Beta probe checkpoint incomplete: {row["job_id"]}')
    require(plan['validation_grid']['expected_validation_runs'] == 54,
            'Frozen plan validation count mismatch')
    require(plan['validation_sumo_seed'] == SUMO_SEED,
            'SUMO validation seed differs from frozen plan')
    require(plan['validation_grid']['time_end_seconds'] == HORIZON,
            'Evaluation end differs from frozen plan')
    require(plan['validation_grid']['cohort_scheduled_depart_seconds'] == '[300, 3600)',
            'Cohort boundary differs from frozen plan')
    return plan, jobs


def run_spec(job: dict, seed: int) -> dict:
    return {
        'run_id': f'{job["job_id"]}_validation{seed}',
        'job_id': job['job_id'],
        'variant': job['variant'],
        'beta': float(job['beta']),
        'training_seed': int(job['training_seed']),
        'validation_demand_seed': seed,
    }


def trip_data(path: Path):
    require(path.is_file(), f'Missing TripInfo XML: {path}')
    result = {}
    for _event, el in ET.iterparse(path, events=('end',)):
        if el.tag != 'tripinfo':
            continue
        vid = el.attrib.get('id')
        require(vid and vid not in result, f'Duplicate/invalid TripInfo id: {vid}')
        try:
            arrival = float(el.attrib['arrival'])
            duration = float(el.attrib['duration'])
            waiting = float(el.attrib['waitingTime'])
            timeloss = float(el.attrib['timeLoss'])
            departed = float(el.attrib['depart'])
            depart_delay = float(el.attrib['departDelay'])
        except (KeyError, ValueError) as exc:
            raise RuntimeError(f'Invalid TripInfo numerical data for {vid}') from exc
        require(all(math.isfinite(x) for x in (arrival, duration, waiting,
                                               timeloss, departed, depart_delay)),
                f'Non-finite TripInfo numerical data: {vid}')
        require(0 <= arrival <= HORIZON + 0.01 and 0 <= duration and 0 <= waiting,
                f'Invalid TripInfo times: {vid}')
        result[vid] = {
            'arrival_s': arrival, 'duration_s': duration,
            'waiting_s': waiting, 'time_loss_s': timeloss,
            'depart_s': departed, 'depart_delay_s': depart_delay,
        }
        el.clear()
    return result


def calculate_metrics(records: dict, source_cohort: dict, counters: dict):
    all_scheduled = source_cohort['all_scheduled']
    cohort = source_cohort['members']
    require(not (set(records) - set(all_scheduled)),
            'TripInfo contains vehicle IDs absent from demand route')
    require(int(counters['arrived_4200']) == len(records),
            'SUMO arrived number disagrees with TripInfo completed count')
    require(int(counters['departed_4200']) <= EXPECTED_FLEET,
            'SUMO departed count exceeds demand count')
    require(int(counters['arrived_4200']) <= EXPECTED_FLEET,
            'SUMO arrived count exceeds demand count')
    require(int(counters['remaining_4200']) >= 0 and int(counters['teleports_4200']) >= 0,
            'Invalid remaining/teleport count')
    # Allow sub-centisecond scheduling differences in TripInfo, never use them
    # to determine cohort membership (critical near 3600 boundary).
    for vid, trip in records.items():
        scheduled = all_scheduled[vid]
        observed = trip['depart_s'] - trip['depart_delay_s']
        require(abs(scheduled - observed) <= 0.035,
                f'Scheduled departure mismatch (not a rounding artifact): {vid} '
                f'route={scheduled} tripinfo={observed}')

    completed = [records[vid] for vid in cohort if vid in records]
    n = len(cohort)
    complete = len(completed)
    restricted = mean(
        (records[vid]['arrival_s'] if vid in records else float(HORIZON)) - scheduled
        for vid, scheduled in cohort.items()
    )
    # Waiting time is DESCRIPTIVE ONLY if any car is unfinished/teleported.
    rankable = (
        complete == n
        and int(counters['arrived_4200']) == EXPECTED_FLEET
        and int(counters['remaining_4200']) == 0
        and int(counters['teleports_4200']) == 0
        and int(counters['departed_4200']) == EXPECTED_FLEET
    )
    return {
        'cohort_size': n,
        'cohort_completed': complete,
        'cohort_unfinished': n - complete,
        'cohort_completion_pct': round(100 * complete / n, 6),
        'cohort_waiting_completed_s_DESCRIPTIVE': mean(t['waiting_s'] for t in completed) if completed else None,
        'cohort_travel_completed_s_DESCRIPTIVE': mean(t['duration_s'] for t in completed) if completed else None,
        'cohort_timeloss_completed_s_DESCRIPTIVE': mean(t['time_loss_s'] for t in completed) if completed else None,
        'cohort_restricted_scheduled_to_arrival_s': restricted,
        'all_demand_unfinished': EXPECTED_FLEET - int(counters['arrived_4200']),
        'all_demand_uninserted': EXPECTED_FLEET - int(counters['departed_4200']),
        'waiting_ranking_eligible': rankable,
    }


def evaluate(spec: dict, job: dict, cohort: dict) -> dict:
    import traci
    from sb3_contrib import MaskablePPO
    from multi_tls_parallel_env import MoscowTLSParallelEnv

    ckpt = TRAIN_OUTPUT / job['job_id'] / 'model.zip'
    metadata = TRAIN_OUTPUT / job['job_id'] / 'training_metadata.json'
    meta = json.loads(metadata.read_text(encoding='utf-8'))
    require(meta['checkpoint_sha256'] == digest(ckpt), 'Checkpoint changed since training')
    model = MaskablePPO.load(str(ckpt), device='cpu')
    require(model.observation_space.shape == (32,) and model.action_space.n == 2,
            'Model observation or action space differs from formal 32D contract')
    params = sum(int(p.numel()) for p in model.policy.parameters())
    require(params == 12739, 'Model policy parameter mismatch')

    runid = spec['run_id']
    tripfile = TRIPS / f'{runid}.xml'
    resultfile = RUNS / f'{runid}.json'
    require(not tripfile.exists() and not resultfile.exists(),
            f'Refusing to overwrite existing TripInfo or result: {runid}')
    TRIPS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    env = MoscowTLSParallelEnv(
        route_file=cohort['source'],
        tripinfo_output=tripfile,
        episode_seconds=HORIZON,
        decision_interval=DECISION_INTERVAL,
        demand_scale=4.0,
        min_green=10, max_green=30,
        include_neighbor_obs=(spec['variant'] == 'PPO-QPN'),
        pressure_beta=spec['beta'],
        enforce_action_masks=True,
        pad_local_to_32=True,
    )
    steps = 0
    counters = Counter()
    last_remaining = None
    last_3600_arrived = None
    mask_checks = 0
    one_choice = 0
    forced_mid = 0
    rejected = 0
    try:
        obs, _ = env.reset(seed=SUMO_SEED)
        require(tuple(env.agents) == AGENTS, 'Agent ordering mismatch')
        while env.agents:
            masks = np.stack([env.action_masks(a) for a in AGENTS]).astype(bool)
            observation_batch = np.stack([obs[a] for a in AGENTS]).astype(np.float32)
            require(masks.shape == (3, 2) and observation_batch.shape == (3, 32),
                    'Invalid observation/mask batch')
            require(np.all(masks.any(axis=1)), 'No available action in mask')
            actions, _ = model.predict(observation_batch, action_masks=masks,
                                       deterministic=True)
            actions = np.asarray(actions).reshape(-1)
            require(actions.shape == (3,), 'Policy did not return three actions')
            require(all(int(a) in (0, 1) and masks[i, int(a)] for i, a in enumerate(actions)),
                    'Policy sampled a masked action')
            payload = {agent: int(actions[i]) for i, agent in enumerate(AGENTS)}
            obs, rewards, term, trunc, infos = env.step(payload)
            steps += 1
            mask_checks += 3
            one_choice += int(np.sum(masks.sum(axis=1) == 1))
            tc = infos[AGENTS[0]]['traffic_counts']
            for key in ('departed', 'arrived', 'teleports'):
                counters[key] += int(tc[key])
            for a in AGENTS:
                require(math.isfinite(float(rewards[a])), 'Non-finite evaluation reward')
                rejected = max(rejected, int(infos[a]['rejected_switches']))
                forced_mid += sum(evt == 'forced_max_green' for evt in infos[a]['outcomes'][1:])
            require(not any(term.values()), 'Unexpected environment termination')
            now = int(infos[AGENTS[0]]['sim_time'])
            if now == MEASUREMENT_END:
                last_3600_arrived = counters['arrived']
            if all(trunc.values()):
                last_remaining = int(traci.simulation.getMinExpectedNumber())
                break
        require(steps == HORIZON // DECISION_INTERVAL,
                f'Wrong number of steps: {steps}')
    finally:
        env.close()

    require(rejected == 0 and forced_mid == 0, 'Mask mismatch in SUMO decision interval')
    require(last_remaining is not None and last_3600_arrived is not None,
            'Missing final SUMO simulation counts')
    counts = {
        'departed_4200': counters['departed'],
        'arrived_3600': last_3600_arrived,
        'arrived_4200': counters['arrived'],
        'remaining_4200': last_remaining,
        'teleports_4200': counters['teleports'],
    }
    records = trip_data(tripfile)
    metrics = calculate_metrics(records, cohort, counts)
    result = {
        **spec,
        'evaluation_status': 'VALIDATION_ONLY_NOT_TEST',
        'evaluation_deterministic': True,
        'sumo_seed': SUMO_SEED,
        'episode_seconds': HORIZON,
        'decision_ticks': steps,
        'mask_checks': mask_checks,
        'single_choice_masks': one_choice,
        'rejected_switches': rejected,
        'forced_mid_interval_switches': forced_mid,
        **counts,
        **metrics,
        'route_sha256': cohort['route_sha256'],
        'cohort_csv_sha256': cohort['cohort_csv_sha256'],
        'checkpoint_sha256': digest(ckpt),
        'tripinfo_sha256': digest(tripfile),
        'tripinfo_relpath': str(tripfile.relative_to(ROOT)).replace('\\', '/'),
    }
    resultfile.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return result


def read_existing(spec: dict, job: dict, cohort: dict) -> dict | None:
    runid = spec['run_id']
    tripfile = TRIPS / f'{runid}.xml'
    resultfile = RUNS / f'{runid}.json'
    if not tripfile.exists() and not resultfile.exists():
        return None
    require(tripfile.is_file() and resultfile.is_file(),
            f'PARTIAL output for {runid}, investigate; never silently overwrite')
    row = json.loads(resultfile.read_text(encoding='utf-8'))
    for key, value in spec.items():
        require(row.get(key) == value, f'{runid}: {key} mismatch')
    require(row['route_sha256'] == cohort['route_sha256'] and
            row['cohort_csv_sha256'] == cohort['cohort_csv_sha256'],
            f'{runid}: validation demand/cohort SHA drift')
    require(row['checkpoint_sha256'] == digest(TRAIN_OUTPUT / job['job_id'] / 'model.zip'),
            f'{runid}: checkpoint SHA drift')
    require(row['tripinfo_sha256'] == digest(tripfile),
            f'{runid}: TripInfo SHA drift')
    require(row.get('sumo_seed') == SUMO_SEED and row.get('decision_ticks') == 840,
            f'{runid}: simulation config drift')
    require(row.get('mask_checks') == 2520 and row.get('rejected_switches') == 0
            and row.get('forced_mid_interval_switches') == 0,
            f'{runid}: action-mask QA drift')
    require(row.get('evaluation_deterministic') is True and
            row.get('evaluation_status') == 'VALIDATION_ONLY_NOT_TEST',
            f'{runid}: evaluation status mismatch')
    require(row['cohort_size'] == EXPECTED_COHORT,
            f'{runid}: cohort size mismatch')
    return row


def evaluate_status(all_specs: list[tuple[dict, dict, dict]], *, verbose: bool):
    complete = []
    missing = []
    for spec, job, cohort in all_specs:
        result = read_existing(spec, job, cohort)
        if result is None:
            missing.append((spec, job, cohort))
            if verbose:
                print(f'MISSING {spec["run_id"]}')
        else:
            complete.append(result)
            if verbose:
                eligible = 'eligible' if result['waiting_ranking_eligible'] else 'INELIGIBLE'
                print(f'PASS    {spec["run_id"]} | arrived={result["arrived_4200"]}/1312 '
                      f'teleports={result["teleports_4200"]} | {eligible}')
    print(f'VALIDATION STATUS: complete={len(complete)}/54 missing={len(missing)}/54')
    return complete, missing


def select_beta(results: list[dict], plan: dict) -> dict:
    require(len(results) == 54, 'Refusing beta selection with incomplete validation grid')
    choices = []
    for beta in plan['beta_grid']:
        cases = [r for r in results if isclose(r['beta'], beta)]
        require(len(cases) == 18, f'Expected 18 validation runs for beta={beta}')
        eligible = all(r['waiting_ranking_eligible'] for r in cases)
        choices.append({
            'beta': float(beta),
            'cases': len(cases),
            'eligible': bool(eligible),
            'ineligible_cases': sum(not r['waiting_ranking_eligible'] for r in cases),
            'sum_teleports': sum(r['teleports_4200'] for r in cases),
            'sum_all_demand_unfinished': sum(r['all_demand_unfinished'] for r in cases),
            'mean_cohort_waiting_s_IF_ELIGIBLE': mean(
                r['cohort_waiting_completed_s_DESCRIPTIVE'] for r in cases
            ) if eligible else None,
            'mean_cohort_travel_s_IF_ELIGIBLE': mean(
                r['cohort_travel_completed_s_DESCRIPTIVE'] for r in cases
            ) if eligible else None,
        })
    feasible = [r for r in choices if r['eligible']]
    selected = min(feasible,
                   key=lambda r: (r['mean_cohort_waiting_s_IF_ELIGIBLE'],
                                  r['mean_cohort_travel_s_IF_ELIGIBLE'], r['beta'])) if feasible else None
    return {
        'status': ('VALIDATION_BETA_SELECTED_PROVISIONAL_NOT_FINAL_TEST' if selected
                   else 'NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT'),
        'selection_basis': plan['validation_grid']['selection'],
        'selected_beta': None if selected is None else selected['beta'],
        'selected': selected,
        'candidate_summary': choices,
        'mean_of_18_runs_unweighted_per_beta': True,
        'held_out_test_accessed': False,
        'validation_result_sha256': {r['run_id']: r['tripinfo_sha256'] for r in results},
    }


def self_test() -> None:
    # Test incomplete controller is never ranked by completed-only waiting.
    all_ids = {f'v{i}' for i in range(3)}
    source = {'all_scheduled': {vid: 300 + i for i, vid in enumerate(sorted(all_ids))},
              'members': {vid: 300 + i for i, vid in enumerate(sorted(all_ids))}}
    completed = {
        'v0': {'arrival_s': 500, 'duration_s': 90, 'waiting_s': 10,
               'time_loss_s': 22, 'depart_s': 400, 'depart_delay_s': 100},
        'v1': {'arrival_s': 600, 'duration_s': 80, 'waiting_s': 20,
               'time_loss_s': 30, 'depart_s': 450, 'depart_delay_s': 149},
    }
    counts = {'departed_4200': 2, 'arrived_4200': 2, 'remaining_4200': 1,
              'teleports_4200': 0}
    metrics = calculate_metrics(completed, source, counts)
    assert metrics['cohort_completed'] == 2 and metrics['cohort_unfinished'] == 1
    assert metrics['waiting_ranking_eligible'] is False
    assert metrics['cohort_restricted_scheduled_to_arrival_s'] > 0
    completed['v2'] = {'arrival_s': 650, 'duration_s': 100, 'waiting_s': 30,
                       'time_loss_s': 45, 'depart_s': 480, 'depart_delay_s': 178}
    counts = {'departed_4200': 3, 'arrived_4200': 3, 'remaining_4200': 0,
              'teleports_4200': 0}
    # This miniature self-test intentionally exercises the reference logic;
    # rankability remains false because full-demand 1312 condition fails.
    assert calculate_metrics(completed, source, counts)['waiting_ranking_eligible'] is False
    print('PASS: unfinished cohort vehicles cannot be selected by completed-only waiting')
    print('PASS: restricted scheduled-to-arrival includes every requested cohort ID')
    print('No project training/validation/test files read in self-test')
    print('STEP 5.20j SELF-TEST COMPLETED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument('--self-test', action='store_true')
    grp.add_argument('--audit', action='store_true')
    grp.add_argument('--next', action='store_true')
    grp.add_argument('--all', action='store_true')
    grp.add_argument('--select', action='store_true')
    args = parser.parse_args()
    print('=' * 94)
    print('STEP 5.20j — FROZEN BETA PROBE VALIDATION (NO HELD-OUT TEST)')
    print('=' * 94)
    if args.self_test:
        self_test()
        return
    plan, jobs = frozen_jobs()
    routes = read_manifest()
    cohorts = read_cohorts(routes)
    specs = [ (run_spec(job, seed), job, cohorts[seed])
              for job in jobs for seed in VALIDATION_SEEDS ]
    require(len(specs) == 54 and len({spec['run_id'] for spec, _, _ in specs}) == 54,
            'Not exactly 54 unique validation cases')
    complete, missing = evaluate_status(specs, verbose=args.audit)
    if args.audit:
        print('Held-out test XML and test outcomes accessed: NO')
        print('Beta selected: NO (audit mode)')
        print('STEP 5.20j READ-ONLY VALIDATION AUDIT COMPLETED')
        return
    if args.next or args.all:
        batch = missing[:1] if args.next else missing
        for index, (spec, job, cohort) in enumerate(batch, 1):
            print(f'RUNNING {spec["run_id"]} ({index}/{len(batch)})', flush=True)
            result = evaluate(spec, job, cohort)
            complete.append(result)
            print(f'PASS: {spec["run_id"]} | arrived={result["arrived_4200"]}/1312 '
                  f'| teleports={result["teleports_4200"]} '
                  f'| cohort={result["cohort_completed"]}/1200 '
                  f'| eligible={result["waiting_ranking_eligible"]}', flush=True)
        print(f'VALIDATION STATUS: complete={len(complete)}/54 missing={54-len(complete)}/54')
        print('Beta selected: NO; run --select ONLY after all 54 cases complete')
        print('Held-out test XML and test outcomes accessed: NO')
        print('STEP 5.20j VALIDATION EXECUTION COMPLETED')
        return
    require(not missing, 'Cannot select beta until all 54 validation runs are complete')
    selection = select_beta(complete, plan)
    outfile = OUTPUT / 'beta_selection_validation_v1.json'
    require(not outfile.exists(), f'Selection output already exists: {outfile}')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    outfile.write_text(json.dumps(selection, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('BETA VALIDATION SUMMARY:')
    for c in selection['candidate_summary']:
        print(f'  beta={c["beta"]:.2f} | eligible={c["eligible"]} '
              f'| failed_cases={c["ineligible_cases"]}/18 '
              f'| teleports={c["sum_teleports"]} '
              f'| uncompleted={c["sum_all_demand_unfinished"]} '
              f'| waiting_IF_ELIGIBLE={c["mean_cohort_waiting_s_IF_ELIGIBLE"]}')
    print('SELECTED COMMON BETA:', selection['selected_beta'])
    if selection['selected_beta'] is None:
        print('STOP: no beta meets frozen all-run eligibility; no ranking by censored waiting')
    print('Saved:', outfile)
    print('Held-out test XML and test outcomes accessed: NO')
    print('STEP 5.20j VALIDATION BETA SELECTION COMPLETED')


if __name__ == '__main__':
    main()
