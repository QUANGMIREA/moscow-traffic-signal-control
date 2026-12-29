r"""STEP 5.24a: freeze an explicit post-hoc V2 downstream-observation protocol.

CMD from .:
  .\.venv\Scripts\python.exe tests\v2_formal_freeze.py --self-test
  .\.venv\Scripts\python.exe tests\v2_formal_freeze.py --dry-run
  .\.venv\Scripts\python.exe tests\v2_formal_freeze.py --freeze
  .\.venv\Scripts\python.exe tests\v2_formal_freeze.py --audit

Uses Python stdlib for file I/O, imports v2_integrity_preflight only to VERIFY
existing source/demand hashes and metadata (no SUMO or test route access).
The V1 beta failure result is immutable; 0.10 is a fixed post-hoc V2 design
choice, not a V1-selected or validation-optimal beta.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import v2_integrity_preflight as vp

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests'
PREFREEZE = ROOT / '04_Experiments' / 'multi_agent_design' / 'formal_preflight' / 'v2_integrity_preflight_NOT_FROZEN_v1.json'
FORMAL_DIR = ROOT / '04_Experiments' / 'multi_agent_design' / 'v2_formal_train_v1'
OUT = PREFREEZE.parent / 'v2_formal_training_plan_FROZEN_v1.json'
OUT_HASH = PREFREEZE.parent / 'v2_formal_training_plan_FROZEN_v1.sha256'
OUT_JOBS = PREFREEZE.parent / 'v2_formal_training_jobs_FROZEN_v1.csv'
TRAINER = 'v2_formal_train_grid.py'
FREEZER = 'v2_formal_freeze.py'
BETAS = {'PPO-Q': 0.0, 'PPO-QN': 0.0, 'PPO-QP': 0.1, 'PPO-QPN': 0.1}
SEEDS = (11, 22, 33, 44, 55)
VARIANTS = ('PPO-Q', 'PPO-QN', 'PPO-QP', 'PPO-QPN')
TRAIN_SEEDS = tuple(range(51001, 51007))
DEV_SEEDS = (51007, 51008)
STEPS = 57600
EPISODE_SECONDS = 3600
HORIZON_SECONDS = 4200
N_STEPS = 256
PARAMS = 13251
SUMO_EVAL_SEED = 2028
COHORT_START = 300.0
COHORT_END = 3600.0
EXPECTED_VEHICLES = 1312
EXPECTED_COHORT = 1200


def need(ok: bool, message: str):
    if not ok:
        raise RuntimeError(message)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def frozen_bytes(obj: dict) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + '\n').encode('utf-8')


def job_label(variant: str, seed: int):
    need(variant in VARIANTS and seed in SEEDS, 'Unexpected V2 model job')
    return f'{variant.lower().replace("-", "_")}_v2_seed{seed}'


def jobs():
    return [
        {'variant': variant, 'training_seed': seed, 'pressure_beta': BETAS[variant],
         'job_id': job_label(variant, seed), 'agent_transitions': STEPS}
        for variant in VARIANTS for seed in SEEDS
    ]


def audit_prefreeze():
    need(PREFREEZE.is_file(), 'Missing 5.23 pre-freeze snapshot; run --snapshot FIRST')
    prior = json.loads(PREFREEZE.read_text(encoding='utf-8'))
    need(prior.get('status') == 'V2_SOURCE_DEMAND_PREFLIGHT_ONLY_NOT_FORMAL_PROTOCOL_FREEZE',
         'Unexpected 5.23 snapshot status')
    need(prior['scientific_status']['formal_protocol_freeze'] is False,
         'Unexpected pre-freeze protocol flag')
    need(prior['scientific_status']['v1_common_beta_selection'] ==
         'NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT', 'V1 outcome unexpectedly changed')
    now = vp.build()
    for field in ('sources_sha256', 'demand_files_verified',
                  'demand_manifest_sha256', 'movement_topology'):
        need(prior[field] == now[field], f'5.23 snapshot/source drift in {field}')
    # Freeze the numerical training stack as well as source/data; user-site cv2
    # may emit an ABI warning, but no dependency should silently change here.
    for package in ('numpy', 'torch', 'stable-baselines3', 'sb3-contrib',
                    'gymnasium', 'traci'):
        need(prior['runtime']['packages'].get(package) ==
             now['runtime']['packages'].get(package),
             f'Core Python runtime changed since 5.23: {package}')
    need(prior['runtime']['python'].split('.')[:2] ==
         now['runtime']['python'].split('.')[:2],
         'Python major/minor version changed since 5.23')
    candidate = prior['candidate_design_not_frozen']
    need(candidate['agent_transitions_per_model_exploratory'] == STEPS,
         'Candidate training budget inconsistent')
    need(candidate['pressure_beta'] == 0.1, 'Candidate diagnostic beta changed')
    need(candidate['training_seed_candidates'] == list(SEEDS),
         'Candidate training seeds changed')
    need(set(prior['demand_files_verified']) == {str(x) for x in TRAIN_SEEDS+DEV_SEEDS},
         'Unexpected demand seed set')
    return prior


def make_plan(prior: dict, *, freeze_time: str):
    snap_sha = sha(PREFREEZE)
    source_shas = dict(prior['sources_sha256'])
    for name in (TRAINER, FREEZER, 'v2_integrity_preflight.py'):
        path = TESTS / name
        need(path.is_file(), f'Missing protocol code file tests\\{name}')
        source_shas[name] = sha(path)
    need(len(jobs()) == 20 and len({j['job_id'] for j in jobs()}) == 20,
         'Formal grid must contain 20 unique jobs')
    need(STEPS % (N_STEPS * 3) == 0 and len(TRAIN_SEEDS) == 6,
         'Invalid rollout/demand count')
    return {
        'protocol': 'V2_DOWNSTREAM_COMMON_OBS_POST_HOC_PRETEST_FIXED_DESIGN',
        'revision': 1,
        'status': 'FROZEN_BEFORE_FORMAL_V2_TRAINING_AND_TEST',
        'frozen_utc': freeze_time,
        'project_scope': 'A2/A3/A4 are 3 TLS controllers at 2 physical intersections',
        'v1_result_unchanged': 'NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT',
        'post_hoc_disclosure': ('V2 was redesigned after inspecting V1 validation 62001..62003. '
                                 'New common downstream features address an observation hypothesis; '
                                 'no independent V2 validation results are claimed.'),
        'design': {
            'comparison': 'four-arm factorial queue/pressure reward x neighbor observation',
            'variants': list(VARIANTS),
            'local_features': 18, 'common_immediate_downstream_features': 4,
            'neighbor_or_zero_padding': 14, 'obs_dim': 36,
            'network': 'MlpPolicy separate pi/vf heads 64x64 Tanh, parameter sharing',
            'parameter_count': PARAMS, 'maskable_ppo': True,
            'action_interval_seconds': 5, 'min_green_seconds': 10,
            'max_green_seconds': 30,
            'reward_pressure_beta_by_variant': BETAS,
            'pressure_beta_choice': ('0.10 is a FIXED, POST-HOC V2 DESIGN VALUE, '
                                      'NOT optimal or chosen under V1 all-run eligibility'),
            'reward_and_signal_manager_changes_from_v1': 'none',
            'curriculum_train_seeds': list(TRAIN_SEEDS),
            'train_seeds': list(SEEDS),
            'episode_seconds': EPISODE_SECONDS,
            'sumo_demand_scale': 4.0,
            'agent_transitions_per_model': STEPS,
            'rollout_steps_per_agent': N_STEPS,
            'n_rollouts_per_model': STEPS // (3 * N_STEPS),
            'learning_rate': 0.0003, 'batch_size': 64,
            'n_epochs': 10, 'gamma': 0.99, 'gae_lambda': 0.95,
            'clip_range': 0.2,
            'total_models': 20, 'total_agent_transitions': 20*STEPS,
            'device': 'cpu', 'torch_threads': 1,
        },
        'evaluation_precommitment': {
            'internal_dev_demand_seeds': list(DEV_SEEDS),
            'internal_dev_limitation': ('51007/51008 were used during V1 training, so '
                                        'are not independent from the entire research history'),
            'prior_validation_seeds_620xx': 'already inspected in V1; NOT fresh V2 holdout',
            'heldout_test_demand_seeds': [73001,73002,73003,73004,73005],
            'heldout_test_data': 'not opened at freeze; use only after 20 valid checkpoints',
            'eval_sumo_seed_fixed': SUMO_EVAL_SEED,
            'eval_horizon_seconds': HORIZON_SECONDS,
            'warmup_seconds': COHORT_START,
            'cohort_depart_window': '[300,3600)',
            'expected_vehicles': EXPECTED_VEHICLES,
            'expected_cohort_vehicles': EXPECTED_COHORT,
            'policy_inference': 'deterministic with pre-step action masks',
            'primary_eligibility': ('all 1312 vehicles arrived, remaining=0, teleport=0; '
                                    'otherwise do not rank ordinary cohort waiting'),
            'secondary_ineligible_metrics': ('cohort completion, teleports, and '
                                              'scheduled-departure to censored end-of-horizon '
                                              'lower bound; not waiting time'),
            'model_selection_after_freeze': 'NO model, seed or beta selection from development/old validation',
            'analysis_unit': 'demand seed, replicate training seeds as paired/blocking factor',
            'reporting': ('all four arms and all five training seeds; paired completion and '
                          'waiting only for eligible runs; no success claim based on completed-only waiting'),
            'test_runs_planned': 4*5*5,
            'formal_test_execution_script': 'TO_BE_IMPLEMENTED_AND_HASH_FROZEN_BEFORE_TEST',
        },
        'inputs_integrity': {
            'pre_freeze_snapshot_sha256': snap_sha,
            'source_sha256': source_shas,
            'train_and_internal_dev_demands_sha256': prior['demand_files_verified'],
            'demand_manifest_sha256': prior['demand_manifest_sha256'],
            'movement_topology': prior['movement_topology'],
            'runtime_original_preflight': prior['runtime'],
        },
        'jobs': jobs(),
        'no_v1_620xx_or_test_730xx_route_xml_read': True,
        'notices': [
            'Formal V2 is a post-hoc design revision based on inspected V1 validation.',
            'The V1 beta-selection failure remains a standalone reported outcome.',
            'No inferential claim is pre-authorized by these diagnostics alone.',
            'Do not use V2 exploratory checkpoints as formal checkpoints.',
        ],
    }


def verify_plan():
    """The only entrypoint allowed to authorize formal training."""
    need(OUT.is_file() and OUT_HASH.is_file() and OUT_JOBS.is_file(),
         'Formal freeze missing; no training authorized')
    plan_bytes = OUT.read_bytes()
    planned_sha = OUT_HASH.read_text(encoding='ascii').strip()
    need(planned_sha == hashlib.sha256(plan_bytes).hexdigest(), 'FROZEN plan checksum mismatch')
    plan = json.loads(plan_bytes)
    need(plan['status'] == 'FROZEN_BEFORE_FORMAL_V2_TRAINING_AND_TEST' and
         plan['v1_result_unchanged'] == 'NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT',
         'Not a valid formal V2 frozen protocol')
    need(plan['jobs'] == jobs(), 'Frozen grid differs from 20 pre-specified jobs')
    need(plan['design']['reward_pressure_beta_by_variant'] == BETAS,
         'Frozen beta design changed')
    need(plan['design']['total_models'] == 20 and
         plan['design']['agent_transitions_per_model'] == STEPS,
         'Frozen budget changed')
    need(plan['evaluation_precommitment']['heldout_test_data'].startswith('not opened'),
         'Invalid heldout commitment')
    with OUT_JOBS.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        need(reader.fieldnames == list(jobs()[0]), 'Frozen job CSV schema mismatch')
        entries = list(reader)
    need(len(entries) == 20, 'Frozen job CSV rows != 20')
    for row, original in zip(entries, jobs()):
        need(row['job_id'] == original['job_id'] and
             row['variant'] == original['variant'] and
             int(row['training_seed']) == original['training_seed'] and
             float(row['pressure_beta']) == original['pressure_beta'] and
             int(row['agent_transitions']) == STEPS,
             'Frozen job CSV mismatch')
    prior = audit_prefreeze()
    need(sha(PREFREEZE) == plan['inputs_integrity']['pre_freeze_snapshot_sha256'],
         'Pre-freeze snapshot bytes changed')
    for name, expected in plan['inputs_integrity']['source_sha256'].items():
        need(sha(TESTS/name) == expected, f'Frozen source changed: {name}')
    need(prior['movement_topology'] == plan['inputs_integrity']['movement_topology'],
         'Frozen movement topology changed')
    need(prior['demand_files_verified'] == plan['inputs_integrity']['train_and_internal_dev_demands_sha256'],
         'Frozen demand files changed')
    return plan, planned_sha


def write_plan(plan):
    for path in (OUT, OUT_HASH, OUT_JOBS):
        need(not path.exists(), f'Refusing to overwrite: {path}')
    need(not FORMAL_DIR.exists(), 'Formal model directory already exists; refusing late freeze')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create; if interrupted between files, do NOT silently overwrite.
    plan_bytes = frozen_bytes(plan)
    with OUT.open('xb') as f: f.write(plan_bytes)
    with OUT_HASH.open('x', encoding='ascii') as f:
        f.write(hashlib.sha256(plan_bytes).hexdigest() + '\n')
    with OUT_JOBS.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(jobs()[0]))
        writer.writeheader()
        writer.writerows(jobs())
    verify_plan()
    return hashlib.sha256(plan_bytes).hexdigest()


def self_test():
    need(len(jobs()) == 20 and len({j['job_id'] for j in jobs()}) == 20,
         'Job grid cardinality failure')
    need({j['pressure_beta'] for j in jobs() if j['variant'].endswith('P')} == {0.1},
         'Pressure beta grid changed')
    need(all(j['pressure_beta'] == 0 for j in jobs() if j['variant'] in ('PPO-Q','PPO-QN')),
         'Queue reward must have no pressure penalty')
    need(STEPS//(3*N_STEPS) == 75, 'Rollout count mismatch')
    # Test plan serialization and tamper-detection with no project input.
    mock = {'status': 'frozen', 'jobs': jobs()}
    with TemporaryDirectory() as d:
        path = Path(d)/'plan.json'
        digest = Path(d)/'sha.txt'
        path.write_bytes(frozen_bytes(mock))
        digest.write_text(sha(path), encoding='ascii')
        need(digest.read_text() == sha(path), 'Synthetic plan validation failed')
        path.write_bytes(path.read_bytes()+b' ')
        need(digest.read_text() != sha(path), 'Synthetic plan tampering not detected')
    print('PASS: 4x5=20 frozen V2 jobs, 57600 transitions/model, 75 rollouts/model')
    print('PASS: fixed post-hoc beta=0.10 for QP/QPN; Q/QN beta=0; no beta selection')
    print('PASS: hash-negative control rejects tampered frozen plan')
    print('PASS: self-test reads NO project files and writes NO project outputs')
    print('STEP 5.24 V2 FORMAL FREEZE SELF-TEST COMPLETED')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    flags = p.add_mutually_exclusive_group(required=True)
    for name in ('self-test','dry-run','freeze','audit'):
        flags.add_argument('--'+name, action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if args.audit:
        plan, digest = verify_plan()
        print('PASS: FROZEN V2 training plan + 20 jobs + all source/demand SHA256 verified')
        print('Frozen SHA256:', digest)
        print('Budget:',plan['design']['total_agent_transitions'],'agent transitions')
        print('Held-out test routes/outcomes opened: NO')
        print('STEP 5.24 V2 FROZEN PLAN AUDIT COMPLETED')
        return
    prior = audit_prefreeze()
    plan = make_plan(prior, freeze_time=datetime.now(timezone.utc).isoformat())
    print('='*92)
    print('STEP 5.24 — FORMAL V2 PLAN PRE-FREEZE (POST-HOC DESIGN DISCLOSED)')
    print('='*92)
    print('PASS: 5.23 pre-freeze snapshot and all 9 dependency hashes match current sources')
    print('PASS: exactly 6 TRAIN + 2 internal DEV routes verified; no 620xx or 730xx XML opened')
    print('PASS: 4 arms x 5 seeds = 20 jobs; 57600 transitions/model; 1,152,000 total')
    print('Design choice: fixed beta=0.10 (NOT selected/optimal in V1)')
    print('Previous validation 620xx: POST-HOC design information, not fresh V2 holdout')
    if args.dry_run:
        print('DRY RUN: no files created; no training; no test data accessed')
    else:
        digest = write_plan(plan)
        print('Saved frozen plan:', OUT)
        print('Saved plan SHA256:', OUT_HASH)
        print('Saved 20-job list:', OUT_JOBS)
        print('Frozen plan SHA256:', digest)
        print('Formal V2 TRAINING plan frozen; TEST code still needs pre-test freeze')
    print('STEP 5.24 V2 FORMAL FREEZE COMMAND COMPLETED')

if __name__ == '__main__':
    main()
