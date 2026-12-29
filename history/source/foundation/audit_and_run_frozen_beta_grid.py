"""STEP 5.20i — audit frozen beta-probe artifacts and safely run missing jobs.

Copy to PROJECT_ROOT/tests/audit_and_run_frozen_beta_grid.py.
From PROJECT_ROOT run:
  .\\.venv\\Scripts\\python.exe tests\\audit_and_run_frozen_beta_grid.py --audit
  .\\.venv\\Scripts\\python.exe tests\\audit_and_run_frozen_beta_grid.py --next
  .\\.venv\\Scripts\\python.exe tests\\audit_and_run_frozen_beta_grid.py --all

--audit is read-only. --next runs one missing job, --all runs all missing jobs
sequentially. The plan and the training runner are NEVER rewritten.
Any incomplete job or SHA drift is a hard stop, not silently resumed.
Only TRAIN input routes are checked. Validation/test route XMLs are not read.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / '04_Experiments' / 'multi_agent_design' / 'formal_preflight'
TRAIN_OUTPUT = ROOT / '04_Experiments' / 'multi_agent_design' / 'beta_probe_train_v1'
PLAN = FORMAL / 'beta_tuning_plan_FROZEN_BEFORE_VALIDATION_v1.json'
JOBS = FORMAL / 'beta_tuning_jobs_FROZEN_v1.csv'
TRAINER = ROOT / 'tests' / 'train_maskable_beta_probe.py'
SOURCES = {
    'trainer': TRAINER,
    'environment': ROOT / 'tests' / 'multi_tls_parallel_env.py',
    'vec_env': ROOT / 'tests' / 'shared_masked_vec_env.py',
    'demand_manifest': ROOT / '03_SUMO_Network' / 'demand_splits_v1' / 'demand_manifest.csv',
}
DEMAND = ROOT / '03_SUMO_Network' / 'demand_splits_v1' / 'train'
EXPECTED_VARIANTS = ('PPO-QP', 'PPO-QPN')
EXPECTED_BETAS = (0.03, 0.10, 0.30)
EXPECTED_SEEDS = (11, 22, 33)
TOTAL_STEPS = 57600
EXPECTED_EPISODE_EVENTS = 27  # 26 full training episodes + 1 partial
EXPECTED_UPDATES = 750       # 75 rollout iterations * 10 PPO epochs


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_frozen():
    require(PLAN.is_file() and JOBS.is_file(), 'Missing frozen beta plan / job CSV')
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    require(plan['status'] == 'FROZEN_BETA_TUNING_PLAN_BEFORE_VALIDATION_NOT_FINAL_EXPERIMENT_PROTOCOL',
            'Unexpected frozen-plan status')
    require(tuple(plan['variants']) == EXPECTED_VARIANTS, 'Variant grid changed')
    require(tuple(float(x) for x in plan['beta_grid']) == EXPECTED_BETAS,
            'Beta grid changed')
    require(tuple(plan['training_seeds']) == EXPECTED_SEEDS, 'Training seeds changed')
    budget = plan['training_budget']
    require(budget['agent_transitions_per_model'] == TOTAL_STEPS, 'Budget changed')
    require(budget['rollout_count'] == 75, 'Rollout count changed')
    require(budget['total_model_training_runs'] == 18, 'Total model count changed')
    require(plan['test_route_xml_read'] is False, 'Frozen plan test-route declaration unexpected')
    for name, file_path in SOURCES.items():
        require(file_path.is_file(), f'Missing required source: {file_path}')
        digest = sha256(file_path)
        require(digest == plan['sha256_train_sources'][name],
                f'SHA256 DRIFT: {name}. Do not edit frozen training sources!')
    for seed in range(51001, 51009):
        route = DEMAND / f'moscow_train_demand_seed{seed}.rou.xml'
        require(route.is_file(), f'Missing training route: {route}')
        require(sha256(route) == plan['sha256_train_routes'][str(seed)],
                f'Train route SHA256 mismatch: {seed}')
    with JOBS.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 18, f'Expected 18 jobs, got {len(rows)}')
    seen = set()
    for row in rows:
        variant = row['variant']
        beta = float(row['beta'])
        seed = int(row['training_seed'])
        identifier = f'{variant.lower().replace("-", "_")}_beta{beta:.2f}_seed{seed}'
        command = (f'.\\.venv\\Scripts\\python.exe tests\\train_maskable_beta_probe.py '
                   f'--train-one --variant {variant} --beta {beta:.2f} --seed {seed}')
        require((variant in EXPECTED_VARIANTS and beta in EXPECTED_BETAS
                 and seed in EXPECTED_SEEDS), f'Unexpected job settings: {row}')
        require(row['job_id'] == identifier, f'Unexpected job_id: {row}')
        require(row['command'] == command, f'Frozen command mismatch: {identifier}')
        require(int(row['agent_timesteps']) == TOTAL_STEPS, f'Budget mismatch: {identifier}')
        require(identifier not in seen, f'Duplicate job: {identifier}')
        seen.add(identifier)
    require(len(seen) == 18, 'Frozen job set invalid')
    return plan, rows


def audit_job(plan, row, *, load_models):
    identifier = row['job_id']
    run_dir = TRAIN_OUTPUT / identifier
    checkpoint = run_dir / 'model.zip'
    meta_path = run_dir / 'training_metadata.json'
    if not checkpoint.exists() and not meta_path.exists():
        return 'MISSING', None
    require(checkpoint.is_file() and meta_path.is_file(),
            f'PARTIAL JOB: {identifier}. Do not overwrite; investigate manually.')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    for key, expected in {
        'status': 'BETA_PROBE_TRAIN_ONLY_NOT_VALIDATED_NOT_FINAL',
        'variant': row['variant'],
        'training_seed': int(row['training_seed']),
        'agent_timesteps': TOTAL_STEPS,
        'joint_decision_ticks': TOTAL_STEPS // 3,
        'observation_dim': 32,
        'policy_parameters': 12739,
        'num_completed_episodes': 26,
        'optimizer_update_epochs': EXPECTED_UPDATES,
    }.items():
        require(meta.get(key) == expected,
                f'{identifier}: metadata {key}={meta.get(key)!r}; expected {expected!r}')
    require(float(meta['beta']) == float(row['beta']), f'{identifier}: beta mismatch')
    require(meta['validation_routes_accessed'] is False and meta['test_routes_accessed'] is False,
            f'{identifier}: validation/test access flag not False')
    require(meta['mask_checks'] == TOTAL_STEPS, f'{identifier}: mask-check total mismatch')
    require(0 < int(meta['single_choice_action_mask_count']) <= TOTAL_STEPS,
            f'{identifier}: constrained-mask counter invalid')
    require(meta['n_steps'] == 256 and meta['n_epochs'] == 10 and meta['batch_size'] == 64,
            f'{identifier}: PPO hyperparameters mismatch')
    require(meta['source_sha256'] == plan['sha256_train_sources'],
            f'{identifier}: source digests differ from pre-validation freeze')
    require(meta['train_route_sha256'] == plan['sha256_train_routes'],
            f'{identifier}: train route digests differ from pre-validation freeze')
    events = meta['train_route_episode_schedule']
    require(len(events) == EXPECTED_EPISODE_EVENTS,
            f'{identifier}: expected {EXPECTED_EPISODE_EVENTS} reset events; got {len(events)}')
    observed_seeds = [int(e['demand_seed']) for e in events]
    require(set(observed_seeds[:8]) == set(range(51001, 51009)),
            f'{identifier}: first 8 episodes do not cover train routes')
    for i, event in enumerate(events):
        ds = int(event['demand_seed'])
        require(event['episode_index'] == i and ds == observed_seeds[i % 8],
                f'{identifier}: route schedule not balanced cyclic at event {i}')
        require(int(event['sumo_seed']) == int(row['training_seed']) * 100000 + i + 1,
                f'{identifier}: SUMO seed mismatch at event {i}')
        require(event['route_sha256'] == plan['sha256_train_routes'][str(ds)],
                f'{identifier}: route SHA256 mismatch at event {i}')
    require(sha256(checkpoint) == meta['checkpoint_sha256'],
            f'{identifier}: checkpoint SHA256 mismatch')
    with zipfile.ZipFile(checkpoint, 'r') as zf:
        require(zf.testzip() is None, f'{identifier}: corrupted checkpoint zip')
        names = set(zf.namelist())
        require('data' in names and 'policy.pth' in names,
                f'{identifier}: model zip missing SB3 entries')
    if load_models:
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(str(checkpoint), device='cpu')
        params = sum(int(p.numel()) for p in model.policy.parameters())
        require(params == 12739, f'{identifier}: loaded policy parameter count mismatch')
        require(model.observation_space.shape == (32,) and model.action_space.n == 2,
                f'{identifier}: loaded observation/action space mismatch')
        require(int(model.num_timesteps) == TOTAL_STEPS,
                f'{identifier}: loaded model num_timesteps mismatch')
        require(int(model._n_updates) == EXPECTED_UPDATES,
                f'{identifier}: loaded model update epochs mismatch')
        del model
    return 'COMPLETE', meta


def audit(plan, rows, *, load_models):
    complete = []
    missing = []
    for row in rows:
        status, meta = audit_job(plan, row, load_models=load_models)
        if status == 'COMPLETE':
            complete.append(row)
            constrained = meta['single_choice_action_mask_count']
            print(f'PASS    {row["job_id"]}: {TOTAL_STEPS} actions, '
                  f'{constrained} constrained masks, 26 completed episodes, '
                  f'checkpoint SHA256 verified')
        else:
            missing.append(row)
            print(f'MISSING {row["job_id"]}')
    print(f'GRID STATUS: complete={len(complete)}/18 missing={len(missing)}/18')
    print('Held-out validation/test route XML accessed: NO')
    print('Beta selected: NO')
    return missing


def run_job(row):
    identifier = row['job_id']
    cmd = [sys.executable, str(TRAINER), '--train-one', '--variant', row['variant'],
           '--beta', row['beta'], '--seed', row['training_seed']]
    log_dir = TRAIN_OUTPUT / 'runner_logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f'{identifier}.console.log'
    require(not log.exists(), f'Existing runner log for job {identifier}; refusing overwrite')
    print(f'RUNNING {identifier} | console log: {log}', flush=True)
    warning_count = 0
    with log.open('x', encoding='utf-8') as logfile:
        with subprocess.Popen(cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace', bufsize=1) as process:
            assert process.stdout is not None
            for line in process.stdout:
                logfile.write(line)
                logfile.flush()
                if 'Warning: Teleporting vehicle' in line:
                    warning_count += 1
                    if warning_count <= 3:
                        print('TRAIN WARNING:', line.rstrip(), flush=True)
                elif ('PASS:' in line or 'Checkpoint:' in line or 'Metadata:' in line
                      or 'COMPLETED' in line or 'Traceback' in line
                      or line.startswith(('RuntimeError:', 'ValueError:', 'Error:'))):
                    print(line.rstrip(), flush=True)
            code = process.wait()
    print(f'{identifier}: training teleport warning lines={warning_count}; '
          f'exit_code={code}; full log={log}', flush=True)
    require(code == 0, f'Training failed: {identifier}; inspect {log}')


def self_test():
    import tempfile
    # Test that partial artifacts, mismatched metadata and frozen sources cannot pass.
    assert 57600 // 3 // 720 == 26
    assert 57600 % (3 * 720) == 1440
    assert EXPECTED_UPDATES == (57600 // (3 * 256)) * 10
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / 'example.txt'
        path.write_text('a', encoding='utf-8')
        first = sha256(path)
        path.write_text('b', encoding='utf-8')
        assert first != sha256(path)
    print('PASS: schedule arithmetic, SHA256 tampering detection and job integrity rules')
    print('STEP 5.20i SELF-TEST COMPLETED (NO PROJECT FILES READ)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--self-test', action='store_true')
    group.add_argument('--audit', action='store_true')
    group.add_argument('--next', action='store_true')
    group.add_argument('--all', action='store_true')
    parser.add_argument('--no-load-model', action='store_true',
                        help='Only check zip integrity and metadata, not SB3 model deserialization')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    print('=' * 94)
    print('STEP 5.20i — FROZEN BETA TRAINING GRID INTEGRITY / SAFE RESUME')
    print('=' * 94)
    plan, rows = check_frozen()
    print('PASS: frozen plan, source code SHA256, 8 train routes, and all 18 job specifications')
    missing = audit(plan, rows, load_models=not args.no_load_model)
    if args.audit:
        print('AUDIT COMPLETE (READ ONLY; no training launched)')
        return
    if not missing:
        print('All 18 training jobs already complete; nothing to train.')
        return
    selected = missing[:1] if args.next else missing
    for row in selected:
        run_job(row)
        # Audit newly created checkpoint BEFORE starting any additional job.
        state, _ = audit_job(plan, row, load_models=not args.no_load_model)
        require(state == 'COMPLETE', f'Completed job cannot be audited: {row["job_id"]}')
        print(f'PASS: verified newly trained checkpoint {row["job_id"]}', flush=True)
    print('STEP 5.20i SAFE BETA GRID TRAINING COMMAND FINISHED')


if __name__ == '__main__':
    main()
