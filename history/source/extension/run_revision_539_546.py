
"""Run the audited teacher revision in sequence, with explicit implementation gates."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import zipfile

from teacher_revision_common import (
    BASE, ROOT, NAMES, EXPECTED, HISTORICAL, audit, design, folder, freeze, need, read,
    run, self_test, sha, smoke, summary, write,
)

LATER = {43: 'step_5_43_multi_demand', 44: 'step_5_44_independent_validation',
         45: 'step_5_45_mp_decisions', 46: 'step_5_46_computational_cost'}
IMPLEMENTED = (39, 40, 41, 42, *LATER)
REUSE_COUNTS = {**HISTORICAL, 43: 100}
RESUME = r'.\.venv\Scripts\python.exe tests\run_revision_539_546.py --resume'
MODE = 'FULL'
NEW_TRAIN = {41: 10, 42: 30, 43: 10}


def atomic_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                         encoding='utf-8')
    temporary.replace(path)


def frozen_sources():
    base = BASE.parent
    paths = [ROOT / 'Codex_Research_Steps_5_39_to_5_46.md']
    paths.extend(p for p in (ROOT / 'tests').glob('*.py')
                 if not (p.name.startswith(('teacher_revision_', 'run_revision_539_546',
                                           *tuple(f'step_5_{s}' for s in NAMES)))))
    for pattern in ('**/plan.json', '**/summary/summary.json', '**/metadata.json',
                    '**/*FROZEN*.sha256', '**/model.zip', '**/model.pt', '**/model.npz',
                    '**/replay_integrity.json'):
        paths.extend(p for p in base.glob(pattern) if BASE not in p.parents and 'staging' not in p.parts)
    paths.extend((ROOT / '06_Reproducibility/step_5_32_reference').glob('*.json'))
    return sorted(set(paths))


def manifest(paths):
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def preflight():
    BASE.mkdir(parents=True, exist_ok=True)
    import numpy, torch, gymnasium, traci, sb3_contrib, matplotlib

    exe = shutil.which('sumo') or str(Path(os.environ.get('SUMO_HOME', r'C:\Program Files (x86)\SUMO')) /
                                         'bin' / 'sumo.exe')
    version = subprocess.check_output([exe, '--version'], text=True).splitlines()[0]
    need('1.28.0' in version, f'Unexpected SUMO version: {version}')
    env = {'python': sys.executable, 'python_version': sys.version, 'system': platform.platform(),
           'cpu': platform.processor(), 'logical_cpus': os.cpu_count(),
           'disk_free_bytes': shutil.disk_usage(ROOT).free, 'sumo_home': os.environ.get('SUMO_HOME'),
           'sumo_executable': exe, 'sumo_version': version, 'traci': traci.__file__,
           'packages': {p: importlib.metadata.version(p) for p in
                        ('numpy', 'torch', 'gymnasium', 'stable-baselines3', 'sb3-contrib', 'matplotlib')},
           'optional_cv2_blocked_for_vector_policies': True, 'final_mode': MODE}
    if not (BASE / 'environment.json').exists():
        write(BASE / 'environment.json', env)
    source = BASE / 'source_manifest.sha256'
    if not source.exists():
        source.write_text(''.join(f'{d}  {n}\n' for n, d in manifest(frozen_sources()).items()),
                          encoding='utf-8')
    verify_sources()
    print(f"PASS imports and SUMO executable; {env['disk_free_bytes'] / 1024**3:.1f} GiB free", flush=True)


def verify_sources():
    src = BASE / 'source_manifest.sha256'
    for line in src.read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        need(sha(ROOT / name) == digest, f'Historical source drift: {name}')


def plan():
    for step in (39, 40):
        design(step)
    path = BASE / 'pipeline_plan.json'
    if not path.exists():
        write(path, {'final_mode': MODE, 'workers': 1, 'steps':
                     [{'step': f'5.{s}', 'name': NAMES[s], 'new_eval_planned': EXPECTED[s],
                       'historical_eval_planned': REUSE_COUNTS.get(s, 0),
                       'new_models_planned': NEW_TRAIN.get(s, 0)} for s in NAMES],
                     'notes': ['5.43 assumes 100 dev evaluations can be proven compatible',
                               'Final routes generation is gated by model and statistical freeze']})
    print(path, flush=True)


def status():
    state = {}
    manifest_rows = []
    for s in NAMES:
        d = folder(s)
        files = list((d / 'completed').glob('*/result.json'))
        frozen = d / 'plan.json'
        expected_reused = REUSE_COUNTS.get(s, 0)
        reuse = len(read(frozen)['reused']) if frozen.exists() else 0
        attempts = 0
        for f in (d / 'staging').glob('*/attempt.json'):
            attempts += read(f)['exit_code'] != 0
        state[f'5.{s}'] = {'name': NAMES[s],
            'state': 'COMPLETE' if (d / 'summary/summary.json').exists() else
                'PARTIAL' if d.exists() else 'PENDING' if s in IMPLEMENTED else 'NOT_IMPLEMENTED',
            'new_completed': len(files), 'new_expected': EXPECTED[s], 'verified_reuse': reuse,
            'reuse_expected': expected_reused, 'failed_attempts': attempts,
            'smoke_pass': (d / 'smoke.json').is_file(), 'frozen': frozen.exists()}
        if s in NEW_TRAIN:
            model_marker = 'training_integrity.json' if s in (42,43) else 'checkpoints.json'
            state[f'5.{s}']['new_models_completed'] = len(list((d / 'models').glob(f'*/{model_marker}')))
            state[f'5.{s}']['new_models_expected'] = NEW_TRAIN[s]
        if s == 42 and frozen.exists():
            state[f'5.{s}']['verified_historical_model_inputs'] = 30
        for p in files:
            r = read(p)
            manifest_rows.append({'step': f'5.{s}', 'id': p.parent.name, 'origin': 'new',
                                  'result_sha': sha(p), 'route_sha': r['route_sha'],
                                  'model_sha': r['model_sha'], 'trip_sha': r['tripinfo_sha'],
                                  'source': p.parent.relative_to(ROOT).as_posix()})
        if frozen.exists():
            for e in read(frozen)['reused']:
                manifest_rows.append({'step': f'5.{s}', 'id': e['source'].split('/')[-1],
                 'origin': 'historical', 'result_sha': e['result_sha'], 'route_sha': None,
                 'model_sha': e.get('model_sha'), 'trip_sha': e['trip_sha'], 'source': e['source']})
    BASE.mkdir(exist_ok=True, parents=True)
    atomic_json(BASE / 'pipeline_status.json', {'steps': state, 'final_mode': MODE,
                'disk_free_bytes': shutil.disk_usage(ROOT).free, 'resume': RESUME})
    if manifest_rows:
        tmp = BASE / 'case_manifest.tmp'
        with tmp.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=manifest_rows[0])
            writer.writeheader()
            writer.writerows(manifest_rows)
        tmp.replace(BASE / 'case_manifest.csv')
    return state


def learning_step():
    import step_5_41_extended_learning as learning

    # Both original 5.41 evaluators store the legacy name. Keep the
    # training/evaluation source hash pinned by the 5.41 frozen plan.
    learning.LB = 'cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s'
    return learning


def execute(selected, start_at=None):
    start = int(start_at.split('.')[-1]) if start_at else min(NAMES)
    picked = [int(selected.split('.')[-1])] if selected else [s for s in NAMES if s >= start]
    for step in picked:
        if step not in IMPLEMENTED:
            raise RuntimeError(f'5.{step} is not implemented; no final routes/results opened')
        if step == 41:
            learning_step().execute()
            status()
            verify_sources()
            continue
        if step == 42:
            import step_5_42_reward_optimization as reward

            need((folder(41) / 'summary/summary.json').is_file(), 'Complete 5.41 before 5.42')
            reward.execute()
            status()
            verify_sources()
            continue
        if step in LATER:
            need((folder(step - 1) / 'summary/summary.json').is_file(), f'Complete 5.{step-1} first')
            import_module(LATER[step]).execute()
            status()
            verify_sources()
            continue
        self_test(step)
        smoke(step)
        freeze(step)
        status()
        run(step, once=False)
        audit(step)
        summary(step)
        status()
        verify_sources()
    if 46 in picked and all((folder(s) / 'summary/summary.json').is_file() for s in NAMES):
        from teacher_revision_final import publish

        print(publish(status()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    for op in ('preflight', 'plan', 'all', 'resume', 'audit', 'summary', 'status'):
        actions.add_argument('--' + op, dest='action', action='store_const', const=op)
    actions.add_argument('--step', choices=[f'5.{s}' for s in NAMES])
    parser.add_argument('--start-at', choices=[f'5.{s}' for s in NAMES], help='first step when using --resume')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.start_at and args.action != 'resume':
        parser.error('--start-at requires --resume')
    need(args.workers == 1, 'Only serial execution is validated')
    if args.action == 'status':
        print(json.dumps(status(), ensure_ascii=False, indent=2))
        return
    preflight()
    if args.action == 'preflight':
        return
    plan()
    if args.action == 'plan':
        return
    if args.action in ('audit', 'summary'):
        for step in IMPLEMENTED:
            if (folder(step) / 'plan.json').exists():
                if step in LATER:
                    import_module(LATER[step]).audit(publish=args.action == 'summary')
                    continue
                if step == 42:
                    import step_5_42_reward_optimization as reward

                    reward.process(produce=False, publish=args.action == 'summary')
                    continue
                if step == 41:
                    learning = learning_step()
                    digest = learning.freeze()
                    checkpoints, records = learning.audit(digest)
                    if args.action == 'summary' and len(records) == 180:
                        learning.summary(digest, checkpoints, records)
                    continue
                result = audit(step)
                if args.action == 'summary' and result[1]:
                    summary(step)
        current = status()
        if args.action == 'summary' and all(v['state'] == 'COMPLETE' for v in current.values()):
            from teacher_revision_final import publish

            print(publish(current), flush=True)
        return
    lock = BASE / 'runner.lock'
    try:
        lock.mkdir()
    except FileExistsError as e:
        raise RuntimeError(f'Exclusive runner lock exists: {lock}; verify original PID before removing') from e
    owner = lock / 'owner.json'
    try:
        write(owner, {'pid': os.getpid(), 'started_unix': time.time()})
        execute(args.step, args.start_at)
    finally:
        try:
            status()
        finally:
            if owner.exists():
                owner.unlink()
            lock.rmdir()


if __name__ == '__main__':
    main()


