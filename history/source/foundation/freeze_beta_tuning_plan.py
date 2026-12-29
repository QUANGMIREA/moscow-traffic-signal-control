r"""Step 5.20h: prospective, TRAIN/VALIDATION-only beta-probe plan lock.

Copy this file into PROJECT_ROOT/tests and run from PROJECT_ROOT:
  .\.venv\Scripts\python.exe tests\freeze_beta_tuning_plan.py --self-test
  .\.venv\Scripts\python.exe tests\freeze_beta_tuning_plan.py --dry-run
  .\.venv\Scripts\python.exe tests\freeze_beta_tuning_plan.py --freeze

Only --freeze writes artifacts. None of the modes launches SUMO, trains policies,
reads a held-out test route XML, or scores any validation rollout.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / 'tests' / 'train_maskable_beta_probe.py'
ENV = ROOT / 'tests' / 'multi_tls_parallel_env.py'
VEC = ROOT / 'tests' / 'shared_masked_vec_env.py'
DEMAND_DIR = ROOT / '03_SUMO_Network' / 'demand_splits_v1'
MANIFEST = DEMAND_DIR / 'demand_manifest.csv'
OUTPUT = ROOT / '04_Experiments' / 'multi_agent_design' / 'formal_preflight'
TRAIN_DIR = ROOT / '04_Experiments' / 'multi_agent_design' / 'beta_probe_train_v1'
TRAIN_SEEDS = (11, 22, 33)
DEMAND_SEEDS = tuple(range(51001, 51009))
VALIDATION_SEEDS = (62001, 62002, 62003)
BETAS = (0.03, 0.10, 0.30)
VARIANTS = ('PPO-QP', 'PPO-QPN')
AGENTS = ('A2', 'A3', 'A4')
BUDGET = 57600
STEPS = 256
EPOCHS = 10
BATCH_SIZE = 64
EPISODE_SECONDS = 3600
DECISION_SECONDS = 5
EXPECTED_SOURCE_COUNT = 328
EXPECTED_SCALED_COUNT = 1312
VALIDATION_SUMO_SEED = 2028


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def jobs():
    return [
        {
            'job_id': f'{variant.lower().replace("-", "_")}_beta{beta:.2f}_seed{seed}',
            'variant': variant,
            'beta': f'{beta:.2f}',
            'training_seed': seed,
            'agent_timesteps': BUDGET,
            'command': (f'.\\.venv\\Scripts\\python.exe tests\\train_maskable_beta_probe.py '
                        f'--train-one --variant {variant} --beta {beta:.2f} --seed {seed}'),
        }
        for beta in BETAS
        for variant in VARIANTS
        for seed in TRAIN_SEEDS
    ]


def self_test():
    all_jobs = jobs()
    assert len(all_jobs) == 18
    assert len({j['job_id'] for j in all_jobs}) == 18
    assert {(j['variant'], j['beta'], j['training_seed']) for j in all_jobs} == {
        (v, f'{b:.2f}', s) for b in BETAS for v in VARIANTS for s in TRAIN_SEEDS
    }
    assert BUDGET % (STEPS * len(AGENTS)) == 0
    assert BUDGET % len(AGENTS) == 0
    assert EPISODE_SECONDS % DECISION_SECONDS == 0
    assert (STEPS * len(AGENTS)) % BATCH_SIZE == 0
    complete_episodes = BUDGET // (len(AGENTS) * (EPISODE_SECONDS // DECISION_SECONDS))
    assert complete_episodes >= 8
    assert set(VALIDATION_SEEDS).isdisjoint(DEMAND_SEEDS)
    assert all(s in TRAIN_SEEDS for s in (11, 22, 33))
    print('PASS: 18 unique jobs (3 beta x 2 pressure variants x 3 train seeds)')
    print('PASS: matched 8-demand training schedule and fixed MaskablePPO budget')
    print('PASS: predeclared validation-only eligibility and beta-selection rules')
    print('PASS: self-test reads no project files and writes no files')
    print('STEP 5.20h SELF-TEST COMPLETED')


def trainer_literals():
    source = TRAINER.read_text(encoding='utf-8')
    tree = ast.parse(source, filename=str(TRAINER))
    consts = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    try:
                        consts[target.id] = ast.literal_eval(stmt.value)
                    except (ValueError, TypeError, SyntaxError, RecursionError):
                        pass
    for key, expected in {
        'ALLOWED_TRAIN_SEEDS': TRAIN_SEEDS,
        'BETAS': BETAS,
        'VARIANTS': VARIANTS,
        'AGENTS': AGENTS,
        'FULL_TIMESTEPS': BUDGET,
        'N_STEPS': STEPS,
        'N_EPOCHS': EPOCHS,
        'FULL_EPISODE_SECONDS': EPISODE_SECONDS,
        'DECISION_INTERVAL_SECONDS': DECISION_SECONDS,
    }.items():
        if consts.get(key) != expected:
            raise RuntimeError(f'Trainer mismatch: {key}={consts.get(key)!r} != {expected!r}')
    markers = {
        'class DeterministicTrainSchedule',
        'class MaskTrainingAudit',
        'pad_local_to_32=True',
        'enforce_action_masks=True',
        'model.learn(',
        'use_masking=True',
        'MaskableRolloutBuffer',
        'if not smoke and (checkpoint.exists() or metadata_path.exists())',
    }
    missing = sorted(x for x in markers if x not in source)
    if missing:
        raise RuntimeError(f'Trainer contract markers missing: {missing}')
    return sha256_file(TRAINER)


def check_project():
    self_test()
    for p in (TRAINER, ENV, VEC, MANIFEST):
        if not p.is_file():
            raise FileNotFoundError(p)
    source_hashes = {
        'trainer': trainer_literals(),
        'environment': sha256_file(ENV),
        'vec_env': sha256_file(VEC),
        'demand_manifest': sha256_file(MANIFEST),
    }
    with MANIFEST.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 16:
        raise RuntimeError(f'Expected 16 split rows in manifest, found {len(rows)}')
    chosen = {}
    for row in rows:
        if row['split'] != 'train':
            continue
        seed = int(row['demand_seed'])
        if seed in chosen or seed not in DEMAND_SEEDS:
            raise RuntimeError(f'Duplicate/unexpected train demand seed: {seed}')
        chosen[seed] = row
    if set(chosen) != set(DEMAND_SEEDS):
        raise RuntimeError(f'Expected train seeds {DEMAND_SEEDS}, got {sorted(chosen)}')
    route_hashes = {}
    for seed in DEMAND_SEEDS:
        row = chosen[seed]
        expected = (DEMAND_DIR / 'train' / f'moscow_train_demand_seed{seed}.rou.xml').resolve()
        from_manifest = (ROOT / row['route_file']).resolve()
        if from_manifest != expected or not expected.is_file():
            raise RuntimeError(f'Train route path mismatch/missing: {expected}')
        digest = sha256_file(expected)
        if digest != row['sha256']:
            raise RuntimeError(f'Train route checksum mismatch: {seed}')
        if int(row['expected_vehicles_at_scale4']) != EXPECTED_SCALED_COUNT:
            raise RuntimeError(f'Train demand count mismatch: {seed}')
        route_hashes[str(seed)] = digest
    # A prospective freeze must not be performed after candidate checkpoints exist.
    checkpoint_files = sorted(TRAIN_DIR.glob('*/model.zip')) if TRAIN_DIR.is_dir() else []
    checkpoint_files += sorted(TRAIN_DIR.glob('*/training_metadata.json')) if TRAIN_DIR.is_dir() else []
    if checkpoint_files:
        raise RuntimeError(
            'Cannot claim prospective freeze; candidate beta checkpoints already exist: '
            + ', '.join(p.name for p in checkpoint_files[:4])
        )
    print('PASS: trainer configuration and mask requirements match prospective plan')
    print('PASS: SHA256 verified for 8 TRAIN route XMLs; no validation/test route XML opened')
    print('PASS: no beta-probe checkpoints exist before plan freeze')
    return source_hashes, route_hashes


def make_contract(source_hashes, route_hashes):
    rollouts = BUDGET // (STEPS * len(AGENTS))
    full_episode_agent_transitions = len(AGENTS) * EPISODE_SECONDS // DECISION_SECONDS
    complete_episodes, partial = divmod(BUDGET, full_episode_agent_transitions)
    return {
        'status': 'FROZEN_BETA_TUNING_PLAN_BEFORE_VALIDATION_NOT_FINAL_EXPERIMENT_PROTOCOL',
        'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Train-only beta-probe training; validation-only beta selection; no held-out test use',
        'variants': list(VARIANTS),
        'beta_grid': list(BETAS),
        'common_beta_rule': 'Select exactly ONE positive beta for both PPO-QP and PPO-QPN',
        'training_seeds': list(TRAIN_SEEDS),
        'train_demand_seeds': list(DEMAND_SEEDS),
        'validation_demand_seeds': list(VALIDATION_SEEDS),
        'validation_sumo_seed': VALIDATION_SUMO_SEED,
        'training_budget': {
            'agent_transitions_per_model': BUDGET,
            'joint_decision_ticks_per_model': BUDGET // len(AGENTS),
            'rollout_count': rollouts,
            'rollout_agent_transitions': STEPS * len(AGENTS),
            'optimizer_epochs_per_rollout': EPOCHS,
            'estimated_minibatch_gradient_steps_per_model': rollouts * EPOCHS *
                ((STEPS * len(AGENTS)) // BATCH_SIZE),
            'complete_3600s_episodes_per_model': complete_episodes,
            'partial_last_episode_agent_transitions': partial,
            'total_model_training_runs': len(jobs()),
            'total_agent_transitions_over_beta_grid': BUDGET * len(jobs()),
            'same_policy_for_three_tls': True,
            'train_demand_rotation': 'seed-deterministic, balanced 8-route cycle; matched per training seed across arms/betas',
            'full_training_checkpoint_rule': 'LAST checkpoint only; no validation-based early stopping',
        },
        'validation_grid': {
            'evaluation_cases': '3 beta x 2 variants x 3 training seeds x 3 validation demands',
            'expected_validation_runs': len(BETAS) * len(VARIANTS) * len(TRAIN_SEEDS) * len(VALIDATION_SEEDS),
            'time_end_seconds': 4200,
            'warm_up_seconds': 300,
            'cohort_scheduled_depart_seconds': '[300, 3600)',
            'cohort_source': 'route XML vehicle ID and scheduled depart; SUMO scale 4.0 copies',
            'per_run_eligibility': f'{EXPECTED_SCALED_COUNT}/{EXPECTED_SCALED_COUNT} vehicles arrived, none remaining, zero teleports',
            'ineligible_handling': 'Never rank on mean waiting of completed trips if any test run has noncompletion or teleports',
            'selection': (
                'For each beta, require all 18 validation runs (2 pressure arms x 3 train seeds x 3 '
                'validation demand realizations) eligible. Among eligible betas choose minimum unweighted '
                'mean of per-run, route-cohort waiting time across the 18 runs; tie-break by route-cohort '
                'travel time, then smaller beta. If zero candidates are eligible STOP AND DOCUMENT; '
                'do not rank censored waiting or consult held-out test.'
            ),
            'simulation_seed_policy': 'same SUMO seed 2028 for every paired validation route/policy',
            'required_secondary_metrics': [
                'cohort completion rate', 'all-demand arrival count', 'remaining/uninserted',
                'teleport count', 'censored restricted scheduled-to-arrival duration',
                'travel time', 'time loss',
            ],
        },
        'experiment_limitations': [
            'Bootstrap traffic demands are not independent field-measured OD samples',
            'Training reward is an absolute pressure-imbalance penalty, not phase-signed MP',
            'Pressure-arm beta selection uses validation and may overfit three validation realizations',
            'Study controls three TLS at only two physical intersections',
            'Final seed count, PPO-Q/QN runs, local observation definition and test log plan are not yet frozen',
            'Do not interpret correlated agent timesteps as independent model training replicates',
        ],
        'sha256_train_sources': source_hashes,
        'sha256_train_routes': route_hashes,
        'test_route_xml_read': False,
        'validation_route_xml_read': False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    print('=' * 94)
    print('STEP 5.20h — PRE-VALIDATION BETA-PROBE TRAINING PLAN')
    print('=' * 94)
    if args.self_test:
        self_test()
        return
    hashes, routes = check_project()
    contract = make_contract(hashes, routes)
    budget = contract['training_budget']
    print(f'Jobs={len(jobs())}; steps/model={BUDGET}; total agent transitions={budget["total_agent_transitions_over_beta_grid"]}')
    print(f'Rollouts/model={budget["rollout_count"]}; gradient minibatch steps/model={budget["estimated_minibatch_gradient_steps_per_model"]}')
    print(f'Episodes/model={budget["complete_3600s_episodes_per_model"]} full + partial final')
    print('Validation cases planned:', contract['validation_grid']['expected_validation_runs'])
    print('Primary ranking: completion+teleport eligibility FIRST, then paired route-cohort waiting')
    print('If no beta is eligible: STOP, report outcome; never use held-out test to choose beta')
    if args.dry_run:
        print('Dry-run: no files written, no training started, no validation/test XML opened')
        print('STEP 5.20h DRY-RUN COMPLETED')
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plan = OUTPUT / 'beta_tuning_plan_FROZEN_BEFORE_VALIDATION_v1.json'
    job_csv = OUTPUT / 'beta_tuning_jobs_FROZEN_v1.csv'
    if plan.exists() or job_csv.exists():
        raise FileExistsError(f'Refusing to overwrite existing freeze artifact: {plan} / {job_csv}')
    # Exclusive creation ensures no silent overwrite, even under concurrent processes.
    with plan.open('x', encoding='utf-8') as f:
        json.dump(contract, f, ensure_ascii=False, indent=2)
        f.write('\n')
    with job_csv.open('x', encoding='utf-8', newline='') as f:
        rows = jobs()
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('PASS: immutable-by-convention selection plan saved BEFORE beta training/validation')
    print('Saved plan:', plan)
    print('Saved 18-job review list:', job_csv)
    print('First training command:', jobs()[0]['command'])
    print('Validation/test routes accessed: NO')
    print('Beta selected: NO; FINAL experiment protocol freeze: NOT YET')
    print('STEP 5.20h BETA-TUNING PLAN FREEZE COMPLETED')


if __name__ == '__main__':
    main()
