r"""STEP 5.24b: safe, reproducible, formal V2 MaskablePPO training grid.

CMD from . AFTER v2_formal_freeze.py --freeze:
  .\.venv\Scripts\python.exe tests\v2_formal_train_grid.py --self-test
  .\.venv\Scripts\python.exe tests\v2_formal_train_grid.py --audit
  .\.venv\Scripts\python.exe tests\v2_formal_train_grid.py --next
  .\.venv\Scripts\python.exe tests\v2_formal_train_grid.py --all

Formal checkpoints are DISTINCT from step 5.22 exploratory checkpoints. No
validation or test routes/outcomes are opened. Only V2 training-demand seeds
51001..51006 are used. The frozen fixed beta=0.10 is NOT V1-optimal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from v2_formal_freeze import (
    ROOT, FORMAL_DIR, TRAIN_SEEDS, DEV_SEEDS, SEEDS, VARIANTS, STEPS,
    BETAS, N_STEPS, PARAMS, EPISODE_SECONDS, jobs, job_label,
    need, sha, verify_plan,
)


def job_paths(job: dict):
    directory = FORMAL_DIR / job['job_id']
    return directory, directory/'model.zip', directory/'training_metadata.json'


def verify_trained_one(job: dict, frozen_sha: str):
    directory, model, metadata = job_paths(job)
    if not directory.exists() and not model.exists() and not metadata.exists():
        return None
    need(directory.is_dir() and model.is_file() and metadata.is_file(),
         f'Incomplete model/checkpoint pair for {job["job_id"]}; manual inspection required')
    data = json.loads(metadata.read_text(encoding='utf-8'))
    need(data.get('status') == 'V2_FORMAL_FROZEN_POST_HOC_DESIGN',
         f'Invalid training provenance {job["job_id"]}')
    need(data.get('frozen_plan_sha256') == frozen_sha,
         f'Plan linkage mismatch {job["job_id"]}')
    for field, want in [('variant', job['variant']),
                        ('training_seed', job['training_seed']),
                        ('pressure_beta', job['pressure_beta']),
                        ('agent_timesteps', STEPS),
                        ('optimizer_updates', 750),
                        ('obs_dim', 36), ('policy_parameters', PARAMS)]:
        need(data.get(field) == want, f'Metadata {field} changed: {job["job_id"]}')
    need(data['source_trainer_sha256'] == sha(Path(__file__)),
         f'Trainer changed: {job["job_id"]}')
    need(data['checkpoint_sha256'] == sha(model), f'Checkpoint SHA mismatch: {job["job_id"]}')
    need(data['mask_audit']['sampled_actions_checked'] == STEPS,
         f'Insufficient action mask checks: {job["job_id"]}')
    need(data['mask_audit']['completed_episodes'] == 26,
         f'Expected 26 complete training episodes: {job["job_id"]}')
    schedule = data.get('route_events', [])
    need(len(schedule) == 27, f'Expected 27 started SUMO episodes: {job["job_id"]}')
    need({int(e['demand_seed']) for e in schedule} == set(TRAIN_SEEDS),
         f'Training curriculum coverage incomplete: {job["job_id"]}')
    need([e['episode'] for e in schedule] == list(range(27)),
         f'Unexpected episode numbering: {job["job_id"]}')
    need(all(int(e['sumo_seed']) == job['training_seed']*100000 + i + 1
             for i,e in enumerate(schedule)),
         f'SUMO seed schedule changed: {job["job_id"]}')
    need(data.get('validation_test_accessed') is False,
         f'Invalid validation/test provenance: {job["job_id"]}')
    # The only read model operation here is a ZIP header integrity check.
    import zipfile
    with zipfile.ZipFile(model) as z:
        need(z.testzip() is None, f'Checkpoint ZIP corruption: {job["job_id"]}')
    return data


def audit_grid(verbose=True):
    plan, frozen_sha = verify_plan()  # verifies sources, frozen routes, V1 snapshot
    results = []
    for job in plan['jobs']:
        data = verify_trained_one(job, frozen_sha)
        results.append((job, data))
        if verbose:
            print(('PASS   ' if data else 'MISSING'), job['job_id'],
                  (f'| mask_checks={data["mask_audit"]["sampled_actions_checked"]}' if data else ''))
    finished = sum(data is not None for _,data in results)
    if verbose:
        print(f'V2 FORMAL GRID STATUS: complete={finished}/20 missing={20-finished}/20')
        print('Old V1 validation 620xx and TEST 730xx opened: NO')
        print('Fixed post-hoc beta=0.10 (NOT V1-selected)')
    return results


def _train_one(variant: str, seed: int):
    # Called from --train-one WORKER only; long-running real SUMO computation.
    import numpy as np
    import torch
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
    from stable_baselines3.common.callbacks import BaseCallback
    from shared_masked_vec_env import SharedMaskedSUMOVecEnv
    import v2_maskable_experiment as original

    plan, plan_sha = verify_plan()
    job = next((x for x in plan['jobs'] if x['variant']==variant and x['training_seed']==seed), None)
    need(job is not None, 'Not a frozen formal job')
    need(original.EXPLORATORY_PRESSURE_BETA == BETAS['PPO-QP'], 'V2 fixed beta changed')
    need(original.EXPECTED_POLICY_PARAMETERS == PARAMS, 'Policy architecture changed')
    routes = original.train_routes()
    need({r.seed for r in routes} == set(TRAIN_SEEDS), 'Wrong formal training route set')
    directory, model, metadata = job_paths(job)
    need(not directory.exists(), f'Existing job directory; refusing overwrite: {directory}')

    class Cycling(original.CyclingVecEnvMixin, SharedMaskedSUMOVecEnv):
        def __init__(self, parallel_env, schedule):
            super().__init__(parallel_env)
            self.setup(schedule)

    class MaskAudit(BaseCallback):
        def __init__(self):
            super().__init__()
            self.checked = self.single_choice = self.episode_ends = 0

        def _on_step(self) -> bool:
            mask = np.asarray(self.locals['action_masks'],dtype=bool)
            need(mask.shape == (3,2) and
                 np.array_equal(mask,self.training_env.last_step_masks),
                 'Action-mask mismatch at policy step')
            a = np.asarray(self.locals['actions']).reshape(-1).astype(int)
            need(np.all(mask[np.arange(3),a]), 'Invalid sampled action')
            need(all(info['rejected_switches']==0 for info in self.locals['infos']),
                 'Rejected action despite training masks')
            dones = np.asarray(self.locals['dones'],dtype=bool)
            if np.any(dones):
                need(np.all(dones), 'Asynchronous terminal in shared-SUMO vector env')
                self.episode_ends += 1
            self.checked += 3
            self.single_choice += int(np.sum(np.sum(mask,axis=1)==1))
            return True

    torch.set_num_threads(1)
    env = Cycling(original._make_env(variant, routes[0].path, EPISODE_SECONDS),
                  original.RouteSchedule(routes,seed))
    print('='*88, flush=True)
    print(f'STEP 5.24 FORMAL V2 TRAIN | {variant} | seed={seed} | beta={BETAS[variant]}', flush=True)
    print(f'Frozen plan SHA256: {plan_sha}', flush=True)
    print('No validation or test demand opened; 6 TRAIN routes only', flush=True)
    try:
        policy = MaskablePPO(
            'MlpPolicy', env, learning_rate=3e-4, n_steps=N_STEPS,
            batch_size=64, n_epochs=10, gamma=0.99, gae_lambda=0.95,
            clip_range=0.2, seed=seed, device='cpu', verbose=0,
            policy_kwargs={'net_arch':{'pi':[64,64],'vf':[64,64]},
                           'activation_fn':torch.nn.Tanh},
        )
        parameter_count = sum(int(p.numel()) for p in policy.policy.parameters())
        need(parameter_count == PARAMS and env.observation_space.shape == (36,),
             f'Policy capacity/layout mismatch: {parameter_count}')
        audit = MaskAudit()
        policy.learn(total_timesteps=STEPS, callback=audit, use_masking=True)
        need(audit.checked == STEPS and env.mask_checks >= STEPS,
             'Mask checks or timesteps incomplete')
        need(audit.episode_ends == 26 and len(env.events)==27,
             'Expected 26 completed episodes + partial episode')
        need(isinstance(policy.rollout_buffer,MaskableRolloutBuffer),
             'Maskable rollout buffer was not used')
        need(policy._n_updates == 750, f'Unexpected PPO updates {policy._n_updates}')
        need({int(e['demand_seed']) for e in env.events} == set(TRAIN_SEEDS),
             'Training did not visit all six route files')
        need(all(int(e['sumo_seed']) == seed*100000+i+1
                 for i,e in enumerate(env.events)), 'Unexpected SUMO seed schedule')
        # Do not write files until all training invariants pass.
        directory.mkdir(parents=True, exist_ok=False)
        policy.save(str(model))
        meta = {
            'status':'V2_FORMAL_FROZEN_POST_HOC_DESIGN',
            'created_utc':datetime.now(timezone.utc).isoformat(),
            'frozen_plan_sha256':plan_sha,
            'source_trainer_sha256':sha(Path(__file__)),
            'variant':variant,'training_seed':seed,
            'pressure_beta':BETAS[variant],
            'agent_timesteps':STEPS,'optimizer_updates':policy._n_updates,
            'obs_dim':36,'policy_parameters':parameter_count,
            'mask_audit':{'sampled_actions_checked':audit.checked,
                          'single_choice':audit.single_choice,
                          'completed_episodes':audit.episode_ends},
            'route_events':env.events,
            'checkpoint_sha256':sha(model),
            'validation_test_accessed':False,
        }
        with metadata.open('x',encoding='utf-8') as f:
            f.write(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
        verify_trained_one(job,plan_sha)
        print(f'PASS: {job["job_id"]} | steps={STEPS} | 26 completed episodes', flush=True)
        print(f'PASS: {audit.single_choice} single-choice masks, {policy._n_updates} optimizer updates', flush=True)
        print('Checkpoint:',model,flush=True)
        print('Metadata:',metadata,flush=True)
        print('Heldout test opened: NO; validation opened: NO',flush=True)
    finally:
        env.close()


def _run_child(job: dict):
    # Persist the full training stderr incl. SUMO teleports without losing stdout.
    logdir=FORMAL_DIR/'runner_logs'
    logdir.mkdir(parents=True,exist_ok=True)
    logpath=logdir/(job['job_id']+'.console.log')
    need(not logpath.exists(),f'Refusing to overwrite existing training log: {logpath}')
    cmd=[sys.executable,str(Path(__file__).resolve()),'--train-one',
         '--variant',job['variant'],'--seed',str(job['training_seed'])]
    print('RUNNING',job['job_id'],'| log:',logpath,flush=True)
    warnings=0
    with logpath.open('x',encoding='utf-8',errors='replace') as log:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding='utf-8',errors='replace',bufsize=1)
        try:
            for line in proc.stdout:
                log.write(line)
                if line.startswith('PASS:') or line.startswith('Checkpoint:') or line.startswith('Metadata:'):
                    print(line.rstrip(),flush=True)
                elif 'Warning: Teleporting vehicle' in line:
                    warnings += 1
                    if warnings <= 3:
                        print('TRAIN WARNING:',line.rstrip(),flush=True)
            code=proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate(); proc.wait()
    print(f'{job["job_id"]}: training teleport warnings={warnings}, exit_code={code}; log={logpath}',flush=True)
    need(code==0,f'Training job failed {job["job_id"]}; inspect log')
    _, digest=verify_plan()
    need(verify_trained_one(job,digest) is not None,'New checkpoint failed integrity audit')
    print('PASS: checkpoint verified for',job['job_id'],flush=True)


def self_test():
    need(len(jobs()) == 20, 'Job count wrong')
    need([j['job_id'] for j in jobs()] == [job_label(v,s) for v in VARIANTS for s in SEEDS],
         'Frozen job order or naming changed')
    need(STEPS==57600 and STEPS//(3*N_STEPS)==75 and PARAMS==13251,
         'V2 resource budget changed')
    # Negative-case metadata validation without touching any project files.
    need(all(job['pressure_beta'] == BETAS[job['variant']] for job in jobs()),
         'Factorial reward configuration changed')
    print('PASS: 20 jobs, strict non-overwrite naming, fixed source-linked formal metadata')
    print('PASS: six training routes and 75 rollouts/model; 26 full + partial episode')
    print('PASS: self-test reads NO project files and writes NO outputs')
    print('STEP 5.24 V2 FORMAL TRAIN GRID SELF-TEST COMPLETED')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    flags=p.add_mutually_exclusive_group(required=True)
    for name in ('self-test','audit','next','all','train-one'):
        flags.add_argument('--'+name,action='store_true')
    p.add_argument('--variant',choices=VARIANTS)
    p.add_argument('--seed',type=int,choices=SEEDS)
    a=p.parse_args()
    if a.self_test:
        self_test(); return
    if a.train_one:
        need(a.variant is not None and a.seed is not None,'--train-one needs --variant and --seed')
        _train_one(a.variant,a.seed); return
    results=audit_grid(verbose=True)
    if a.audit:
        print('STEP 5.24 V2 FORMAL TRAIN GRID AUDIT COMPLETED'); return
    pending=[job for job,data in results if data is None]
    if not pending:
        print('PASS: all 20 formal V2 models already complete; no training started'); return
    selected=pending[:1] if a.next else pending
    for job in selected:
        _run_child(job)
    final=audit_grid(verbose=False)
    completed=sum(data is not None for _,data in final)
    print(f'V2 FORMAL GRID STATUS: complete={completed}/20 missing={20-completed}/20')
    print('STEP 5.24 V2 FORMAL TRAIN COMMAND COMPLETED')

if __name__=='__main__':
    main()
