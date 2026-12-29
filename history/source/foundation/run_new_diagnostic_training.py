#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""OPTIONAL NEW, UNFROZEN MaskablePPO training to record genuine convergence curves.

This is NOT one of the original 20 frozen V2 models, and may not be used to
replace / select / update any frozen held-out-test result. TRAIN routes only.

Place alongside existing tests/ modules. Windows CMD:
  .\.venv\Scripts\python.exe tests\run_NEW_diagnostic_training.py --self-test
  .\.venv\Scripts\python.exe tests\run_NEW_diagnostic_training.py --dry-run
  .\.venv\Scripts\python.exe tests\run_NEW_diagnostic_training.py --run --variant PPO-Q --seed 11

To monitor wall time/RAM/CPU, wrap THIS command in monitor_computation.py.
No new training is necessary for the existing paper's frozen primary results.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'04_Experiments'/'multi_agent_design'/'v2_training_diagnostics_v1'
ARMS=('PPO-Q','PPO-QN','PPO-QP','PPO-QPN')
SEEDS=(11,22,33,44,55)
STEPS=57600


def need(check,msg):
    if not check:raise RuntimeError(msg)


def selftest():
    labels=[f'{a.lower().replace("-","_")}_v2_seed{s}' for a in ARMS for s in SEEDS]
    need(len(labels)==20 and len(set(labels))==20,'Expected 20 original factorial labels')
    need(STEPS==75*256*3,'Expected 75 rollouts of 3 agents and 256 decisions')
    print('PASS: pure configuration test, 20 variants/seeds, 57,600 transitions')
    print('PASS: new diagnostic output is separate from formal checkpoint and held-out test folders')
    print('NO project routes opened; no SUMO; no files written')


def dryrun():
    import v2_maskable_experiment as original
    routes=original.train_routes() # only 51001..51006 train XML/sha
    need({r.seed for r in routes}==set(range(51001,51007)),'Illegal training route set')
    print('PASS: six TRAIN routes and SHA-256; no validation/test route opened')
    print('No model training; no output written')


def execute(arm,seed,output):
    import numpy as np
    import torch
    from stable_baselines3.common.callbacks import BaseCallback,CallbackList
    from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
    from shared_masked_vec_env import SharedMaskedSUMOVecEnv
    import v2_maskable_experiment as original
    from ppo_trace_hook_DIAGNOSTIC_ONLY import TracedMaskablePPO,RewardAndMaskTrace

    need(arm in ARMS and seed in SEEDS,'Unknown arm/seed')
    routes=original.train_routes() # six TRAIN routes, never 620xx or 730xx
    need({r.seed for r in routes}==set(range(51001,51007)),'Wrong TRAIN routes')
    need(original.FULL_TIMESTEPS==STEPS and original.N_STEPS==256,'V2 runtime config drift')
    need(original.EXPLORATORY_PRESSURE_BETA==0.1,'V2 beta drift')
    need(not output.exists(),'Refusing overwrite; output already exists: '+str(output))
    # Validate source freeze first. It does not start SUMO or open held-out outcomes.
    import v2_formal_freeze as freeze
    plan,plan_sha=freeze.verify_plan()
    need(len(plan['jobs'])==20,'Frozen training plan unexpected')
    need(any(j['variant']==arm and j['training_seed']==seed for j in plan['jobs']),
         'Requested job was not in frozen factorial design')

    class Cycling(original.CyclingVecEnvMixin, SharedMaskedSUMOVecEnv):
        def __init__(self,parallel_env,schedule):
            super().__init__(parallel_env)
            self.setup(schedule)

    class MaskCheck(BaseCallback):
        def __init__(self):
            super().__init__()
            self.checked=0;self.episode_ends=0
        def _on_step(self):
            masks=np.asarray(self.locals['action_masks'],dtype=bool)
            need(masks.shape==(3,2),'Unexpected mask shape')
            actions=np.asarray(self.locals['actions']).reshape(-1).astype(int)
            need(np.all(masks[np.arange(3),actions]),'Illegal masked action')
            need(np.array_equal(masks,self.training_env.last_step_masks),'VecEnv mask drift')
            need(all(i['rejected_switches']==0 for i in self.locals['infos']),
                 'Rejected switch despite mask')
            dones=np.asarray(self.locals['dones'],dtype=bool)
            if dones.any():
                need(dones.all(),'Asynchronous episode done')
                self.episode_ends+=1
            self.checked+=3
            return True

    out=Path(output)
    torch.set_num_threads(1)
    env=Cycling(original._make_env(arm,routes[0].path,3600), original.RouteSchedule(routes,seed))
    model=None
    try:
        model=TracedMaskablePPO(
            'MlpPolicy',env,trace_dir=out/'metrics',learning_rate=3e-4,
            n_steps=256,batch_size=64,n_epochs=10,gamma=.99,
            gae_lambda=.95,clip_range=.2,seed=seed,device='cpu',verbose=0,
            policy_kwargs={'net_arch':{'pi':[64,64],'vf':[64,64]},
                           'activation_fn':torch.nn.Tanh},
        )
        params=sum(int(p.numel()) for p in model.policy.parameters())
        need(params==13251,'Unexpected number of policy parameters')
        check=MaskCheck()
        print('DIAGNOSTIC TRAIN ONLY:',arm,seed,'plan:',plan_sha,flush=True)
        model.learn(total_timesteps=STEPS,
            callback=CallbackList([check,RewardAndMaskTrace(out/'metrics')]),use_masking=True)
        need(check.checked==STEPS and check.episode_ends==26,'Transition/episode drift')
        need(isinstance(model.rollout_buffer,MaskableRolloutBuffer),'Not masked PPO')
        need(model._n_updates==750,'PPO update count changed')
        need(len(env.events)==27 and {x['demand_seed'] for x in env.events}==set(range(51001,51007)),
             'Incomplete deterministic train-route schedule')
        out.mkdir(parents=True,exist_ok=True)
        model.save(str(out/'model_DIAGNOSTIC_ONLY.zip'))
        details={'status':'UNFROZEN_NEW_DIAGNOSTIC_ONLY_NOT_ORIGINAL_20',
                 'created_utc':datetime.now(timezone.utc).isoformat(),
                 'formal_training_plan_sha256_reference':plan_sha,
                 'variant':arm,'training_seed':seed,
                 'obs_dim':36,'parameters':params,'transitions':STEPS,
                 'optimizer_updates':model._n_updates,'completed_episodes':check.episode_ends,
                 'train_route_events':env.events,
                 'heldout_test_accessed':False,
                 'WARNING':'DO NOT treat this new run as a historical formal V2 model'}
        (out/'training_diagnostic_metadata.json').write_text(json.dumps(details,indent=2),encoding='utf-8')
        print('PASS: training trace saved to:',out/'metrics',flush=True)
        print('DO NOT compare this new checkpoint to previously viewed held-out test.',flush=True)
    finally:
        if model is not None:
            try:model.get_env().close()
            except Exception:pass
        else:
            try:env.close()
            except Exception:pass


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test',action='store_true')
    mode.add_argument('--dry-run',action='store_true')
    mode.add_argument('--run',action='store_true')
    p.add_argument('--variant',choices=ARMS)
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.self_test:selftest();return
    if a.dry_run:dryrun();return
    need(a.variant is not None and a.seed is not None,'--run requires --variant and --seed')
    jid=f'{a.variant.lower().replace("-","_")}_v2_seed{a.seed}'
    output=(a.out if a.out else BASE/jid).resolve()
    execute(a.variant,a.seed,output)

if __name__=='__main__':main()
