"""Audit-gated master runner for the corrected research protocol."""
from __future__ import annotations

import argparse
from importlib import import_module,metadata
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import psutil
import corrected_549_core as c

MODULES={49:'step_5_49_corrected_training',50:'step_5_50_corrected_generalization',
         51:'step_5_51_final_independent_validation',52:'step_5_52_final_analysis_audit'}


def preflight():
    import traci

    c.BASE.mkdir(exist_ok=True,parents=True)
    version=subprocess.check_output(['sumo','--version'],text=True).splitlines()[0]
    c.need('1.28.0' in version,'SUMO version drift')
    data={'sumo':version,'traci_module':str(traci.__file__),'python':sys.version,'python_path':sys.executable,
          'os':platform.platform(),'cpu':platform.processor(),'logical_cpus':psutil.cpu_count(),
          'physical_cores':psutil.cpu_count(logical=False),'ram_total':psutil.virtual_memory().total,
          'ram_available_at_preflight':psutil.virtual_memory().available,'disk_free_at_preflight':shutil.disk_usage(c.BASE).free,
          'packages':{p:metadata.version(p) for p in ('numpy','torch','gymnasium','stable-baselines3','sb3-contrib')},
          'numpy_architecture':'corrected shared 36D/40D','workers':1,'training_threads':1}
    p=c.BASE/'environment.json'
    if p.exists():
        saved=c.read(p)
        c.need(all(data[k]==saved[k] for k in ('sumo','traci_module','python','python_path','os','packages')),
               'Frozen software runtime changed')
    else:
        c.put(p,data)
    from run_revision_539_546 import verify_sources
    verify_sources()
    c.need(data['disk_free_at_preflight']>20*1024**3 and data['ram_available_at_preflight']>1024**3,
           'Insufficient resources at preflight')
    return data


def plan():
    intent={'pipeline':'5.49 to 5.52','steps':list(MODULES),'mandatory_gate':'5.48 audit, grid and output hashes',
            'seeds_train':list(c.SEEDS),'seeds_dev':list(c.DEV),'seeds_final_proposed':list(c.FINAL),
            'scale_weights':[.2]*5,'workers':1,'new_models_5.50':20,
            'maximum_5.49_model_grid_before_reuse':75,
            '5.50_transitions_new':1920000,'final_main_3tls_expected':3200,
            '5.49_note':'actual size depends on historical-match reuse and development activation audit',
            'no_old_weight_initialization':True,'holdout_materialization':'only after protocol precommitment and step 5.50 audit',
            'benchmark_strategy':'exclusive process, 360 cases at two scales and three repetitions',
            'next_after_5.52':'none'}
    c.put(c.BASE/'pipeline_plan.json',intent)
    return intent


def active48():
    owner=c.step(48)/'runner.lock/owner.json'
    if not owner.exists():
        return False
    pid=c.read(owner)['pid']
    try:
        proc=psutil.Process(pid)
        return 'step_5_48_corrected_pilot' in ' '.join(proc.cmdline()) and proc.is_running()
    except psutil.NoSuchProcess:
        return False


def gate(waiting):
    while True:
        try:
            return c.verify48()
        except c.Blocked as e:
            running=active48()
            c.state({'current_step':'5.49','status':'BLOCKED','reason':str(e),'step_5_48_process_active':running,
                     'step_5_48_models_saved':len(list(c.step(48).glob('models/*/model.json'))),
                     'step_5_48_evaluations_saved':len(list(c.step(48).glob('completed/*/result.json')))})
            if not (waiting and running):
                raise
            time.sleep(45)


def smoke():
    import corrected_549_engine as e

    for n,key in ((3,'3TLS'),(7,'7TLS')):
        cfg={'action':'train','configuration':c.config(footprint=n),'seed':11,
             'smoke':True,'plan_sha':None}
        out=c.attempt(49,f'ppo_smoke_{key}',cfg,c.step(49)/'smoke'/key)
        result=c.read(out/'model.json')
        c.need(result['checkpoints'][-1]['transition']==n*256,'PPO smoke budget')
    for algo in e.old.METHODS:
        cfg={'action':'train','configuration':c.config(algo),'seed':11,'smoke':True,'plan_sha':None}
        result=c.attempt(49,'corrected_rl_smoke',cfg,c.step(49)/'smoke'/f'{algo}')
        c.need(c.read(result/'model.json')['checkpoints'][-1]['transition']==1200,'RL smoke budget')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    a=parser.add_mutually_exclusive_group(required=True)
    for k in ('preflight','plan','smoke','all','resume','status','audit'):
        a.add_argument('--'+k,dest='action',action='store_const',const=k)
    a.add_argument('--step',choices=[f'5.{n}' for n in MODULES])
    parser.add_argument('--wait-for-5-48',action='store_true')
    args=parser.parse_args()
    if args.action=='status':
        path=c.BASE/'pipeline_status.json'
        print(c.read(path) if path.exists() else {'status':'PENDING'},flush=True)
        return
    preflight()
    plan()
    if args.action in ('preflight','plan'):
        try:
            gate(False)
        except c.Blocked as e:
            print(f'BLOCKED: {e}',flush=True)
        return
    if args.action=='audit':
        gate(False)
        for n,m in MODULES.items():
            if (c.step(n)/'FINAL_AUDIT.json').exists():
                c.need(import_module(m).audit(),f'5.{n} artifact drift')
                print(f'5.{n} audited',flush=True)
        return
    lock=c.BASE/'corrected_runner.lock'
    lock.mkdir()
    owner=lock/'owner.json'
    try:
        c.write(owner,{'pid':os.getpid()})
        gate(args.wait_for_5_48)
        if args.action=='smoke':
            smoke()
            return
        steps=(int(args.step.split('.')[-1]),) if args.step else MODULES
        for n in steps:
            if n>49:
                c.require(n-1)
            if (c.step(n)/'FINAL_AUDIT.json').exists():
                c.need(import_module(MODULES[n]).audit(),f'5.{n} artifact drift')
                continue
            if n==49:
                smoke()
            c.progress(n,'RUNNING','preparation',None,None,None,None,0,1)
            import_module(MODULES[n]).execute()
            c.require(n)
        c.state({'current_step':f'5.{list(steps)[-1]}','status':'COMPLETE'})
    except c.Blocked as e:
        print(f'BLOCKED: {e}',flush=True)
        if not active48():
            c.state({'status':'BLOCKED','reason':str(e)})
    except Exception as e:
        c.state({'status':'FAILED_TECHNICAL','reason':str(e)})
        raise
    finally:
        owner.unlink(missing_ok=True)
        lock.rmdir()


if __name__=='__main__':
    main()
