"""Resumable research runner for 5.53 and 5.54. Final routes opened only after both freezes."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
import json, os, shutil, subprocess, sys, time, traceback, uuid, zipfile

import numpy as np
import psutil
import corrected_549_core as c
from revision_553_554_support import schedule

ROOT=c.ROOT
BASE=c.BASE.parent/'v7_switch_budget_research_v1'
S53=BASE/'step_5_53'
S54=BASE/'step_5_54'
FINAL=tuple(range(97001,97021))
DEV=c.DEV[:2]
GRID=(.02,.05)
BUDGETS=(57600,115200,172800)
WORKER=ROOT/'tests/revision_553_554_worker.py'
METRICS=('lower_bound_s','cohort_completion_pct','all_completion_pct','teleports','unfinished',
         'cohort_completed','arrived','mean_normalized_queue','throughput_per_hour','actual_switches',
         'switch_rate_pct','switches_per_agent_hour','mean_green_s','median_green_s')
NAMES53=('min10','min15','min20','penalty','MP')
NAMES54=tuple(f'{mode}_{b}' for mode,b in product(('nominal','multi'),BUDGETS))
FINAL_COUNTS={53:2100,54:3000}


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    c.write(tmp,data)
    os.replace(tmp,path)


def table(path,rows):
    rows=list(rows)
    c.need(bool(rows),f'Empty table {path}')
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    cols=list(dict.fromkeys(k for r in rows for k in r))
    c.csv_write(temp,rows,cols)
    os.replace(temp,path)


def status(stage,phase,done,total,detail='',state='RUNNING'):
    data={'step':f'5.{stage}','phase':phase,'completed':done,'total':total,
          'detail':detail,'status':state,'time':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    save(BASE/'pipeline_status.json',data)
    line=json.dumps(data,ensure_ascii=False)
    print(line,flush=True)
    with (BASE/'progress.log').open('a',encoding='utf-8') as f: print(line,file=f)


def config(minimum=10,penalty=0.,distribution='nominal',budget=57600):
    return {**c.config(distribution=distribution),'training_transitions':budget,
            'min_green':minimum,'lambda_switch':penalty}


def preflight():
    import step_5_47_occupancy_audit as probe
    import corrected_research_env_v6 as envs
    from action_mask_rules import mask_for_phase
    from step_5_48_corrected_pilot import check_batch
    import traci, torch, sb3_contrib, stable_baselines3
    for s in range(48,53): c.require(s)
    c.need(c.read(c.BASE/'pipeline_status.json')['status']=='COMPLETE','Previous pipeline not complete')
    c.need(np.__version__=='2.4.6','Frozen NumPy overlay must be used')
    envfile=BASE/'preflight.json'
    if envfile.exists(): return c.read(envfile)
    probe.OUT=BASE/'occupancy_probe'
    probe.OUT.mkdir(exist_ok=True)
    raw=probe.controlled_probe()
    units=probe.unit()
    for minimum in (10,15,20):
        for ph in (0,1,2,3):
            for elapsed in range(31):
                mask=mask_for_phase(ph,elapsed,minimum,30,5)
                c.need(mask.any(),'Empty action mask')
    route=c.orig.train_routes()[0].path
    env=envs.build(route,None,4,125,3,{})
    samples=[]
    try:
        obs,_=env.reset(seed=2028)
        agents=tuple(env.possible_agents)
        for t in range(25):
            check_batch(obs,agents,3)
            for a in agents:
                lanes=env.downstream_lanes[a]
                vals=[float(traci.lane.getLastStepOccupancy(l)) for l in lanes]
                expected=envs.downstream([(v,traci.lane.getLastStepHaltingNumber(l)/max(1,traci.lane.getLength(l)/7.5)) for l,v in zip(lanes,vals)])
                np.testing.assert_allclose(obs[a][18:22],expected,atol=1e-6)
                samples.extend({'time_s':traci.simulation.getTime(),'agent':a,'lane':l,'raw':v,
                               'vehicles':traci.lane.getLastStepVehicleNumber(l)} for l,v in zip(lanes,vals))
            obs,*_=env.step({a:int(env.action_masks(a).argmax()) for a in agents})
        c.need(any(r['raw']>0 for r in samples),'No occupied observed lane')
    finally: env.close()
    table(BASE/'real_observation_occupancy.csv',samples)
    data={'status':'PASS','numpy':np.__version__,'torch':torch.__version__,'sb3':stable_baselines3.__version__,
          'sb3_contrib':sb3_contrib.__version__,'sumo':raw[0]['sumo_version'],'occupancy_units':units,
          'nonempty_real_samples':sum(r['raw']>0 for r in samples),'available_ram':psutil.virtual_memory().available,
          'disk_free':shutil.disk_usage(BASE).free,
          'prior_audits':{str(s):c.artifact(c.step(s)/'FINAL_AUDIT.json') for s in range(48,53)}}
    c.put(envfile,data)
    return data


def attempt(stage,category,name,cfg):
    dest=stage/category/name
    if dest.exists():
        c.need(c.read(dest/'config.json')==cfg,f'Resume configuration drift: {dest}')
        return dest
    for i in range(2):
        c.need(shutil.disk_usage(BASE).free>10*1024**3,'Insufficient disk')
        p=stage/'attempts'/f'{name}_{uuid.uuid4().hex[:12]}'
        p.mkdir(parents=True)
        c.write(p/'config.json',cfg)
        start=time.perf_counter()
        with (p/'stdout.log').open('wb') as stdout,(p/'stderr.log').open('wb') as stderr:
            rc=subprocess.call([sys.executable,'-u',str(WORKER),'--child',str(p)],cwd=ROOT,stdout=stdout,stderr=stderr)
        c.write(p/'attempt.json',{'exit_code':rc,'wall_seconds':time.perf_counter()-start})
        if rc==0:
            dest.parent.mkdir(parents=True,exist_ok=True)
            p.rename(dest)
            return dest
        fault=(p/'stderr.log').read_text(encoding='utf-8',errors='replace')
        c.need('FatalTraCIError' in fault,f'Worker failed {p}\n{fault[-5000:]}')
    raise RuntimeError(f'Repeated TraCI failure {name}')


def model(stage,label,seed,conf,digest,smoke=False):
    key=f'{label}_s{seed}'
    cfg={'action':'train','configuration':conf,'seed':seed,'plan_sha':digest,'smoke':smoke}
    p=attempt(stage,'smoke_train' if smoke else 'models',key,cfg)
    info=c.read(p/'model.json')
    c.need(all(info[k]==v for k,v in cfg.items()),'Training config drift')
    for checkpoint in info['checkpoints']:
        c.need(c.sha(p/checkpoint['file'])==checkpoint['sha256'],'Checkpoint drift')
    c.need(info['checkpoints'][-1]['transition']==(768 if smoke else conf['training_transitions']),'Budget mismatch')
    logs=c.csv_read(p/'training.csv')
    c.need(int(logs[-1]['transitions'])==info['checkpoints'][-1]['transition'],'Training log incomplete')
    return {'configuration':conf,'seed':seed,'checkpoints':[{**c.artifact(p/r['file']),'transition':r['transition']} for r in info['checkpoints']],
            'training_log':c.artifact(p/'training.csv'),'metadata':c.artifact(p/'model.json'),
            'origin':stage.name}


def evaluate(stage,category,label,seed,demand,scale,route,conf,checkpoint,digest):
    case={'configuration':conf,'configuration_id':label,'demand':demand,'scale':scale,
          'route':c.artifact(route),'checkpoint':checkpoint,'seed':seed}
    name=f'{label}_s{seed}_d{demand}_x{scale}'
    cfg={'action':'eval','case':case,'plan_sha':digest}
    p=attempt(stage,category,name,cfg)
    result=c.read(p/'result.json')
    c.need(result['case']==case and result['plan_sha']==digest and result['tripinfo_sha']==c.sha(p/'tripinfo.xml'),'Run provenance drift')
    c.need(result['decisions']==2520 and result['rejected_switches']==0 and
           result['switch_requests']==result['valid_switch_requests'] and
           result['actual_switches']==result['accepted_switches']+result['forced_switches'],'Switch trace audit failed')
    c.need(p.joinpath('switching_events.csv').is_file(),'Missing event data')
    computed=c.core.legacy.metrics(c.core.common.external.parse_tripinfo(p/'tripinfo.xml'),c.core.route(str(route),scale),result)
    c.need(all(result[k]==v for k,v in computed.items()),'Metric reproduction drift')
    return {'method':label,'seed':seed,'demand':demand,'scale':scale,'vehicles':328*scale,
           'path':c.core.rel(p),'event_sha':c.sha(p/'switching_events.csv'),**{k:v for k,v in result.items() if k!='case'}}


def grid(stage,category,configurations,models,routes,digest,scales,number):
    req=[(label,seed,d,x) for label in configurations for seed in ((0,) if label=='MP' else c.SEEDS)
         for d,x in product(routes,scales)]
    rows=[]
    for i,(label,seed,d,x) in enumerate(req):
        name=f'{label}_s{seed}_d{d}_x{x}'
        if not (stage/category/name).exists(): status(number,category,i,len(req),name)
        conf=configurations[label]
        checkpoint=None if seed==0 else next(k for k in models[label,seed]['checkpoints'] if k['transition']==conf['training_transitions'])
        rows.append(evaluate(stage,category,label,seed,d,x,routes[d],conf,checkpoint,digest))
    status(number,category,len(rows),len(req))
    return rows


def train_grid(stage,configurations,digest,number):
    models={}
    todo=list(product(configurations,c.SEEDS))
    for i,(label,seed) in enumerate(todo):
        if not (stage/'models'/f'{label}_s{seed}').exists(): status(number,'training',i,len(todo),f'{label} seed={seed}')
        models[label,seed]=model(stage,label,seed,configurations[label],digest)
    status(number,'training',len(todo),len(todo))
    return models


def files_lock():
    refs=[Path(__file__),WORKER,ROOT/'tests/revision_553_554_support.py',ROOT/'tests/revision_553_554_report.py',
          ROOT/'tests/action_mask_rules.py',ROOT/'tests/multi_tls_parallel_env.py',ROOT/'tests/v2_downstream_env.py',
          ROOT/'tests/shared_masked_vec_env.py',ROOT/'tests/occupancy_corrected_v5.py',
          ROOT/'tests/step_5_43_multi_demand.py',ROOT/'tests/step_5_51_final_independent_validation.py',
          ROOT/'tests/step_5_35_sensitivity.py',ROOT/'tests/resume_revision_553_554.ps1',c.step(49)/'model_registry.json',c.step(50)/'multidemand_schedule.json',
          BASE/'preflight.json']
    return c.source_lock(53,__file__,*refs)


def freeze_routes():
    old_roots=[p for p in ROOT.glob('**/*.rou.xml') if BASE not in p.parents]
    old_hashes={c.sha(p) for p in old_roots}
    dev_route_manifest=c.step(49)/'development_routes/route_manifest.json'
    dev=c.split_routes(dev_route_manifest.parent,c.DEV,'corrected_dev')
    c.need(not any(str(d) in p.name for d in FINAL for p in old_roots),'Final seed already used')
    routes=c.split_routes(BASE/'new_test_routes',FINAL,'research_553_554_final')
    hashes=[c.sha(p) for p in routes.values()]
    c.need(len(set(hashes))==20 and not set(hashes)&old_hashes,'New route hash collision')
    c.put(BASE/'route_disjointness.json',{'status':'PASS','seeds':list(FINAL),
           'prior_routes_checked':len(old_roots),'new_hashes':hashes,'train_dev_test_disjoint':True})
    return routes


def training_logs(stage,models,aliases):
    manifest=[]; expo=[]; curves=[]; exposure_by_budget=[]
    for label,seed in aliases:
        m=models[label,seed]
        p=c.checked_path(m['metadata'])
        info=c.read(p)
        log=c.csv_read(c.checked_path(m['training_log']))
        previous=0
        for row,event in zip(log,info['routes']):
            now=int(row['transitions'])
            count=now-previous
            c.need(count==event['planned_transitions'],'Exposure mismatch')
            expo.append({'method':label,'seed':seed,**event,'transitions':count,'cumulative_transitions':now})
            curves.append({'method':label,'seed':seed,'scale':event['scale'],**row})
            previous=now
        c.need(previous==m['configuration']['training_transitions'],'Incomplete exposure')
        for mark in m['checkpoints']:
            if mark['transition']:
                for scale in (2,4,6):
                    exposure_by_budget.append({'method':label,'seed':seed,'budget':mark['transition'],'scale':scale,
                        'transitions':sum(max(0,min(mark['transition'],int(r['transitions']))-(int(r['transitions'])-int(e['planned_transitions']))) for r,e in zip(log,info['routes']) if e['scale']==scale)})
            manifest.append({'method':label,'seed':seed,'transition':mark['transition'],'checkpoint':mark['path'],
                             'sha256':mark['sha256'],'wall_training_s_full_process':info['wall_training_s'],
                             'checkpoint_wall_s':next(q.get('wall_s') for q in info['checkpoints'] if q['transition']==mark['transition']),
                             'metadata':c.core.rel(p),'distribution':m['configuration']['distribution'],
                             'min_green':m['configuration']['min_green'],'lambda_switch':m['configuration']['lambda_switch']})
    table(stage/'training_manifest.csv',manifest)
    table(stage/'demand_exposure.csv',expo)
    if exposure_by_budget:
        table(stage/'demand_exposure_by_budget.csv',exposure_by_budget)
        for label,seed in aliases:
            for b in [r['transition'] for r in models[label,seed]['checkpoints'] if r['transition']]:
                c.need(sum(r['transitions'] for r in exposure_by_budget if r['method']==label and r['seed']==seed and r['budget']==b)==b,'Budget exposure accounting drift')
    table(stage/'training_learning_curves.csv',curves)


def execute():
    from revision_553_554_report import report, package
    for p in (BASE,S53,S54): p.mkdir(parents=True,exist_ok=True)
    status(53,'preflight',0,1)
    preflight()
    dev_all=c.split_routes(c.step(49)/'development_routes',c.DEV,'corrected_dev')
    dev={d:dev_all[d] for d in DEV}
    base_models=c.read(c.step(49)/'model_registry.json')
    diag_models={seed:c.verify_model(base_models[f'PPO-QN:{seed}'],c.config()) for seed in c.SEEDS}
    tune={f'lambda_{v:.2f}':config(penalty=v) for v in GRID}
    base53={f'min{m}':config(minimum=m) for m in (10,15,20)}
    max54={mode:config(distribution=mode,budget=172800) for mode in ('nominal','multi')}
    configs54={f'{mode}_{b}':config(distribution=mode,budget=b) for mode,b in product(max54,BUDGETS)}
    from step_5_43_multi_demand import schedule as previous_multi
    for seed in c.SEEDS:
        long=schedule(max54['multi'],seed)
        c.need(all({k:v for k,v in a.items() if k!='planned_transitions'}=={k:v for k,v in b.items() if k!='planned_transitions'} for a,b in zip(long,previous_multi(seed))),'5.50 multi-demand prefix drift')
    plan={'source_hashes':files_lock(),'seeds':list(c.SEEDS),'dev_seeds':list(DEV),'dev_scales':[2,4,6],
          'new_final_seeds':list(FINAL),'scales':list(c.SCALES),'sumo_seed':2028,'horizon':4200,
          'primary':'T_LB, all valid runs including teleport and unfinished; 20 paired scenario blocks',
          'tuning':{'grid':list(GRID),'criterion':'minimum mean dev T_LB, tie smaller lambda',
                    'budget':57600,'all_five_seeds':True},'base53':base53,'tuning_configurations':tune,
          'configurations54':configs54,'max_train54':max54,
          'switch_penalty':'one penalty per observed commanded green exit (including forced); no double counting automatic yellow-to-green',
          'protocol':'no final route evaluation until both plans frozen; exclude no valid runs; technical failures only retry connection loss',
          'statistics':{'bootstrap_draws':20000,'bootstrap_seed':20261253,'ties':1e-10,
                        'family53':[['min15','min10'],['min20','min10'],['penalty','min10'],['min10','MP'],['min15','MP'],['min20','MP'],['penalty','MP']],
                        'family54':[[f'multi_{b}',f'nominal_{b}'] for b in BUDGETS]+[[f'{m}_172800',f'{m}_57600'] for m in max54]+[['interaction','0']],
                        'holm':'within each metric and scope (all scales or each scale), primary T_LB confirmatory; other metrics exploratory'},
          'schedule54':{f'{m}:{s}':schedule(cfg,s) for m,cfg in max54.items() for s in c.SEEDS},
          'expected_final':FINAL_COUNTS | {}}
    # JSON object keys must remain strings for exact resume comparison.
    plan['expected_final']={str(k):v for k,v in FINAL_COUNTS.items()}
    c.put(BASE/'PRECOMMITMENT.json',plan)
    c.validate_sources(plan)
    digest=c.sha(BASE/'PRECOMMITMENT.json')
    status(53,'smoke',0,1)
    sm=model(S53,'min20_penalty_smoke',11,config(minimum=20,penalty=.05),digest,True)
    smoke_log=c.csv_read(c.checked_path(sm['training_log']))
    c.need(sum(float(r['switch_penalty']) for r in smoke_log)>0,'Training switch penalty did not activate')
    smoke_result=evaluate(S53,'smoke_eval','smoke',11,DEV[0],4,dev[DEV[0]],config(minimum=20,penalty=.05),
                          sm['checkpoints'][-1],digest)
    c.need(smoke_result['actual_switches']>0,'No actual switch in smoke')
    if not (BASE/'resource_pilot.json').exists():
        sample_bytes=sum(p.stat().st_size for p in (ROOT/smoke_result['path']).iterdir() if p.is_file())
        required=sample_bytes*5100*2+10*1024**3
        c.need(shutil.disk_usage(BASE).free>required,'Insufficient pilot-estimated storage')
        c.put(BASE/'resource_pilot.json',{'smoke_eval_wall_seconds':smoke_result['wall_seconds'],
              'sample_bytes':sample_bytes,'reserved_bytes':required,'estimated_final_serial_hours':smoke_result['wall_seconds']*5100/3600})
    status(53,'smoke',1,1)
    diag_cfg={f'diagnostic_min{m}':config(minimum=m) for m in (10,15,20)}
    diag={(label,s):diag_models[s] for label,s in product(diag_cfg,c.SEEDS)}
    diag_rows=grid(S53,'diagnostic',diag_cfg,diag,dev,digest,(2,4,6),53)
    table(S53/'switching_audit.csv',diag_rows)
    models_t=train_grid(S53,tune,digest,53)
    tune_rows=grid(S53,'tuning_dev',tune,models_t,dev,digest,(2,4,6),53)
    table(S53/'tuning_results.csv',tune_rows)
    selected=min(tune,key=lambda a:(mean(r['lower_bound_s'] for r in tune_rows if r['method']==a),tune[a]['lambda_switch']))
    c.put(S53/'lambda_selection.json',{'selected':selected,'development_only':True,
          'means':{a:mean(r['lower_bound_s'] for r in tune_rows if r['method']==a) for a in tune}})
    models_53=train_grid(S53,base53,digest,53)
    models_53.update({('penalty',s):models_t[selected,s] for s in c.SEEDS})
    configs53={**base53,'penalty':tune[selected],'MP':c.config(algorithm='MP')}
    training_logs(S53,{**models_53,**models_t},list(models_53)+list(models_t))
    models_54=train_grid(S54,max54,digest,54)
    training_logs(S54,models_54,list(models_54))
    eval_models54={(label,s):models_54[label.split('_')[0],s] for label,s in product(configs54,c.SEEDS)}
    # All configurations validated on development cases before final freeze.
    dev54=grid(S54,'development',configs54,eval_models54,{DEV[0]:dev[DEV[0]]},digest,(4,),54)
    table(S54/'development_runs.csv',dev54)
    for stage,configs,models,number in ((S53,configs53,models_53,53),(S54,configs54,eval_models54,54)):
        c.put(stage/'frozen_plan.json',{'precommitment':c.artifact(BASE/'PRECOMMITMENT.json'),
              'configurations':configs,'models':{f'{l}:{s}':m for (l,s),m in models.items()},
              'test_requests':FINAL_COUNTS[number],'test_seeds':list(FINAL),'scales':list(c.SCALES)})
    routes=freeze_routes()
    for stage,configs,models,number in ((S53,configs53,models_53,53),(S54,configs54,eval_models54,54)):
        rows=grid(stage,'final',configs,models,routes,c.sha(stage/'frozen_plan.json'),c.SCALES,number)
        c.need(len(rows)==FINAL_COUNTS[number],'Incomplete final grid')
        report(stage,number,rows,plan)
        status(number,'audit',len(rows),FINAL_COUNTS[number],state='PASS')
    package(BASE)
    status(54,'complete',5100,5100,state='COMPLETE')


if __name__=='__main__':
    BASE.mkdir(parents=True,exist_ok=True)
    lock=BASE/'runner.lock'
    if lock.exists():
        owner=c.read(lock)
        c.need(not psutil.pid_exists(owner['pid']),'Runner lock owner alive')
        lock.rename(BASE/f'runner.interrupted.{uuid.uuid4().hex}.json')
    with lock.open('x',encoding='utf8') as f: json.dump({'pid':os.getpid()},f)
    try: execute()
    except Exception as e:
        traceback.print_exc()
        save(BASE/'blocker.json',{'exception':repr(e),'traceback':traceback.format_exc()})
        last=c.read(BASE/'pipeline_status.json') if (BASE/'pipeline_status.json').exists() else {'step':'5.53','completed':0,'total':0}
        status(int(last['step'].split('.')[1]),'blocked',last['completed'],last['total'],str(e),state='PARTIAL')
        raise
    finally: lock.unlink()
