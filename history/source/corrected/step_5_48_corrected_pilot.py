"""Step 5.48: calibrated reward and fresh 36D training, no final-test access."""
from __future__ import annotations

import argparse
from collections import defaultdict, Counter
import csv
from itertools import product
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import teacher_revision_later as core
import corrected_research_env_v6 as corrected
import step_5_34_rl_baselines as old
import v2_maskable_experiment as orig
from shared_masked_vec_env import SharedMaskedSUMOVecEnv
import generate_demand_splits as gen

import numpy as np
import traci

OUT = core.BASE.parent / 'v6_corrected_research_v1/step_5_48'
V5 = core.BASE.parent / 'v5_occupancy_correction_v1'
SEEDS = (11,22,33)
DEV = tuple(range(85501,85511))
SCALES = (4,5,6)
STEPS = (0,11520,23040,34560,46080,57600)
THRESHOLDS = {'occ':(.4,.5,.6,.7,.8),'queue':(.2,.3,.4,.5,.6)}
FIELDS = ('mean_queue_component','signed_pressure','absolute_pressure','spill_occ','spill_queue',
          'weighted_penalty','reward_corrected')
RULE = ('For each signal, rank thresholds first by passing both gates: 1–30% activation on '
        'scales 5 and 6 pooled, and higher mean concurrent alternate congestion signal among '
        'the active agent-decisions. Within eligible thresholds minimize deviation from a 10% '
        'high-load activation target, then prefer larger alternate-signal lift and higher threshold. '
        'If none qualifies use the same dev-only ranking without gates and flag fallback.')
need,read,sha,write = core.need,core.read,core.sha,core.write


def log(text):
    print(text,flush=True)
    with (OUT/'progress.log').open('a',encoding='utf-8') as file:
        print(text,file=file)


def put(path,data):
    if not path.exists():
        p=core.common.stage(OUT,path.stem)/path.name
        write(p,data)
        p.rename(path)


def route(d):
    need(d in DEV,'Only registered development seeds are accepted')
    return OUT/'inputs'/f'dev_{d}.rou.xml'


def freeze_preflight():
    audit=read(V5/'OCCUPANCY_UNIT_AUDIT.json')
    need(audit['status']=='COMPLETE' and audit['pilot_cases']==18,'5.47 audit required')
    with ZipFile(V5/'Step_5_47_Occupancy_Audit.zip') as archive:
        need(archive.testzip() is None,'5.47 archive verification failed')
        for n in ('REQUIRED_RERUN_PLAN.md','AFFECTED_EXPERIMENTS.csv','pilot_plan.json','pilot_results.csv',
                  'OCCUPANCY_UNIT_AUDIT.json','raw_occupancy_validation.csv','corrected_unit_tests.json',
                  'OCCUPANCY_CORRECTION_REPORT_RU.md','OCCUPANCY_CORRECTION_REPORT_VI.md'):
            need(archive.read(n)==(V5/n).read_bytes(),f'5.47 drift {n}')
    for path,digest in read(V5/'pilot_plan.json')['input_hashes'].items():
        need(sha(core.ROOT/path)==digest,f'5.47 frozen dependency drift {path}')
    for path,digest in audit['historical_hashes_verified'].items():
        need(sha(core.ROOT/path)==digest,f'Historical inputs drift {path}')
    refs=core.source_inputs(__file__,Path(corrected.__file__),Path(orig.__file__),Path(gen.__file__),
           gen.SOURCE,V5/'Step_5_47_Occupancy_Audit.zip',*(r.path for r in orig.train_routes()))
    source=core.hashes(refs)
    version=subprocess.check_output(['sumo','--version'],text=True).splitlines()[0]
    need('1.28.0' in version,'SUMO version drift')
    # Check registered seed namespaces and realized route files in the project.
    allowed_parent=OUT/'inputs'
    names=list(core.ROOT.glob('**/*.rou.xml'))
    for d in DEV:
        need(not any(str(d) in p.name and allowed_parent not in p.parents for p in names),f'Seed already used {d}')
    need(not set(DEV)&{*range(51001,51009),*range(62001,62004),*range(73001,73006),
                       *range(84001,84021),*range(85001,85011),*range(95001,95021)},'Seed overlap')
    if not allowed_parent.exists():
        temp=core.common.stage(OUT,'dev_inputs')
        attrs,definitions,strata,n,_=gen.load_templates()
        need(n==328,'Wrong route template')
        for d in DEV:
            tree,_=gen.create_one('revisiondev48',d,attrs,definitions,strata)
            ET.ElementTree(tree).write(temp/route(d).name,encoding='utf-8',xml_declaration=True)
        temp.rename(allowed_parent)
    route_hashes={str(d):sha(route(d)) for d in DEV}
    need(len(set(route_hashes.values()))==10,'Duplicate dev route hash')
    for d,scale in product(DEV,SCALES):
        data=core.route(str(route(d)),scale)
        need(len(data['scheduled'])==328*scale and len(data['cohort'])==300*scale,'Unexpected cohort')
    payload={'sumo':version,'input_hashes':source,'route_hashes':route_hashes,
             'development_seeds':list(DEV),'calibration_seeds':list(DEV[:2]),
             'calibration_controller':'native Max-Pressure, de novo fixed heuristic',
             'scales':list(SCALES),'candidates':{k:list(v) for k,v in THRESHOLDS.items()},
             'rule':RULE,'final_seeds_opened':False}
    ev=OUT/'calibration_plan.json'
    put(ev,payload)
    need(read(ev)==payload,'Frozen preflight drift')


class Collector:
    def __init__(self, trace=False):
        self.trace=trace
        self.lane_rows=[]
        self.decision_rows=[]
        self.total=Counter()
        self.pending=Counter()
        self.episodes=[]

    def lanes(self,t,agent,lanes,samples):
        if self.trace:
            self.lane_rows.extend({'second':int(t),'decision':(int(t)-1)//5,'agent':agent,'lane':l,
                                   'occupancy_raw':occ,'downstream_queue':q}
                                  for l,(occ,q) in zip(lanes,samples,strict=True))

    def decision(self,infos):
        for agent,i in infos.items():
            term={k:i[k] for k in FIELDS}
            self.pending.update(term)
            self.pending['samples']+=1
            self.pending['active_penalty_samples']+=int(i['weighted_penalty']>0.)
            if self.trace:
                self.decision_rows.append({'decision':int(i['sim_time'])//5-1,'agent':agent,
                     'arrivals_5s_network':i['traffic_counts']['arrived'],
                     'teleports_5s_network':i['traffic_counts']['teleports'],**term})
        self.pending.update(infos[next(iter(infos))]['traffic_counts'])

    def flush(self,transitions,complete):
        if not self.pending['samples']:
            return
        self.total.update(self.pending)
        self.episodes.append({'episode':len(self.episodes),'transitions':transitions,'complete_episode':complete,
                              **dict(self.pending)})
        self.pending.clear()

    def summary(self):
        n=self.total['samples']
        return {**{k:self.total[k]/n for k in FIELDS},
                'penalty_activation_rate':self.total['active_penalty_samples']/n,
                'agent_decisions':n}


def check_batch(obs,agents,footprint):
    for j,a in enumerate(agents):
        vec=obs[a]
        need(vec.shape==(15+footprint+18,) and np.isfinite(vec).all(),'Observation shape/finite')
        np.testing.assert_array_equal(vec[15:15+footprint],np.eye(footprint)[j])
        mean_occ,max_occ,q,blocked=vec[15+footprint:19+footprint]
        need(0<=mean_occ<=max_occ<=1 and q>=0 and 0<=blocked<=1,'Downstream feature bounds')
        for peer in vec[-14:].reshape(2,7):
            need(peer[-1] in (0.,1.) and (sum(peer[1:5])==1 if peer[-1] else not peer.any()),'Neighbor layout')


def train(cfg,directory,smoke=False):
    import torch
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(1)
    seed=cfg['seed']
    tracks=Collector()
    routes=orig.train_routes()
    env=corrected.build(routes[0].path,None,4,3600,3,cfg['variant'],tracks)
    class Cycling(orig.CyclingVecEnvMixin,SharedMaskedSUMOVecEnv):
        def __init__(self):
            super().__init__(env)
            self.setup(orig.RouteSchedule(routes,seed))
    vec=Cycling()
    budget=768 if smoke else STEPS[-1]
    marks=(0,768) if smoke else STEPS
    checkpoints=[]
    class CheckpointPPO(MaskablePPO):
        def train(self):
            super().train()
            if self.num_timesteps in marks:
                save(self,self.num_timesteps)
    def save(model,mark):
        p=directory/f'checkpoint_{mark:05d}.zip'
        model.save(str(p))
        checkpoints.append({'transitions':mark,'optimizer_updates':model._n_updates,'file':p.name,'sha256':sha(p)})
    class Audit(BaseCallback):
        def __init__(self):
            super().__init__()
            self.checked=0
        def _on_step(self):
            acts=np.asarray(self.locals['actions']).reshape(-1).astype(int)
            masks=np.asarray(self.locals['action_masks'],bool)
            need(np.array_equal(masks,vec.last_step_masks) and masks[np.arange(3),acts].all(),'PPO illegal action')
            infos=self.locals['infos']
            for r,i in zip(self.locals['rewards'],infos,strict=True):
                need(i['corrected_observation'] and abs(float(r)-i['reward_corrected'])<2e-6,'Rollout reward drift')
                v=cfg['variant']
                expected=-(i['mean_queue_component']+v.get('beta',0)*i['absolute_pressure']+i['weighted_penalty'])
                need(abs(i['reward_corrected']-expected)<1e-10,'Reward identity drift')
            self.checked+=3
            if self.locals['dones'].all():
                tracks.flush(self.checked,True)
                print('training transitions',self.checked,flush=True)
            return True
    try:
        model=CheckpointPPO('MlpPolicy',vec,learning_rate=3e-4,n_steps=256,batch_size=64,n_epochs=10,
              gamma=.99,gae_lambda=.95,clip_range=.2,seed=seed,device='cpu',verbose=0,
              policy_kwargs={'net_arch':{'pi':[64,64],'vf':[64,64]},'activation_fn':torch.nn.Tanh})
        need(sum(p.numel() for p in model.policy.parameters())==13251,'Architecture drift')
        save(model,0)
        audit=Audit()
        model.learn(total_timesteps=budget,callback=audit,use_masking=True)
        tracks.flush(audit.checked,False)
        need(vec.mask_checks==budget and audit.checked==budget and model._n_updates==10*budget//768
             and isinstance(model.rollout_buffer,MaskableRolloutBuffer)
             and [r['transitions'] for r in checkpoints]==list(marks),'Training budget/marks drift')
    finally:
        vec.close()
    model2=MaskablePPO.load(str(directory/checkpoints[-1]['file']),device='cpu')
    need(model2.num_timesteps==budget,'Checkpoint reload budget drift')
    for a,b in zip(model.policy.parameters(),model2.policy.parameters(),strict=True):
        need(torch.equal(a,b),'Checkpoint reload weight drift')
    core.csv_write(directory/'reward_components.csv',tracks.episodes)
    write(directory/'model.json',{**cfg,'checkpoints':checkpoints,'training_transitions':budget,
          'training_summary':tracks.summary(),'training_log_sha':sha(directory/'reward_components.csv'),
          'route_events':vec.events,'smoke':smoke,'corrected':True})


def evaluate(cfg,directory):
    import torch
    from baseline_controllers import SignedPhasePressure
    from sb3_contrib import MaskablePPO

    torch.set_num_threads(1)
    d,scale=cfg['demand'],cfg['scale']
    r=core.route(str(route(d)),scale)
    need(r['sha256']==cfg['route_sha'],'Dev route changed')
    probe=cfg['action']=='calibration'
    tracks=Collector(trace=probe)
    trip=directory/'tripinfo.xml'
    env=corrected.build(r['path'],trip,scale,4200,3,cfg['variant'],tracks)
    if probe:
        controller=SignedPhasePressure(core.legacy.MOVEMENTS,hysteresis=.20)
    else:
        p=OUT/cfg['model']
        need(sha(p)==cfg['model_sha'],'Corrected checkpoint drift')
        policy=MaskablePPO.load(str(p),device='cpu')
    counts=Counter()
    try:
        obs,_=env.reset(seed=2028)
        if probe:
            controller.initialize(env)
        for t in range(840):
            mask=np.stack([env.action_masks(a) for a in old.AGENTS])
            if probe:
                a=np.asarray([controller.action(env,k) for k in old.AGENTS])
            else:
                a,_=policy.predict(np.stack([obs[k] for k in old.AGENTS]),action_masks=mask,deterministic=True)
            need(mask[np.arange(3),a].all(),'Pilot illegal action')
            obs,_,terminated,truncated,infos=env.step(dict(zip(old.AGENTS,map(int,a))))
            need(not any(terminated.values()) and all(z==(t==839) for z in truncated.values()),'Horizon drift')
            counts.update(infos[old.AGENTS[0]]['traffic_counts'])
            if t==719:
                arrivals3600=counts['arrived']
        remaining=int(traci.simulation.getMinExpectedNumber())
    finally:
        env.close()
    counts={k:counts[k] for k in ('arrived','departed','teleports')}|{'remaining':remaining}
    tracks.flush(2520,True)
    result={**cfg,**counts,**core.legacy.metrics(core.common.external.parse_tripinfo(trip),r,counts),
            'arrived_3600':arrivals3600,'throughput_vehicles_per_hour':counts['arrived']*3600/4200,
            **tracks.summary(),'tripinfo_sha':sha(trip)}
    if probe:
        core.csv_write(directory/'calibration_lanes.csv.gz',tracks.lane_rows)
        core.csv_write(directory/'calibration_decisions.csv.gz',tracks.decision_rows)
        result['raw_sha']=sha(directory/'calibration_lanes.csv.gz')
        result['decisions_sha']=sha(directory/'calibration_decisions.csv.gz')
    write(directory/'result.json',result)


def smoke_layout(directory):
    import torch

    torch.set_num_threads(1)
    tested=[]
    old.self_test()
    candidate={'penalty':'occ','lambda':.1,'beta':0.,'k_occ':.01}
    for size in (3,7):
        for neighbor in (True,False):
            models={method:old.make(method,11) for method in old.METHODS} if size==3 else {}
            env=corrected.build(orig.train_routes()[0].path,None,4,25,size,candidate,neighbor=neighbor)
            try:
                obs,_=env.reset(seed=2028)
                for t in range(5):
                    agents=tuple(env.possible_agents)
                    check_batch(obs,agents,size)
                    if not neighbor:
                        need(all(not v[-14:].any() for v in obs.values()),'Neighbor zero mask drift')
                    masks=np.stack([env.action_masks(a) for a in agents])
                    new,r,term,trunc,info=env.step(dict(zip(agents,map(int,masks.argmax(axis=1)))))
                    need(not any(term.values()) and all(v==(t==4) for v in trunc.values()),'Smoke terminal mismatch')
                    for a in agents:
                        need(abs(r[a]+info[a]['mean_queue_component']+info[a]['weighted_penalty'])<1e-10,
                             'Five-step reward accounting')
                    if size==3 and t<4:
                        batch=old.batch(obs)
                        next_batch=old.batch(new)
                        for method in old.METHODS:
                            model=models[method]
                            model.learn(batch,masks,masks.argmax(axis=1),np.array([r[a] for a in agents]),
                                       next_batch,old.masks(env),t+1)
                    obs=new
            finally:
                env.close()
            tested.append({'footprint':size,'dimension':15+size+18,'neighbor':neighbor,'horizon':25})
    write(directory/'layout.json',{'passed':True,'checks':tested,'rl_compatibility':'masked Q-learning and DQN transitions'})
    

def child(directory):
    cfg=read(directory/'config.json')
    if cfg['action']=='layout':
        smoke_layout(directory)
    elif cfg['action'] in ('train','train_smoke'):
        train(cfg,directory,smoke=cfg['action']=='train_smoke')
    else:
        evaluate(cfg,directory)


def attempt(name,cfg,target):
    if target.exists():
        return target
    for _ in range(2):
        need(shutil.disk_usage(OUT).free>10*1024**3,'Insufficient scratch storage')
        p=core.common.stage(OUT,name)
        write(p/'config.json',cfg)
        with (p/'stdout.log').open('wb') as stdout,(p/'stderr.log').open('wb') as stderr:
            code=subprocess.call([sys.executable,'-u',__file__,'--child',str(p)],cwd=core.ROOT,stdout=stdout,stderr=stderr)
        write(p/'attempt.json',{'exit_code':code})
        if code==0:
            target.parent.mkdir(exist_ok=True,parents=True)
            p.rename(target)
            return target
        need('FatalTraCIError' in (p/'stderr.log').read_text(encoding='utf-8',errors='replace'),
             f'Failed {name}; see {p}')
    raise RuntimeError(f'Repeated connection failure {name}')


def smoke():
    for value,exp,blocked in [(0,0,0),(.5,.5,0),(.8,.8,1),(.95,.95,1),(1.2,1.,1)]:
        np.testing.assert_allclose(corrected.downstream([(value,.7)]),(exp,exp,.7,blocked))
    np.testing.assert_allclose(corrected.terms([.6,-.6],[(.95,.7)],.8,.5),(0,.6,.15,.2))
    put(OUT/'corrected_environment_audit.json',{
        'status':'PASS_OFFLINE_AND_REAL_LAYOUT','api':'Lane fraction; retain raw, clip observation and occupancy penalty',
        'layout':{'36D':{'id':[15,18],'downstream':[18,22],'neighbors':[22,36]},
                  '40D':{'id':[15,22],'downstream':[22,26],'neighbors':[26,40]}},
        'five_seconds':'mean of per-second queue, pressure and downstream penalty',
        'integrated_smoke':read(attempt('layout',{'action':'layout'},OUT/'smoke/layout')/'layout.json')})
    sm=attempt('ppo_update',{'action':'train_smoke','seed':11,'variant':{'penalty':'occ','lambda':.1,'k_occ':.01}},
               OUT/'smoke/ppo')
    data=read(sm/'model.json')
    need(data['training_summary']['weighted_penalty']>0 and data['training_summary']['penalty_activation_rate']>0,
         'Positive-penalty smoke did not activate')
    put(OUT/'corrected_training_smoke.json',data)
    log('PASS corrected SUMO layouts, masked RL smoke and PPO update/reload')


def corr(x,y):
    return float(np.corrcoef(x,y)[0,1]) if std_nonzero(x) and std_nonzero(y) else None


def std_nonzero(x):
    return bool(len(x)>1 and np.ptp(x)>0)


def calibration():
    scans=[]
    for d,scale in product(DEV[:2],SCALES):
        name=f'd{d}_x{scale}'
        cfg={'action':'calibration','demand':d,'scale':scale,'variant':{},
             'route_sha':sha(route(d)),'plan_sha':sha(OUT/'calibration_plan.json')}
        target=attempt(name,cfg,OUT/'calibration'/name)
        result=read(target/'result.json')
        need(result['raw_sha']==sha(target/'calibration_lanes.csv.gz') and
             result['decisions_sha']==sha(target/'calibration_decisions.csv.gz') and
             result['tripinfo_sha']==sha(target/'tripinfo.xml'),'Calibration trace drift')
        scans.append((d,scale,core.csv_read(target/'calibration_lanes.csv.gz'),
                      core.csv_read(target/'calibration_decisions.csv.gz')))
        log(f'PASS calibration {name}')
    rows,rarity,diagnostics=[],[],[]
    pooled=defaultdict(list)
    for d,s,lanes,decisions in scans:
        lookup={(int(r['decision']),r['agent']):r for r in decisions}
        keys=[(int(r['decision']),r['agent']) for r in lanes]
        occ=np.array([float(r['occupancy_raw']) for r in lanes])
        queue=np.array([float(r['downstream_queue']) for r in lanes])
        by=defaultdict(list)
        for i,k in enumerate(keys):
            by[k].append(i)
        arrivals=np.array([float(lookup[k]['arrivals_5s_network']) for k in by])
        teleports=np.array([int(lookup[k]['teleports_5s_network']) for k in by])
        diagnostics.append({'demand':d,'scale':s,'n_lane_samples':len(lanes),'occ_queue_r':corr(occ,queue),
                           'scope':'same-step descriptive; throughput and teleport are network-wide'})
        for signal,data,alt in [('occ',np.clip(occ,0,1),queue),('queue',queue,np.clip(occ,0,1))]:
            source=occ if signal=='occ' else queue
            q=np.quantile(source,[.5,.9,.95,.99,.999])
            cross_signal=np.asarray([alt[i].mean() for i in by.values()])
            for kappa in THRESHOLDS[signal]:
                excess=np.maximum(0,data-kappa)
                penalty=np.asarray([excess[i].mean() for i in by.values()])
                active=penalty>0
                lift=float(cross_signal[active].mean()-cross_signal[~active].mean()) if active.any() and (~active).any() else 0.
                if s in (5,6):
                    pooled[signal,kappa].extend(zip(active.tolist(),cross_signal.tolist()))
                rows.append({'demand':d,'scale':s,'signal':signal,'kappa':kappa,
                            **{k:float(v) for k,v in zip(('p50','p90','p95','p99','p999'),q)},
                            'raw_max':float(source.max()),'lane_exceedance':float((excess>0).mean()),
                            'decision_activation':float(active.mean()),'mean_penalty':float(penalty.mean()),
                            'max_penalty':float(penalty.max()),'alternate_signal_lift':lift,
                            'r_penalty_arrivals':corr(penalty,arrivals),'r_penalty_teleports':corr(penalty,teleports)})
                counts=defaultdict(Counter)
                for i,row in enumerate(lanes):
                    for ident in (('lane',row['lane']),('agent_lane_samples',row['agent'])):
                        counts[ident].update({'n':1,'active':int(excess[i]>0)})
                for (kind,ident),a in counts.items():
                    rate=a['active']/a['n']
                    if rate<.01:
                        rarity.append({'demand':d,'scale':s,'signal':signal,'kappa':kappa,'type':kind,
                                       'id':ident,'samples':a['n'],'exceedance':rate})
    for filename,data in [('threshold_calibration.csv', rows),('threshold_rare_signals.csv',rarity),
                          ('calibration_relationships.csv',diagnostics)]:
        if not (OUT/filename).exists():
            core.csv_write(OUT/filename,data)
    result={}
    for signal,kappas in THRESHOLDS.items():
        scores=[]
        for k in kappas:
            obs=pooled[signal,k]
            active=[v for yes,v in obs if yes]
            inactive=[v for yes,v in obs if not yes]
            rate=len(active)/len(obs)
            lift=mean(active)-mean(inactive) if active and inactive else 0.
            scores.append({'kappa':k,'high_load_activation':rate,'alt_signal_lift':lift,
                           'qualifies':.01<=rate<=.30 and lift>0})
        selected=min(scores,key=lambda r:(not r['qualifies'],abs(r['high_load_activation']-.10),
                                           -r['alt_signal_lift'],-r['kappa']))
        result[signal]={'selected':selected,'candidates':scores,'fallback':not selected['qualifies']}
    from teacher_revision_548_report import threshold_plot
    threshold_plot(rows,OUT)
    payload={'development_only':True,'freeze_before_training':True,'rule':RULE,'signals':result,
             'calibration_plan_sha':sha(OUT/'calibration_plan.json'),
             'calibration_table_sha':sha(OUT/'threshold_calibration.csv')}
    put(OUT/'threshold_selection.json',payload)
    need(read(OUT/'threshold_selection.json')==payload,'Threshold lock drift')
    return payload


def pilot_plan(selection):
    variants={'A':{},'B':{'beta':.05},'C':{'penalty':'occ','lambda':.10,
                                      'k_occ':selection['signals']['occ']['selected']['kappa']},
              'D':{'penalty':'queue','lambda':.10,'k_queue':selection['signals']['queue']['selected']['kappa']}}
    payload={'status':'FROZEN','variants':variants,'training_seeds':list(SEEDS),'dev_seeds':list(DEV),
             'scales':list(SCALES),'model_count':12,'evaluations':360,'checkpoint_transitions':list(STEPS),
             'horizon_s':4200,'train_horizon_s':3600,'sumo_evaluation_seed':2028,
             'same_training_routes':{str(r.seed):r.digest for r in orig.train_routes()},
             'threshold_selection_sha':sha(OUT/'threshold_selection.json'),
             'calibration_plan_sha':sha(OUT/'calibration_plan.json'),'final_test':False,
             'legacy_initialization':False,'hyperparameters':{'lr':.0003,'steps_per_agent':256,
             'epochs':10,'batch_size':64,'gamma':.99,'gae_lambda':.95,'clip_range':.2,
             'architecture':[64,64],'activation':'Tanh','cpu_threads':1}}
    p=OUT/'pilot_plan.json'
    put(p,payload)
    need(read(p)==payload,'Pilot lock drift')
    return payload,sha(p)


def materialize(plan,digest):
    manifest,all_training,all_runs=[],[],[]
    for arm,seed in product(plan['variants'],SEEDS):
        variant=plan['variants'][arm]
        name=f'{arm}_seed{seed}'
        tc={'action':'train','variant':variant,'arm':arm,'seed':seed,'plan_sha':digest}
        p=OUT/'models'/name
        if not p.exists():
            log(f'TRAIN {name} {variant}')
        attempt(name,tc,p)
        m=read(p/'model.json')
        need(all(m[k]==v for k,v in tc.items()) and m['corrected'] and not m['smoke'] and
             m['training_transitions']==57600 and
             [v['transitions'] for v in m['checkpoints']]==list(STEPS) and
             m['training_log_sha']==sha(p/'reward_components.csv'),'Training metadata drift')
        expected=orig.RouteSchedule(orig.train_routes(),seed)
        for event in m['route_events']:
            e,r,s=expected.next()
            need(event==dict(episode=e,demand_seed=r.seed,route_sha256=r.digest,sumo_seed=s),'Training schedule drift')
        need(len(m['route_events'])==27,'Training episode count drift')
        for v in m['checkpoints']:
            need(sha(p/v['file'])==v['sha256'] and v['optimizer_updates']==10*v['transitions']//768,
                 'Checkpoint drift or wrong update ordering')
            manifest.append({'arm':arm,'seed':seed,'checkpoint':(p/v['file']).relative_to(OUT).as_posix(),**v})
        training_rows=core.csv_read(p/'reward_components.csv')
        need(sum(int(v['samples']) for v in training_rows)==57600,'Incomplete reward log')
        for v in training_rows:
            all_training.append({'arm':arm,'seed':seed,**v})
        log(f'VERIFIED {name} checkpoints={len(m["checkpoints"])}')
        terminal=manifest[-1]
        for demand,scale in product(DEV,SCALES):
            key=f'{name}_d{demand}_x{scale}'
            cfg={'action':'evaluate','variant':variant,'arm':arm,'seed':seed,'demand':demand,'scale':scale,
                 'route_sha':sha(route(demand)),'model':terminal['checkpoint'],'model_sha':terminal['sha256'],
                 'plan_sha':digest}
            tar=OUT/'completed'/key
            new=not tar.exists()
            attempt(key,cfg,tar)
            r=read(tar/'result.json')
            need(all(r[k]==v for k,v in cfg.items()) and r['tripinfo_sha']==sha(tar/'tripinfo.xml'),
                 'Evaluation provenance drift')
            calc=core.legacy.metrics(core.common.external.parse_tripinfo(tar/'tripinfo.xml'),
                                     core.route(str(route(demand)),scale),r)
            need(all(r[k]==v for k,v in calc.items()),'TripInfo recomputation drift')
            all_runs.append(r)
            if new:
                log(f'EVAL {key}')
    return manifest,all_training,all_runs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child',type=Path)
    args=parser.parse_args()
    if args.child:
        child(args.child)
        return
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'runner.lock').mkdir()
    try:
        write(OUT/'runner.lock/owner.json',{'pid':os.getpid()})
        freeze_preflight()
        smoke()
        selected=calibration()
        plan,digest=pilot_plan(selected)
        log(f'FROZEN pilot {digest}')
        manifest,training,runs=materialize(plan,digest)
        from teacher_revision_548_report import publish
        publish(manifest,training,runs,plan,digest,OUT)
    finally:
        (OUT/'runner.lock/owner.json').unlink(missing_ok=True)
        (OUT/'runner.lock').rmdir()


if __name__=='__main__':
    main()

