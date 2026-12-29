"""Post-hoc sensitivity: beta at fixed training demand; demand shift of frozen controllers.
No writes to existing experiments. Full real SUMO integration must be checked on project PC.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, sys, tempfile, time
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'04_Experiments'/'multi_agent_design'
OUT=BASE/'v2_sensitivity_SUPPLEMENTARY_POSTHOC_v1'
SEEDS=(11,22,33,44,55); BETAS=(0.,.03,.05,.10,.20,.30); NEW=(.03,.05,.20,.30)
SCALES=(2,3,4,5,6); DEV=(51007,51008); TEST=tuple(range(73001,73006))
AGENTS=('A2','A3','A4'); STEPS=57600; HORIZON=4200
LB='lower_bound_s'; MOVEMENTS=BASE/'pressure_audit'/'green_phase_movements.csv'

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)
def csvwrite(p,rows):
    need(rows,'Empty CSV')
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def staging(label):
    p=OUT/'staging';p.mkdir(parents=True,exist_ok=True);return Path(tempfile.mkdtemp(prefix=label+'_',dir=p))
def publish(d,p):
    p.parent.mkdir(parents=True,exist_ok=True);need(not p.exists(),'Refusing overwrite: '+str(p));d.rename(p)
def beta_id(b):return f'beta{int(round(b*100)):02d}'
def model_dir(b,s):return OUT/'models'/f'{beta_id(b)}_seed{s}'
def beta_cases():return [dict(study='beta',beta=b,scale=4,method='PPO-N',seed=s,demand=d) for b in BETAS for s in SEEDS for d in DEV]
def density_cases():return [dict(study='density',beta=0.,scale=k,method=m,seed=s,demand=d) for k in SCALES for m in ('PPO-QN','FT','MP') for s in (SEEDS if m=='PPO-QN' else (0,)) for d in TEST]
def case_id(c):return f"{c['study']}_{beta_id(c['beta'])}_scale{c['scale']}_{c['method']}_seed{c['seed']}_d{c['demand']}"
def eval_dir(c):return OUT/'evaluation'/case_id(c)

def plan_data():
    import v2_formal_freeze as f
    import v2_external_test_freeze as x
    import v2_formal_train_grid as t
    import step_5_34_rl_baselines as old
    p,d=f.verify_plan();xp,xd=x.verify()
    need(d=='8290e8126bb80625460c0904666526159a9d74ddc1cb8b451d25843e99b1241b','Original training plan changed')
    need(xd=='af4ddfc610708369dd1b82b4a59ee4dc5fcb2fc4cce69f704446f622cde22dea','Original test plan changed')
    old_digest=old.verify();op=read(old.OUT/'plan.json')
    model_hashes={}
    for j in p['jobs']:
        if j['variant'] not in ('PPO-QN','PPO-QPN'):continue
        t.verify_trained_one(j,d);path=t.job_paths(j)[1];h=sha(path)
        need(h==xp['provenance']['model_checkpoint_sha256'][j['job_id']],'Original checkpoint changed')
        model_hashes[j['job_id']]=h
    sources={n:sha(ROOT/'tests'/n) for n in ('baseline_controllers.py','step_5_34_rl_baselines.py','step_5_35_sensitivity.py')}
    # Freeze all design choices before new outcomes. Prior held-out results already known.
    return {'status':'SUPPLEMENTARY_POSTHOC_SENSITIVITY_NOT_INDEPENDENT_CONFIRMATION','original_training_plan_sha':d,'original_test_plan_sha':xd,'step_5_34_plan_sha':old_digest,'original_models':model_hashes,'sources':sources,'runtime':op['runtime'],'network_sha':op['network_sha'],'additional_sha':op['additional_sha'],'movement_sha':sha(MOVEMENTS),'betas':list(BETAS),'new_betas':list(NEW),'scales':list(SCALES),'seeds':list(SEEDS),'dev_demands':list(DEV),'density_demands':list(TEST),'training_steps':STEPS,'training_scale':4,'eval_seed':2028,'horizon':HORIZON,'eval_reward_beta':0.0,'hyperparameters':{'lr':.0003,'gamma':.99,'gae_lambda':.95,'clip_range':.2,'batch':64,'epochs':10,'rollout_per_agent':256,'architecture':[36,64,64,2],'cpu_threads':1},'baselines':{'FT':[10,10],'MP_hysteresis':.20},'beta_cases':beta_cases(),'density_cases':density_cases(),'limitations':['Neighbor observations always on for beta study; only beta varies.','Beta evaluated on two historical development demands; no selection on 730xx.','Demand shift is zero-shot: fixed policies trained at scale 4, no retraining or tuning at other scales.','Density study compares PPO-QN, FT and MP; Q-learning/DQN already compared at scale 4 in step 5.34.','Five reused 730xx demand templates, not fresh independent confirmation.','Different demand levels have different cohorts; compare controllers within scale.','No statistical significance or optimal beta claim.']}
def verify():
    p=OUT/'plan.json';need(p.is_file(),'Run --freeze first');need(read(p)==plan_data(),'Plan/runtime/source changed; STOP');return sha(p)
def original_model(b,s):
    import v2_formal_freeze as f
    import v2_formal_train_grid as t
    v='PPO-QN' if b==0 else 'PPO-QPN';j=next(j for j in f.jobs() if j['variant']==v and j['training_seed']==s)
    return t.job_paths(j)[1]
def model_path(b,s):return original_model(b,s) if b in (0.,.10) else model_dir(b,s)/'model.zip'
def check_model(b,s,plan,d=None):
    d=model_dir(b,s) if d is None else d
    if not d.exists():return False
    r=read(d/'metadata.json');need((r['beta'],r['seed'],r['plan_sha'],r['steps'],r['epochs'],r['episodes'])==(b,s,plan,STEPS,750,26),'Model metadata mismatch')
    need(r['model_sha']==sha(d/'model.zip') and r['log_sha']==sha(d/'training.csv'),'Model or log hash mismatch')
    events=r['route_events'];need(len(events)==27 and {e['demand_seed'] for e in events}==set(range(51001,51007)) and all(e['episode']==i and e['sumo_seed']==s*100000+i+1 for i,e in enumerate(events)),'Training schedule mismatch')
    return True

def make_env(path,scale,horizon,trip=None,beta=0.):
    from v2_downstream_env import MoscowTLSDownstreamV2Env
    return MoscowTLSDownstreamV2Env(route_file=path,tripinfo_output=trip,episode_seconds=horizon,decision_interval=5,demand_scale=float(scale),min_green=10,max_green=30,pressure_beta=beta,include_neighbor_obs=True,enforce_action_masks=True)
def train(b,s,plan,smoke_dir=None):
    import numpy as np
    import torch
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
    from stable_baselines3.common.callbacks import BaseCallback
    from shared_masked_vec_env import SharedMaskedSUMOVecEnv
    import v2_maskable_experiment as orig
    torch.set_num_threads(1);routes=orig.train_routes();budget=768 if smoke_dir else STEPS
    d=Path(smoke_dir) if smoke_dir else staging(f'train_{beta_id(b)}_{s}');print('WORK:',d,flush=True)
    class Cycling(orig.CyclingVecEnvMixin,SharedMaskedSUMOVecEnv):
        def __init__(self,e,schedule):super().__init__(e);self.setup(schedule)
    env=Cycling(make_env(routes[0].path,4,3600,beta=b),orig.RouteSchedule(routes,s))
    start=time.perf_counter();rows=[]
    class Audit(BaseCallback):
        def __init__(self):super().__init__();self.checked=self.episodes=0;self.rr=[];self.qq=[];self.c=Counter()
        def flush(self,complete):
            rows.append({'episode':self.episodes,'complete_episode':int(complete),'agent_transitions':self.checked,'mean_step_reward':mean(self.rr),'mean_normalized_queue':mean(self.qq),'teleports':self.c['teleports'],'arrived':self.c['arrived'],'elapsed_seconds':time.perf_counter()-start});self.rr=[];self.qq=[];self.c=Counter();self.episodes+=int(complete)
        def _on_step(self):
            masks=np.asarray(self.locals['action_masks'],bool);a=np.asarray(self.locals['actions']).reshape(-1).astype(int);infos=self.locals['infos'];done=np.asarray(self.locals['dones'],bool)
            need(masks.shape==(3,2) and np.array_equal(masks,self.training_env.last_step_masks) and masks[np.arange(3),a].all(),'Mask violation')
            need(all(i['rejected_switches']==0 and 'forced_max_green' not in i['outcomes'][1:] for i in infos),'Phase violation')
            need(not done.any() or done.all(),'Asynchronous done');self.checked+=3
            self.rr.extend(map(float,self.locals['rewards']));self.qq.extend(float(i['mean_queue_component']) for i in infos);self.c.update(infos[0]['traffic_counts'])
            if done.all():self.flush(True);print('EP',b,s,rows[-1],flush=True)
            return True
    try:
        model=MaskablePPO('MlpPolicy',env,learning_rate=3e-4,n_steps=256,batch_size=64,n_epochs=10,gamma=.99,gae_lambda=.95,clip_range=.2,seed=s,device='cpu',verbose=0,policy_kwargs={'net_arch':{'pi':[64,64],'vf':[64,64]},'activation_fn':torch.nn.Tanh})
        need(sum(p.numel() for p in model.policy.parameters())==13251 and env.observation_space.shape==(36,),'Architecture mismatch');audit=Audit();model.learn(total_timesteps=budget,callback=audit,use_masking=True)
        if audit.rr:audit.flush(False)
        need(audit.checked==budget and model.num_timesteps==budget and env.mask_checks>=budget and isinstance(model.rollout_buffer,MaskableRolloutBuffer) and model._n_updates==10*budget//768,'Training budget mismatch')
        events=list(env.events);model.save(str(d/'model.zip'))
    finally:env.close()
    if smoke_dir:print('PASS: beta training smoke, 768 transitions');return d/'model.zip'
    need(audit.episodes==26 and len(rows)==27,'Episode count mismatch');csvwrite(d/'training.csv',rows)
    write(d/'metadata.json',{'beta':b,'seed':s,'plan_sha':plan,'steps':budget,'epochs':model._n_updates,'episodes':audit.episodes,'route_events':events,'model_sha':sha(d/'model.zip'),'log_sha':sha(d/'training.csv'),'training_seconds':time.perf_counter()-start})
    check_model(b,s,plan,d);publish(d,model_dir(b,s));print('PASS: trained',b,s,flush=True)

def expand(path,scale):
    root=ET.parse(path).getroot();need(root.tag=='routes','Wrong route root');scheduled={};source=[]
    for e in root:
        need(e.tag in ('vType','vTypeDistribution','route','routeDistribution','vehicle'),'Unsupported demand tag: '+e.tag)
        if e.tag!='vehicle':continue
        v=e.attrib['id'];t=float(e.attrib['depart']);need('.' not in v and 0<=t<3600 and v not in scheduled,'Invalid source vehicle');source.append(t)
        for i in range(scale):scheduled[v if i==0 else f'{v}.{i}']=t
    cohort={v:t for v,t in scheduled.items() if 300<=t<3600}
    need(len(source)==328 and source==sorted(source) and len(scheduled)==328*scale and len(cohort)==300*scale,'Scaled universe mismatch')
    return {'path':Path(path),'sha256':sha(path),'scheduled':scheduled,'cohort':cohort}
def verified_routes():
    import v2_formal_freeze as f
    import v2_formal_development_grid as dev
    import v2_external_test_freeze as x
    import v2_external_test_grid as ext
    p,_=f.verify_plan();a=dev.verify_routes(p);b=ext.verified_test_routes(read(x.FROZEN))
    return {**a,**b}
def metrics(records,route,counts):
    scheduled,cohort=route['scheduled'],route['cohort'];n=len(scheduled);nc=len(cohort)
    need(set(records)<=set(scheduled),'Unrecognized TripInfo vehicle ID; inspect SUMO scaling')
    need(counts['arrived']==len(records) and 0<=counts['arrived']<=counts['departed']<=n and counts['remaining']>=0 and counts['teleports']>=0,'Traffic counters mismatch')
    for v,r in records.items():need(abs(scheduled[v]-(r['depart']-r['departDelay']))<=.035 and r['arrival']>=scheduled[v]-.035,'Planned departure mismatch: '+v)
    arrived=[records[v] for v in cohort if v in records];eligible=len(arrived)==nc and counts['arrived']==counts['departed']==n and counts['remaining']==counts['teleports']==0
    return {'fleet':n,'cohort_size':nc,'cohort_completed':len(arrived),'cohort_completion_pct':100*len(arrived)/nc,'all_completion_pct':100*len(records)/n,'unfinished':n-len(records),'uninserted':n-counts['departed'],'eligible':eligible,LB:mean((records[v]['arrival'] if v in records else HORIZON)-t for v,t in cohort.items()),'waiting_s_IF_ELIGIBLE':mean(r['waitingTime'] for r in arrived) if eligible else None,'travel_s_IF_ELIGIBLE':mean(r['duration'] for r in arrived) if eligible else None,'timeloss_s_IF_ELIGIBLE':mean(r['timeLoss'] for r in arrived) if eligible else None}
def evaluate(c,route,plan,smoke_dir=None,override_model=None):
    import numpy as np
    import torch,traci
    from sb3_contrib import MaskablePPO
    from baseline_controllers import FixedTime,SignedPhasePressure
    from step_5_34_rl_baselines import batch,masks,step
    import v2_external_test_grid as ext
    torch.set_num_threads(1);d=Path(smoke_dir) if smoke_dir else staging(case_id(c));print('WORK:',d,flush=True)
    m=c['method'];p=None;model=None;controller=None
    if m.startswith('PPO'):
        p=override_model or model_path(c['beta'],c['seed']);model=MaskablePPO.load(str(p),device='cpu')
        need(model.observation_space.shape==(36,) and model.action_space.n==2 and sum(x.numel() for x in model.policy.parameters())==13251,'Model architecture mismatch')
    else:controller=FixedTime(10,10) if m=='FT' else SignedPhasePressure(MOVEMENTS,hysteresis=.20)
    trip=d/'tripinfo.xml';env=make_env(route['path'],c['scale'],HORIZON,trip);cnt=Counter();q=[];infer=0.;arr3600=None
    try:
        obs,_=env.reset(seed=2028);o=batch(obs)
        if m=='MP':controller.initialize(env)
        for t in range(840):
            mask=masks(env);start=time.perf_counter()
            if model is not None:a,_=model.predict(o,action_masks=mask,deterministic=True)
            else:a=[controller.action(env,k) for k in AGENTS]
            infer+=time.perf_counter()-start;a=np.asarray(a,int).reshape(-1);need(a.shape==(3,) and mask[np.arange(3),a].all(),'Mask violation')
            o,_,done,info=step(env,a);cnt.update(info[AGENTS[0]]['traffic_counts']);q.extend(float(info[x]['mean_queue_component']) for x in AGENTS);need(done==(t==839),'Wrong horizon')
            if t==719:arr3600=cnt['arrived']
        remaining=int(traci.simulation.getMinExpectedNumber())
    finally:env.close()
    counts={k:int(cnt[k]) for k in ('departed','arrived','teleports')}|{'remaining':remaining}
    result=metrics(ext.parse_tripinfo(trip),route,counts)
    # Cross-check existing metric implementation at nominal scale.
    if c['scale']==4:
        orig=ext.metrics(ext.parse_tripinfo(trip),route,counts)
        need(math.isclose(result[LB],orig['cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s'],abs_tol=1e-8) and result['eligible']==orig['waiting_ranking_eligible'],'Nominal metric mismatch')
    r={**c,'plan_sha':plan,'route_sha':route['sha256'],'model_sha':sha(p) if p else None,'tripinfo_sha':sha(trip),'mean_normalized_queue':mean(q),'arrived_3600':int(arr3600),'decision_ms_per_three_agents':1000*infer/840,**counts,**result}
    write(d/'result.json',r)
    if not smoke_dir:check_eval(c,route,plan,d);publish(d,eval_dir(c))
    print('PASS:',case_id(c),counts,'eligible',result['eligible'],flush=True)
def check_eval(c,route,plan,d=None):
    import v2_external_test_grid as ext
    d=eval_dir(c) if d is None else d
    if not d.exists():return None
    r=read(d/'result.json');trip=d/'tripinfo.xml';p=model_path(c['beta'],c['seed']) if c['method'].startswith('PPO') else None
    need(all(r[k]==v for k,v in c.items()) and r['plan_sha']==plan and r['route_sha']==route['sha256'] and r['model_sha']==(sha(p) if p else None) and r['tripinfo_sha']==sha(trip),'Evaluation drift '+str(d))
    for k,v in metrics(ext.parse_tripinfo(trip),route,{k:r[k] for k in ('departed','arrived','teleports','remaining')}).items():need(math.isclose(r[k],v,rel_tol=0,abs_tol=1e-7) if isinstance(v,float) else r[k]==v,'Metric drift '+k)
    need(math.isfinite(r['mean_normalized_queue']) and r['mean_normalized_queue']>=0 and 0<=r['arrived_3600']<=r['arrived'],'Invalid supplemental counters');return r

def aggregate(rows):
    groups=[]
    for study,levels,methods in [('beta',BETAS,('PPO-N',)),('density',SCALES,('FT','MP','PPO-QN'))]:
        for level in levels:
            block=[r for r in rows if r['study']==study and r['beta' if study=='beta' else 'scale']==level]
            for m in methods:
                a=[r for r in block if r['method']==m];need(len(a)==(10 if study=='beta' else 25 if m=='PPO-QN' else 5),'Incomplete group')
                good=[r for r in a if r['eligible']]
                groups.append({'study':study,'beta':level if study=='beta' else 0.,'scale':4 if study=='beta' else level,'method':m,'runs':len(a),'eligible':len(good),'eligible_pct':100*len(good)/len(a),'teleports_total':sum(r['teleports'] for r in a),'teleports_per_run':mean(r['teleports'] for r in a),'unfinished_total':sum(r['unfinished'] for r in a),'unfinished_per_run':mean(r['unfinished'] for r in a),'cohort_completion_pct':mean(r['cohort_completion_pct'] for r in a),'all_completion_pct':mean(r['all_completion_pct'] for r in a),'lower_bound_mean_s':mean(r[LB] for r in a),'lower_bound_sd_s':stdev(r[LB] for r in a),'mean_normalized_queue':mean(r['mean_normalized_queue'] for r in a),'arrived_3600_mean':mean(r['arrived_3600'] for r in a),'mean_decision_ms_per_three_agents':mean(r['decision_ms_per_three_agents'] for r in a)})
    return groups

def paired(rows):
    # Beta: compare only blocks eligible for all six configurations.
    index={case_id(r):r for r in rows};out=[];coverage=[]
    bblocks=[]
    for s in SEEDS:
        for d in DEV:
            a=[index[case_id(dict(study='beta',beta=b,scale=4,method='PPO-N',seed=s,demand=d))] for b in BETAS]
            if all(r['eligible'] for r in a):bblocks.append(a)
    coverage.append({'study':'beta','scale':4,'common_blocks':len(bblocks),'total_blocks':10})
    for i,b in enumerate(BETAS):
        a=[r[i] for r in bblocks];out.append(common_row('beta',b,4,'PPO-N',a))
    # Density: match the same demand and PPO seed. Deterministic baselines repeat as references,
    # not independent replications; unconditional groups count each actual baseline once.
    for k in SCALES:
        blocks=[];methods=('FT','MP','PPO-QN')
        for s in SEEDS:
            for d in TEST:
                a=[index[case_id(dict(study='density',beta=0.,scale=k,method=m,seed=s if m=='PPO-QN' else 0,demand=d))] for m in methods]
                if all(r['eligible'] for r in a):blocks.append(a)
        coverage.append({'study':'density','scale':k,'common_blocks':len(blocks),'total_blocks':25})
        for i,m in enumerate(methods):out.append(common_row('density',0.,k,m,[r[i] for r in blocks]))
    return out,coverage

def common_row(study,b,k,m,a):
    return {'study':study,'beta':b,'scale':k,'method':m,'common_blocks':len(a),'waiting_common_s':mean(r['waiting_s_IF_ELIGIBLE'] for r in a) if a else None,'travel_common_s':mean(r['travel_s_IF_ELIGIBLE'] for r in a) if a else None,'timeloss_common_s':mean(r['timeloss_s_IF_ELIGIBLE'] for r in a) if a else None}

def summarize(plan,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    need(len(rows)==235 and len({case_id(r) for r in rows})==235,'Incomplete evaluation')
    d=staging('summary');groups=aggregate(rows);common,coverage=paired(rows)
    csvwrite(d/'all_runs.csv',rows);csvwrite(d/'beta_summary.csv',[r for r in groups if r['study']=='beta']);csvwrite(d/'density_summary.csv',[r for r in groups if r['study']=='density']);csvwrite(d/'common_eligible_metrics.csv',common);csvwrite(d/'common_eligible_coverage.csv',coverage)
    # Demand-level profiles retain demand as the primary unit, never pool repeated baseline as extra independent draws.
    profiles=[]
    for study,levels,methods,demands in [('beta',BETAS,('PPO-N',),DEV),('density',SCALES,('FT','MP','PPO-QN'),TEST)]:
        for l in levels:
            for m in methods:
                for seed in demands:
                    a=[r for r in rows if r['study']==study and r['beta' if study=='beta' else 'scale']==l and r['method']==m and r['demand']==seed]
                    profiles.append({'study':study,'beta':l if study=='beta' else 0.,'scale':4 if study=='beta' else l,'method':m,'demand':seed,'runs':len(a),'lower_bound_mean_s':mean(r[LB] for r in a),'eligible_pct':100*mean(r['eligible'] for r in a),'teleports_per_run':mean(r['teleports'] for r in a),'completion_pct':mean(r['cohort_completion_pct'] for r in a)})
    csvwrite(d/'demand_profiles.csv',profiles)
    plt.rcParams.update({'font.size':12,'axes.labelweight':'bold','axes.titleweight':'bold'})
    for study,xkey,xlab,methods in [('beta','beta','Коэффициент β',('PPO-N',)),('density','scale','Масштаб транспортного спроса',('FT','MP','PPO-QN'))]:
        for metric,ylab,tag in [('lower_bound_mean_s','Нижняя граница времени до прибытия, с','time'),('teleports_per_run','Телепортации на запуск','teleports'),('eligible_pct','Допустимые запуски, %','eligible'),('mean_normalized_queue','Средняя нормализованная очередь','queue')]:
            fig,ax=plt.subplots(figsize=(7.6,4.6))
            for m in methods:
                a=[r for r in groups if r['study']==study and r['method']==m];ax.plot([r[xkey] for r in a],[r[metric] for r in a],marker='o',label=m,linewidth=2)
            ax.set_xlabel(xlab);ax.set_ylabel(ylab);ax.set_xticks(BETAS if study=='beta' else SCALES);ax.grid(alpha=.25)
            if study=='density':ax.legend()
            if metric=='eligible_pct':ax.set_ylim(-3,103)
            fig.tight_layout();fig.savefig(d/f'{study}_{tag}_RU.png',dpi=300);fig.savefig(d/f'{study}_{tag}_RU.svg');plt.close(fig)
    write(d/'summary.json',{'status':'POSTHOC_DESCRIPTIVE','plan_sha':plan,'groups':groups,'common_eligible':common,'coverage':coverage,'limitations':read(OUT/'plan.json')['limitations'],'files_sha256':{p.name:sha(p) for p in sorted(d.iterdir()) if p.is_file()}})
    publish(d,OUT/'summary');print(json.dumps(groups,indent=2));print('PASS: 235-run descriptive sensitivity analysis, 8 PNG + 8 SVG plots')

def self_test():
    assert len(beta_cases())==60 and len(density_cases())==175 and len({case_id(c) for c in beta_cases()+density_cases()})==235
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'r.xml';root=ET.Element('routes')
        for i in range(328):ET.SubElement(root,'vehicle',id=f'v{i}',depart=str(0 if i<28 else 300+i))
        ET.ElementTree(root).write(p)
        for k in SCALES:
            route=expand(p,k);n=328*k;nc=300*k
            assert len(route['scheduled'])==n and len(route['cohort'])==nc
            rec={v:{'arrival':t+100,'depart':t+2,'departDelay':2.,'waitingTime':10.,'duration':98.,'timeLoss':20.} for v,t in route['scheduled'].items()}
            c={'arrived':n,'departed':n,'teleports':0,'remaining':0};r=metrics(rec,route,c);assert r['eligible'] and r[LB]==100 and r['waiting_s_IF_ELIGIBLE']==10
            rec.pop(next(iter(route['cohort'])));c['arrived']-=1;c['remaining']=1;r=metrics(rec,route,c);assert not r['eligible'] and r['unfinished']==1 and r['waiting_s_IF_ELIGIBLE'] is None and r[LB]>100
    fake=[{**c,'eligible':True,'teleports':0,'unfinished':0,'cohort_completion_pct':100.,'all_completion_pct':100.,LB:200.,'mean_normalized_queue':.1,'arrived_3600':100,'decision_ms_per_three_agents':.5,'waiting_s_IF_ELIGIBLE':20.,'travel_s_IF_ELIGIBLE':190.,'timeloss_s_IF_ELIGIBLE':50.} for c in beta_cases()+density_cases()]
    assert len(aggregate(fake))==21 and all(x['common_blocks']==x['total_blocks'] for x in paired(fake)[1]);fake[0]['eligible']=False;assert paired(fake)[1][0]['common_blocks']==9
    print('PASS: case grid, scaled cohort metrics (2–6), censoring, eligibility, common-block aggregation; NO SUMO')

def smoke():
    import v2_maskable_experiment as orig
    plan_data();p=orig.train_routes()[0].path
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);td=d/'train';td.mkdir();m=train(.03,11,None,td)
        # Full horizon at extreme scales, train-only demand. Validate SUMO replica IDs and TripInfo.
        for k,method in ((2,'PPO-QN'),(4,'FT'),(6,'MP')):
            e=d/f'eval{k}';e.mkdir();c=dict(study='smoke',beta=0.,scale=k,method=method,seed=11 if method=='PPO-QN' else 0,demand=51001)
            evaluate(c,expand(p,k),None,e,m if method=='PPO-QN' else None)
    print('PASS: real SUMO beta update + masked PPO/FT/MP + scaled TripInfo (not research data)')

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    for f in ('self-test','smoke','freeze','audit','train-next','train-all','beta-next','beta-all','density-next','density-all','summary'):g.add_argument('--'+f,action='store_true')
    a=p.parse_args()
    if a.self_test:self_test();return
    if a.smoke:smoke();return
    if a.freeze:
        OUT.mkdir(parents=True,exist_ok=True);write(OUT/'plan.json',plan_data());print('PASS: sensitivity plan frozen; no new result generated');return
    plan=verify();jobs=[(b,s) for b in NEW for s in SEEDS];missing=[(b,s) for b,s in jobs if not check_model(b,s,plan)]
    print('Training complete:',20-len(missing),'/20 new models',flush=True)
    if a.train_next or a.train_all:
        for b,s in (missing[:1] if a.train_next else missing):train(b,s,plan)
        return
    if missing:
        if a.audit:return
        raise RuntimeError('Complete all 20 new models before evaluation')
    routes=verified_routes();expanded={}
    for c in beta_cases()+density_cases():
        k=(c['demand'],c['scale'])
        if k not in expanded:
            r=routes[k[0]];expanded[k]=expand(r['path'],k[1]);need(expanded[k]['sha256']==r['sha256'],'Route drift')
            if k[1]==4:need(expanded[k]['scheduled']==r['scheduled'] and expanded[k]['cohort']==r['cohort'],'Nominal route mismatch')
    rows=[];bp=[];dp=[]
    for c in beta_cases()+density_cases():
        r=check_eval(c,expanded[c['demand'],c['scale']],plan)
        if r is None:(bp if c['study']=='beta' else dp).append(c)
        else:rows.append(r)
    print('Beta evaluation complete:',60-len(bp),'/60',flush=True);print('Density evaluation complete:',175-len(dp),'/175',flush=True)
    if a.beta_next or a.beta_all:
        for c in (bp[:1] if a.beta_next else bp):evaluate(c,expanded[c['demand'],c['scale']],plan)
    if a.density_next or a.density_all:
        need(not bp,'Complete beta evaluation first (no outcome-dependent model selection)')
        for c in (dp[:1] if a.density_next else dp):evaluate(c,expanded[c['demand'],c['scale']],plan)
    if a.summary:
        need(not bp and not dp,'Complete all 235 evaluations');target=OUT/'summary'
        if target.exists():
            info=read(target/'summary.json');need(info['plan_sha']==plan and all(sha(target/n)==h for n,h in info['files_sha256'].items()),'Summary drift');print('PASS: existing summary verified (no overwrite)')
        else:summarize(plan,rows)
if __name__=='__main__':main()
