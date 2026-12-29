"""New 7-TLS control footprint on the SAME Moscow network; never edits V2.
Use Python 3.11 project venv. See README for scope and commands.
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, importlib.util, json, math, sys, tempfile, time
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
import xml.etree.ElementTree as ET
import step_5_35_sensitivity as s
ROOT=s.ROOT; OUT=s.BASE/'v3_scalability_SUPPLEMENTARY_v1'; NET=ROOT/'2026-10-28-02-48-30'/'osm.net.xml.gz'
TLS={'A2':'267758239','A3':'267758240','A4':'410985382','A5':'267758015','A6':'267758016','A7':'267758014','A8':'410992738'}
AGENTS=tuple(TLS); SEEDS=s.SEEDS; VARIANTS=('PPO-Q','PPO-QN'); DEV=s.DEV; N=len(AGENTS); OBS=15+N+4+14; STEPS=N*256*75
need=s.need; read=s.read; write=s.write; sha=s.sha; csvwrite=s.csvwrite

def stage(label):
    p=OUT/'staging';p.mkdir(parents=True,exist_ok=True);return Path(tempfile.mkdtemp(prefix=label+'_',dir=p))
def topology(path=NET):
    with gzip.open(path,'rb') as f:r=ET.parse(f).getroot()
    junctions={j.get('id'): (float(j.get('x')),float(j.get('y'))) for j in r.findall('junction')}; result={}
    for a,t in TLS.items():
        logics=[l for l in r.findall('tlLogic') if l.get('id')==t];need(len(logics)==1,'Expected one original program '+t)
        phases=logics[0].findall('phase');states=[p.get('state') for p in phases];need(len(states)==4 and all('y' in states[i] for i in (1,3)) and all('y' not in states[i] for i in (0,2)),'Incompatible phases '+t)
        cs=[c for c in r.findall('connection') if c.get('tl')==t];links=[(int(c.get('linkIndex')),c.get('from')+'_'+c.get('fromLane'),c.get('to')+'_'+c.get('toLane')) for c in cs];need(links and max(i for i,_,_ in links)<len(states[0]),'Link index')
        ins=sorted({u for _,u,_ in links});need(1<=len(ins)<=5,'Lane count')
        pairs={str(i):sorted({(u,v) for j,u,v in links if states[i][j] in 'Gg'}) for i in (0,2)};need(all(pairs.values()),'Empty green movement')
        xy=junctions[t];neighbors=sorted((b for b in TLS if b!=a),key=lambda b:(math.dist(xy,junctions[TLS[b]]),b))[:2]
        result[a]={'tls':t,'states':states,'yellow':[float(phases[i].get('duration')) for i in (1,3)],'xy':list(xy),'neighbors':neighbors,'incoming':ins,'phase_pairs':{k:[list(p) for p in v] for k,v in pairs.items()},'outgoing':sorted({v for ps in pairs.values() for _,v in ps})}
    return result

def additional(path,top):
    root=ET.Element('additional')
    for a in AGENTS:
        t=top[a];l=ET.SubElement(root,'tlLogic',id=t['tls'],type='static',programID='rl_multi_smoke',offset='0')
        for i,state in enumerate(t['states']):ET.SubElement(l,'phase',duration=str(1000 if i%2==0 else t['yellow'][i//2]),state=state)
    ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)

def cases():return [dict(footprint=7,method=m,seed=k,demand=d) for m in (*VARIANTS,'FT','MP') for k in (SEEDS if m in VARIANTS else (0,)) for d in DEV]
def cid(c):return f"{c['footprint']}TLS_{c['method']}_seed{c['seed']}_d{c['demand']}"
def plan_data():
    p=s.plan_data(); top=topology()
    return {'status':'SUPPLEMENTARY_EXPANDED_CONTROL_FOOTPRINT_NOT_NEW_ROAD_NETWORK','v2_reference':p,'topology':top,'source_hashes':{n:sha(ROOT/'tests'/n) for n in ('step_5_36_scalability.py','step_5_35_sensitivity.py','multi_tls_parallel_env.py','shared_masked_vec_env.py','v2_downstream_core.py','generate_demand_splits.py')},'variants':list(VARIANTS),'seeds':list(SEEDS),'obs_dim':OBS,'agent_transitions':STEPS,'decision_ticks':256*75,'scale':4,'cases':cases(),'neighbor_rule':'two nearest controlled TLS by Euclidean distance, ties by agent ID','reward':'negative normalized queue; beta=0','baseline':'FT 10/10; signed MP hysteresis 0.20; no retuning','notes':['same road network, larger controlled footprint; not city-wide scalability','equal simulation decision budget; more agent transitions at 7 TLS','7-TLS input differs from V2, no transfer of old PPO weights']}

def freeze():
    p=OUT/'plan.json';need(not p.exists(),'Plan exists; use --audit');d=stage('freeze');data=plan_data();additional(d/'expanded.add.xml',data['topology']);data['additional_sha']=sha(d/'expanded.add.xml');write(d/'plan.json',data)
    # publish only after both files are complete
    need(not (OUT/'expanded.add.xml').exists(),'Existing additional file, inspect');(d/'expanded.add.xml').rename(OUT/'expanded.add.xml');(d/'plan.json').rename(p);d.rmdir();print('FROZEN',sha(p))
def verify():
    p=OUT/'plan.json';need(p.is_file(),'Run --freeze first');x=read(p);h=x.pop('additional_sha');need(h==sha(OUT/'expanded.add.xml') and x==plan_data(),'Plan/runtime/source changed');return sha(p)

def make_env(path,trip,top,add,neighbor=True,horizon=4200):
    import numpy as np, traci
    from gymnasium import spaces
    from v2_downstream_core import compute_downstream_features
    # Isolated module instance; old imported V2 module and files remain untouched.
    spec=importlib.util.spec_from_file_location('_isolated_7tls_env',ROOT/'tests'/'multi_tls_parallel_env.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    mod.TLS=TLS.copy();mod.EXPECTED_STATES={a:t['states'] for a,t in top.items()};mod.ADDITIONAL=Path(add)
    class Expanded(mod.MoscowTLSParallelEnv):
        def __init__(self):
            super().__init__(episode_seconds=horizon,decision_interval=5,demand_scale=4.,min_green=10,max_green=30,route_file=path,tripinfo_output=trip,include_neighbor_obs=neighbor,pressure_beta=0.,enforce_action_masks=True)
            self.obs_size=OBS; self.observation_spaces={a:spaces.Box(0.,np.inf,(OBS,),dtype=np.float32) for a in AGENTS}; self.dc={}
        def reset(self,*a,**kw):self.dc={};return super().reset(*a,**kw)
        def _observation(self,a):
            q=self._queue_values(a);n=len(q);need(n<=5,'Too many lanes');now=traci.simulation.getTime()
            def phase_elapsed(b):
                t=self.tracker[b];g=t['green_since'];return [float(t['phase']==k) for k in range(4)]+[0. if g is None else min(max((now-g)/self.max_green,0.),1.)]
            o=q+[0.]*(5-n)+[1.]*n+[0.]*(5-n)+phase_elapsed(a)+[float(a==b) for b in AGENTS]
            lanes=tuple(top[a]['outgoing']);
            for l in lanes:
                if l not in self.dc:self.dc[l]=max(1.,traci.lane.getLength(l)/7.5)
            o+=list(compute_downstream_features(lanes,{l:traci.lane.getLastStepOccupancy(l) for l in lanes},{l:traci.lane.getLastStepHaltingNumber(l) for l in lanes},self.dc))
            for b in top[a]['neighbors']:o+=([self._qnorm(b)]+phase_elapsed(b)+[1.]) if neighbor else [0.]*7
            v=np.asarray(o,np.float32);need(v.shape==(OBS,) and np.isfinite(v).all() and (v>=0).all(),'Observation invalid');return v
    return Expanded()

def mp_action(env,a,top,cap):
    import traci
    mask=env.action_masks(a)
    if not mask[1]:return 0
    if not mask[0]:return 1
    p=env.tracker[a]['phase'];pairs=top[a]['phase_pairs'];lanes={l for ps in pairs.values() for pair in ps for l in pair}
    for l in lanes:
        if l not in cap:cap[l]=max(1.,traci.lane.getLength(l)/7.5)
    n={l:traci.lane.getLastStepVehicleNumber(l)/cap[l] for l in lanes};score=lambda k:sum(n[u]-n[v] for u,v in pairs[str(k)])
    return int(score(2 if p==0 else 0)>score(p)+.20)

def model_dir(m,k):return OUT/'models'/f'{m}_seed{k}'
def model_path(m,k):return model_dir(m,k)/'model.zip'
def check_model(m,k,plan,d=None):
    d=model_dir(m,k) if d is None else d
    if not d.exists():return False
    x=read(d/'metadata.json');need((x['method'],x['seed'],x['plan_sha'],x['steps'])==(m,k,plan,STEPS) and x['model_sha']==sha(d/'model.zip') and x['log_sha']==sha(d/'training.csv'),'Model integrity')
    events=x['route_events'];need(len(events)==27 and {v['demand_seed'] for v in events}==set(range(51001,51007)) and all(v['episode']==i and v['sumo_seed']==k*100000+i+1 for i,v in enumerate(events)),'Training schedule mismatch')
    with (d/'training.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    need(len(rows)==75 and all(int(r['steps'])==N*256*(i+1) and math.isfinite(float(r['mean_reward'])) for i,r in enumerate(rows)),'Rollout log mismatch');return True

def train(m,k,plan,smoke=None):
    import numpy as np, torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import VecEnv
    from shared_masked_vec_env import SharedMaskedSUMOVecEnv
    import v2_maskable_experiment as orig
    torch.set_num_threads(1);top=topology();d=Path(smoke) if smoke else stage('train');add=OUT/'expanded.add.xml' if not smoke else d/'expanded.add.xml'
    if smoke:additional(add,top)
    routes=orig.train_routes();env=make_env(routes[0].path,None,top,add,m=='PPO-QN',3600)
    class Adapter(orig.CyclingVecEnvMixin,SharedMaskedSUMOVecEnv):
        def __init__(self):
            self.parallel_env=env;self.agent_order=AGENTS;self._pending_seed=None;self._waiting_actions=None;self.last_step_masks=None;self.last_step_actions=None;self.mask_checks=0;self.episode_resets=0;self._closed=False
            VecEnv.__init__(self,N,env.observation_space(AGENTS[0]),env.action_space(AGENTS[0]));self.setup(orig.RouteSchedule(routes,k))
    vec=Adapter();rows=[];start=time.perf_counter()
    class Audit(BaseCallback):
        def __init__(self):super().__init__();self.r=[];self.q=[]
        def _on_step(self):
            masks=np.asarray(self.locals['action_masks'],bool);a=np.asarray(self.locals['actions']).reshape(-1).astype(int);infos=self.locals['infos'];need(masks.shape==(N,2) and masks[np.arange(N),a].all() and np.array_equal(masks,vec.last_step_masks),'Mask violation');need(all(i['rejected_switches']==0 and 'forced_max_green' not in i['outcomes'][1:] for i in infos),'Phase violation');self.r.extend(map(float,self.locals['rewards']));self.q.extend(i['mean_queue_component'] for i in infos);return True
        def _on_rollout_end(self):
            rows.append({'steps':self.num_timesteps,'mean_reward':mean(self.r),'mean_queue':mean(self.q),'elapsed_s':time.perf_counter()-start});self.r=[];self.q=[]
    budget=N*256 if smoke else STEPS
    try:
        p=MaskablePPO('MlpPolicy',vec,learning_rate=.0003,n_steps=256,batch_size=64,n_epochs=10,gamma=.99,gae_lambda=.95,clip_range=.2,seed=k,device='cpu',verbose=0,policy_kwargs={'net_arch':{'pi':[64,64],'vf':[64,64]},'activation_fn':torch.nn.Tanh});need(sum(x.numel() for x in p.policy.parameters())==13763,'Parameter mismatch');p.learn(total_timesteps=budget,callback=Audit(),use_masking=True);need(p.num_timesteps==budget and vec.mask_checks==budget and p._n_updates==10*budget//(N*256),'Budget mismatch');p.save(str(d/'model.zip'));events=vec.events
    finally:vec.close()
    if smoke:return d/'model.zip'
    csvwrite(d/'training.csv',rows);write(d/'metadata.json',{'method':m,'seed':k,'plan_sha':plan,'steps':budget,'model_sha':sha(d/'model.zip'),'log_sha':sha(d/'training.csv'),'route_events':events,'elapsed_s':time.perf_counter()-start});check_model(m,k,plan,d);s.publish(d,model_dir(m,k));print('PASS trained',m,k,flush=True)

def evaluate(c,route,plan,d,model=None,add=None):
    """One common evaluator for both control footprints. Writes into staging only."""
    import numpy as np, torch,traci
    from sb3_contrib import MaskablePPO
    from baseline_controllers import FixedTime,SignedPhasePressure
    import step_5_34_rl_baselines as old
    import v2_external_test_grid as ext
    torch.set_num_threads(1);m=c['method'];n=c['footprint'];top=topology() if n==7 else None;agents=AGENTS if n==7 else old.AGENTS
    trip=d/'tripinfo.xml';env=make_env(route['path'],trip,top,add or OUT/'expanded.add.xml',m!='PPO-Q') if n==7 else old.env_make(route['path'],4200,trip)
    p=None;controller=None;cap={}
    if m.startswith('PPO'):p=MaskablePPO.load(str(model),device='cpu');need(p.observation_space.shape==((OBS if n==7 else 36),),'Checkpoint dimension')
    elif m in old.METHODS:p=old.make(m,c['seed']);p.load(model)
    elif m=='FT':controller=FixedTime(10,10)
    elif m=='MP' and n==3:controller=SignedPhasePressure(s.MOVEMENTS,hysteresis=.20)
    cnt=Counter();q=[];infer=0.;arr3600=None
    try:
        o,_=env.reset(seed=2028)
        if m=='MP' and n==3:controller.initialize(env)
        for t in range(840):
            obs=np.stack([o[a] for a in agents]);mask=np.stack([env.action_masks(a) for a in agents]);start=time.perf_counter()
            if m.startswith('PPO'):acts,_=p.predict(obs,action_masks=mask,deterministic=True)
            elif m in old.METHODS:acts=old.choose(p.predict(obs,mask),mask)
            elif m=='MP' and n==7:acts=[mp_action(env,a,top,cap) for a in agents]
            else:acts=[controller.action(env,a) for a in agents]
            infer+=time.perf_counter()-start;acts=np.asarray(acts,int).reshape(-1);need(acts.shape==(n,) and mask[np.arange(n),acts].all(),'Mask violation')
            o,r,term,trunc,info=env.step(dict(zip(agents,map(int,acts))));need(all((term[a] or trunc[a])==(t==839) for a in agents),'Horizon mismatch');need(all(info[a]['rejected_switches']==0 and 'forced_max_green' not in info[a]['outcomes'][1:] for a in agents),'Phase violation');cnt.update(info[agents[0]]['traffic_counts']);q.extend(info[a]['mean_queue_component'] for a in agents)
            if t==719:arr3600=cnt['arrived']
        remaining=int(traci.simulation.getMinExpectedNumber())
    finally:env.close()
    counts={k:int(cnt[k]) for k in ('departed','arrived','teleports')}|{'remaining':remaining};result=s.metrics(ext.parse_tripinfo(trip),route,counts)
    x={**c,'plan_sha':plan,'route_sha':route['sha256'],'model_sha':sha(model) if model else None,'tripinfo_sha':sha(trip),**counts,**result,'mean_normalized_queue':mean(q),'arrived_3600':int(arr3600),'decision_ms_per_tick':1000*infer/840};write(d/'result.json',x);return x

def check_eval(c,route,plan,d,model):
    if not d.exists():return None
    import v2_external_test_grid as ext
    x=read(d/'result.json');trip=d/'tripinfo.xml';need(all(x[k]==v for k,v in c.items()) and x['plan_sha']==plan and x['route_sha']==route['sha256'] and x['model_sha']==(sha(model) if model else None) and x['tripinfo_sha']==sha(trip),'Evaluation drift '+str(d))
    for k,v in s.metrics(ext.parse_tripinfo(trip),route,{k:x[k] for k in ('arrived','departed','teleports','remaining')}).items():need(math.isclose(x[k],v,abs_tol=1e-7,rel_tol=0) if isinstance(v,float) else x[k]==v,'Metric drift '+k)
    need(math.isfinite(x['mean_normalized_queue']) and x['mean_normalized_queue']>=0 and 0<=x['arrived_3600']<=x['arrived'] and math.isfinite(x['decision_ms_per_tick']) and x['decision_ms_per_tick']>=0,'Supplemental metric invalid');return x

def summarize(rows,out):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    groups=[]
    for n,m in sorted({(x['footprint'],x['method']) for x in rows}):
        a=[x for x in rows if (x['footprint'],x['method'])==(n,m)];groups.append({'footprint':n,'method':m,'runs':len(a),'eligible':sum(x['eligible'] for x in a),'teleports_per_run':mean(x['teleports'] for x in a),'unfinished_per_run':mean(x['unfinished'] for x in a),'completion_pct':mean(x['cohort_completion_pct'] for x in a),'lower_bound_mean_s':mean(x[s.LB] for x in a),'lower_bound_sd_s':stdev(x[s.LB] for x in a),'mean_normalized_queue':mean(x['mean_normalized_queue'] for x in a),'arrived_3600_mean':mean(x['arrived_3600'] for x in a),'decision_ms_per_tick':mean(x['decision_ms_per_tick'] for x in a)})
    csvwrite(out/'all_runs.csv',rows);csvwrite(out/'method_summary.csv',groups)
    plt.rcParams.update({'font.size':12,'axes.labelweight':'bold'})
    for k,label in [('lower_bound_mean_s','Нижняя граница времени до прибытия, с'),('teleports_per_run','Телепортации на запуск')]:
        fig,ax=plt.subplots(figsize=(9,4.6));ax.bar([f"{g['footprint']} TLS\n{g['method']}" for g in groups],[g[k] for g in groups]);ax.set_ylabel(label);ax.tick_params(axis='x',labelsize=9);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/(k+'_RU.png'),dpi=200);fig.savefig(out/(k+'_RU.svg'));plt.close(fig)
    return groups

def self_test():
    t=topology();need(len(t)==7 and OBS==40 and STEPS==134400 and len(cases())==24,'Design');need(all(len(t[a]['neighbors'])==2 and a not in t[a]['neighbors'] for a in AGENTS),'Neighbors');
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'add.xml';additional(p,t);need(len(ET.parse(p).getroot())==7,'Additional program')
    print('PASS: 7 compatible TLS, 40D, 24 development cases; NO SUMO')
def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    for cmd in ('self-test','smoke','freeze','train-next','train-all','eval-next','eval-all','audit','summary'):g.add_argument('--'+cmd,action='store_true')
    a=p.parse_args()
    if a.self_test:self_test();return
    if a.smoke:
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);model=train('PPO-QN',11,None,d);route=s.expand(s.verified_routes()[51007]['path'],4)
            for m in ('PPO-QN','FT','MP'):
                case={'footprint':7,'method':m,'seed':11 if m=='PPO-QN' else 0,'demand':51007};w=d/m;w.mkdir();evaluate(case,route,None,w,model if m=='PPO-QN' else None,d/'expanded.add.xml')
        print('PASS: real expanded PPO training + PPO/FT/MP evaluation smoke (not research data)');return
    if a.freeze:freeze();return
    plan=verify();jobs=[(m,k) for m in VARIANTS for k in SEEDS];pending=[(m,k) for m,k in jobs if not check_model(m,k,plan)];print('Training complete:',10-len(pending),'/10')
    if a.train_next or a.train_all:
        for m,k in (pending[:1] if a.train_next else pending):train(m,k,plan)
        return
    routes={k:s.expand(v['path'],4) for k,v in s.verified_routes().items() if k in DEV};rows=[];todo=[]
    for c in cases():
        m=c['method'];k=c['seed'];model=model_path(m,k) if m in VARIANTS else None;d=OUT/'evaluation'/cid(c);r=check_eval(c,routes[c['demand']],plan,d,model)
        if r is None:todo.append(c)
        else:rows.append(r)
    print('Evaluation complete:',len(rows),'/24')
    if a.audit:return
    need(not pending,'Complete training first')
    if a.eval_next or a.eval_all:
        for c in (todo[:1] if a.eval_next else todo):
            d=stage(cid(c));m=c['method'];model=model_path(m,c['seed']) if m in VARIANTS else None;r=evaluate(c,routes[c['demand']],plan,d,model);check_eval(c,routes[c['demand']],plan,d,model);s.publish(d,OUT/'evaluation'/cid(c));print('PASS',cid(c),r['eligible'],flush=True)
    else:
        need(not todo,'Complete evaluation first');d=stage('summary');groups=summarize(rows,d);csvwrite(d/'training_runtime.csv',[{'method':m,'seed':k,'agent_transitions':STEPS,'training_seconds':read(model_dir(m,k)/'metadata.json')['elapsed_s']} for m,k in jobs]);write(d/'summary.json',{'plan_sha':plan,'groups':groups,'hashes':{p.name:sha(p) for p in d.iterdir() if p.is_file()}});s.publish(d,OUT/'summary');print('PASS: 24 development runs',json.dumps(groups,indent=2))
if __name__=='__main__':main()
