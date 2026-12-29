"""Supplementary POST-HOC masked tabular Q-learning / DQN vs frozen V2 PPO-QN.
Run from original project root, Python 3.11 venv. No original files changed.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, sys, time, subprocess
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'04_Experiments'/'multi_agent_design'
OUT=BASE/'v2_rl_baselines_SUPPLEMENTARY_POSTHOC_v1'
PREF=BASE/'formal_preflight'
METHODS=('Q-learning-QN','DQN-QN'); SEEDS=(11,22,33,44,55); DEMANDS=tuple(range(73001,73006))
AGENTS=('A2','A3','A4'); STEPS=57600; GAMMA=.99
HYPER={'gamma':GAMMA,'epsilon_start':1.,'epsilon_end':.05,'epsilon_decay_transitions':23040,
       'tabular_alpha':.1,'queue_bins':[.05,.2,.5],'elapsed_bins':[1/3,2/3],
       'dqn_lr':.0003,'dqn_batch':64,'dqn_replay':50000,'dqn_warmup':1024,
       'dqn_update_every_decision_ticks':4,'dqn_target_every_updates':250,'dqn_arch':[36,64,64,2],'dqn_grad_clip':10.,'dqn_loss':'Huber','bootstrap_on_time_limit':True,'evaluation_tie_break':'lowest valid action index'}

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f: json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False)
def csvwrite(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

def key(o,m):
    # Compact tabular approximation: aggregate local queues and downstream;
    # keep identity, phase, elapsed bins, neighbor queue/phase and presence.
    b=lambda v: int(np.searchsorted(HYPER['queue_bins'],v,side='right'))
    e=lambda v: int(np.searchsorted(HYPER['elapsed_bins'],v,side='right'))
    local=o[:5][o[5:10]>.5]
    k=[int(np.argmax(o[15:18])),int(np.argmax(o[10:14])),e(o[14]),
       b(float(local.mean()) if len(local) else 0), b(float(local.max()) if len(local) else 0),
       b(o[18]), b(o[19]), b(o[20]), int(o[21]>0)]
    for i in (22,29):
        k.extend([int(o[i+6]>.5),b(o[i]),int(np.argmax(o[i+1:i+5])),e(o[i+5])])
    return tuple(k+[int(m[0]),int(m[1])])

class Tabular:
    def __init__(self): self.q={}; self.updates=0
    def values(self,o,m): return self.q.get(key(o,m),np.zeros(2,dtype=np.float32))
    def predict(self,o,m): return np.stack([self.values(x,z) for x,z in zip(o,m)])
    def learn(self,o,m,a,r,n,nm,t):
        # Synchronous targets before applying any of the three updates.
        targets=[float(y)+GAMMA*float(np.max(self.values(x,z)[z])) for y,x,z in zip(r,n,nm)]
        for x,z,u,target in zip(o,m,a,targets):
            v=self.q.setdefault(key(x,z),np.zeros(2,dtype=np.float32))
            v[u]+=.1*(target-v[u]); self.updates+=1
        return None
    def save(self,p):
        keys=np.array(list(self.q),dtype=np.int16); vals=np.array(list(self.q.values()),dtype=np.float32)
        np.savez_compressed(p,keys=keys,values=vals)
    def load(self,p):
        with np.load(p,allow_pickle=False) as d: self.q={tuple(k):v.copy() for k,v in zip(d['keys'],d['values'])}

class DQN:
    def __init__(self,seed):
        torch.manual_seed(seed);self.rng=np.random.default_rng(seed+177)
        self.net=nn.Sequential(nn.Linear(36,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,2))
        import copy
        self.target=copy.deepcopy(self.net);self.target.requires_grad_(False)
        self.opt=torch.optim.Adam(self.net.parameters(),lr=HYPER['dqn_lr'])
        cap=HYPER['dqn_replay'];self.o=np.zeros((cap,36),np.float32);self.n=self.o.copy()
        self.a=np.zeros(cap,np.int64);self.r=np.zeros(cap,np.float32);self.m=np.zeros((cap,2),bool)
        self.total=self.updates=0
    def predict(self,o,m):
        with torch.no_grad():return self.net(torch.as_tensor(o,dtype=torch.float32)).numpy()
    def learn(self,o,m,a,r,n,nm,t):
        for j in range(len(a)):
            i=self.total%len(self.a);self.o[i]=o[j];self.n[i]=n[j];self.a[i]=a[j];self.r[i]=r[j];self.m[i]=nm[j];self.total+=1
        if self.total<HYPER['dqn_warmup'] or t%4: return None
        ix=self.rng.choice(min(self.total,len(self.a)),size=64,replace=False)
        pred=self.net(torch.from_numpy(self.o[ix])).gather(1,torch.from_numpy(self.a[ix,None])).squeeze(1)
        with torch.no_grad():
            nxt=self.target(torch.from_numpy(self.n[ix])).masked_fill(~torch.from_numpy(self.m[ix]),-torch.inf).max(1).values
            target=torch.from_numpy(self.r[ix])+GAMMA*nxt
        loss=nn.functional.smooth_l1_loss(pred,target);self.opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.net.parameters(),10.);self.opt.step();self.updates+=1
        if self.updates%250==0:self.target.load_state_dict(self.net.state_dict())
        return float(loss.item())
    def save(self,p): torch.save(self.net.state_dict(),p)
    def load(self,p): self.net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));self.net.eval()

def make(method,seed):return Tabular() if method==METHODS[0] else DQN(seed)
def choose(values,m,rng=None,eps=0.):
    need(values.shape==m.shape and m.shape==(3,2) and m.any(1).all() and np.isfinite(values).all(),'Invalid values/mask')
    a=np.where(m,values,-np.inf).argmax(1)
    if rng is not None:
        for i in range(3):
            valid=np.flatnonzero(m[i]); best=valid[values[i,valid]==values[i,valid].max()]
            a[i]=rng.choice(valid if rng.random()<eps else best)
    need(m[np.arange(3),a].all(),'Masked action selected');return a

def self_test():
    torch.set_num_threads(1)
    rng=np.random.default_rng(42); o=np.zeros((3,36),np.float32);o[:,5:10]=1;o[:,10]=1;o[:,15:18]=np.eye(3)
    m=np.array([[1,0],[0,1],[1,1]],bool); n=o.copy();nm=m.copy();r=np.array([-1.,-.5,-.1],np.float32)
    for method in METHODS:
        model=make(method,11)
        for t in range(1,401):
            a=choose(model.predict(o,m),m,rng,.3); model.learn(o,m,a,r,n,nm,t)
        need(model.updates>0,'No updates')
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/('model.npz' if method==METHODS[0] else 'model.pt');model.save(p);new=make(method,11);new.load(p)
            np.testing.assert_allclose(new.predict(o,m),model.predict(o,m))
    assert np.array_equal(choose(np.array([[0,99],[99,0],[1,0]]),m),[0,1,0])
    # Bellman target excludes invalid next action, even when it is highest.
    tab=Tabular();tab.q[key(o[0],m[0])]=np.array([2.,999.],np.float32)
    tab.learn(o,m,np.array([0,1,0]),np.array([1.,0.,0.]),n,nm,1)
    np.testing.assert_allclose(tab.q[key(o[0],m[0])][0],2+.1*(1+.99*2-2),rtol=1e-6)
    print('PASS: offline masked selection, tabular Bellman update, DQN updates, checkpoint roundtrip; NO SUMO')

def plan_data():
    import v2_maskable_experiment as orig
    import v2_external_test_freeze as ext
    old=read(ext.FROZEN); oldsha=sha(ext.FROZEN)
    need(oldsha=='af4ddfc610708369dd1b82b4a59ee4dc5fcb2fc4cce69f704446f622cde22dea','Unexpected original evaluation plan hash')
    routes=orig.train_routes(); original=read(PREF/'v2_formal_training_plan_FROZEN_v1.json')
    need(sha(orig.MANIFEST)==original['inputs_integrity']['demand_manifest_sha256'],'Original demand manifest changed')
    need(all(r.digest==original['inputs_integrity']['train_and_internal_dev_demands_sha256'][str(r.seed)]['sha256'] for r in routes),'Original training route changed')
    need(sha(PREF/'v2_formal_training_plan_FROZEN_v1.json')=='8290e8126bb80625460c0904666526159a9d74ddc1cb8b451d25843e99b1241b','Original training plan changed')
    from multi_tls_parallel_env import NETWORK, ADDITIONAL, PRESSURE_MOVEMENT_CSV
    for name,digest in original['inputs_integrity']['source_sha256'].items():
        need(sha(ROOT/'tests'/name)==digest,'Original source drift: '+name)
    for name,digest in old['provenance']['dependency_source_sha256'].items():
        need(sha(ROOT/'tests'/name)==digest,'Original evaluation source drift: '+name)
    need(sha(PRESSURE_MOVEMENT_CSV)==original['inputs_integrity']['movement_topology']['sha256'],'Movement topology drift')
    import importlib.metadata as md
    import sumolib
    version=subprocess.check_output([sumolib.checkBinary('sumo'),'--version'],text=True,errors='replace')
    return {'status':'SUPPLEMENTARY_POSTHOC_NOT_INDEPENDENT_CONFIRMATION','methods':list(METHODS),'seeds':list(SEEDS),'test_demands':list(DEMANDS),'reference':'PPO-QN (retrospectively chosen)','neighbor_obs':True,'beta':0.,'agent_transitions':STEPS,'training_episode_seconds':3600,'evaluation_seconds':4200,'sumo_evaluation_seed':2028,'hyperparameters':HYPER,'source_sha':sha(__file__),'original_test_plan_sha':oldsha,'network_sha':sha(NETWORK),'additional_sha':sha(ADDITIONAL),'movement_sha':sha(PRESSURE_MOVEMENT_CSV),'train_routes':{str(r.seed):r.digest for r in routes},'runtime':{'python':sys.version,'sumo':version,'packages':{p:md.version(p) for p in ('numpy','torch','gymnasium','pettingzoo','traci','stable-baselines3','sb3-contrib')}}}

def verify():
    p=OUT/'plan.json';need(p.is_file(),'Run --freeze first'); need(read(p)==plan_data(),'Plan/runtime/source changed; STOP');return sha(p)
def model_dir(method,seed): return OUT/'models'/f'{method}_seed{seed}'
def model_path(method,seed):return model_dir(method,seed)/('model.npz' if method==METHODS[0] else 'model.pt')
def check_model(method,seed,plan):
    d=model_dir(method,seed); p=model_path(method,seed)
    if not d.exists(): return False
    m=read(d/'metadata.json');need(m['plan_sha']==plan and m['model_sha']==sha(p) and m['steps']==STEPS and m['log_sha']==sha(d/'training.csv') and m['method']==method and m['seed']==seed and m['completed_episodes']==26,'Incomplete or changed model: '+str(d))
    events=m['route_events'];need(len(events)==27 and {x['demand_seed'] for x in events}==set(range(51001,51007)) and all(x['episode']==i and x['sumo_seed']==seed*100000+i+1 for i,x in enumerate(events)),'Training schedule drift');return True

def env_make(route,horizon,trip=None):
    from v2_downstream_env import MoscowTLSDownstreamV2Env
    return MoscowTLSDownstreamV2Env(route_file=route,tripinfo_output=trip,episode_seconds=horizon,decision_interval=5,demand_scale=4.,min_green=10,max_green=30,pressure_beta=0.,include_neighbor_obs=True,enforce_action_masks=True)
def batch(obs):
    a=np.stack([obs[x] for x in AGENTS]).astype(np.float32);need(a.shape==(3,36) and np.isfinite(a).all(),'Invalid observation');return a
def masks(env):return np.stack([env.action_masks(a) for a in AGENTS]).astype(bool)
def next_masks(env):
    # V2 empties agents at time-limit; recover legal next masks from actual tracker,
    # allowing time-limit bootstrapping (no true terminal in this environment).
    from action_mask_rules import mask_for_phase
    import traci
    now=traci.simulation.getTime()
    return np.stack([mask_for_phase(env.tracker[a]['phase'],None if env.tracker[a]['green_since'] is None else now-env.tracker[a]['green_since'],10,30,5) for a in AGENTS])
def step(env,actions):
    o,r,term,trunc,info=env.step(dict(zip(AGENTS,map(int,actions))))
    need(not any(term.values()) and len(set(trunc.values()))==1,'Unexpected terminal')
    need(all(info[a]['rejected_switches']==0 and 'forced_max_green' not in info[a]['outcomes'][1:] for a in AGENTS),'Constraint violation')
    rew=np.array([r[a] for a in AGENTS],np.float32);need(np.isfinite(rew).all(),'Invalid rewards');return batch(o),rew,all(trunc.values()),info

def train(method,seed,plan,smoke=False):
    import v2_maskable_experiment as orig
    torch.set_num_threads(1);rng=np.random.default_rng(seed);model=make(method,seed)
    routes=orig.train_routes();schedule=orig.RouteSchedule(routes,seed)
    d=model_dir(method,seed);need(smoke or not d.exists(),'Refusing overwrite: '+str(d))
    if not smoke:d.mkdir(parents=True)
    start=time.perf_counter();records=[];events=[];trans=0;ep=0;total_ticks=20 if smoke else STEPS//3
    env=env_make(routes[0].path,3600)
    def reset():
        episode,route,ss=schedule.next();env.route_file=route.path;obs,_=env.reset(seed=ss);events.append({'episode':episode,'demand_seed':route.seed,'sumo_seed':ss,'route_sha':route.digest});return batch(obs),masks(env)
    try:
        o,m=reset();rr=[];losses=[];cnt=Counter();q=[]
        for t in range(1,total_ticks+1):
            eps=max(.05,1.-.95*trans/23040);a=choose(model.predict(o,m),m,rng,eps)
            n,r,done,info=step(env,a);nm=next_masks(env) if done else masks(env)
            loss=model.learn(o,m,a,r,n,nm,t);trans+=3;rr.extend(map(float,r));q.extend(info[x]['mean_queue_component'] for x in AGENTS)
            cnt.update(info[AGENTS[0]]['traffic_counts']);
            if loss is not None:losses.append(loss)
            if done or t==total_ticks:
                records.append({'episode':ep,'complete_episode':int(done),'agent_transitions':trans,'mean_step_reward':mean(rr),'mean_normalized_queue':mean(q),'teleports':cnt['teleports'],'arrived':cnt['arrived'],'epsilon':eps,'mean_td_loss':mean(losses) if losses else None,'elapsed_seconds':time.perf_counter()-start})
                print(method,seed,'steps',trans,'reward',round(mean(rr),5),'teleports',cnt['teleports'],flush=True)
                ep+=int(done);rr=[];losses=[];cnt=Counter();q=[]
                if done and t<total_ticks:o,m=reset();continue
            o,m=n,nm
    finally:env.close()
    if smoke:print('PASS: real SUMO smoke',method,trans,'agent transitions (NOT research result)');return
    need(trans==STEPS and ep==26 and len(events)==27,'Training budget/schedule mismatch')
    model.save(model_path(method,seed));csvwrite(d/'training.csv',records)
    write(d/'metadata.json',{'method':method,'seed':seed,'plan_sha':plan,'steps':trans,'completed_episodes':ep,'route_events':events,'updates':model.updates,'training_seconds':time.perf_counter()-start,'model_sha':sha(model_path(method,seed)),'log_sha':sha(d/'training.csv'),'table_states':len(model.q) if method==METHODS[0] else None,'dqn_parameters':sum(p.numel() for p in model.net.parameters()) if method==METHODS[1] else None})
    print('PASS: trained',method,seed,flush=True)

def test_routes():
    import v2_external_test_grid as ext
    import v2_external_test_freeze as lock
    return ext.verified_test_routes(read(lock.FROZEN))
def eval_path(method,seed,demand):return OUT/'evaluation'/f'{method}_seed{seed}_test{demand}'
def evaluate(method,seed,demand,route,plan):
    import traci
    import v2_external_test_grid as ext
    torch.set_num_threads(1);d=eval_path(method,seed,demand);need(not d.exists(),'Refusing overwrite '+str(d));d.mkdir(parents=True)
    model=make(method,seed);model.load(model_path(method,seed));trip=d/'tripinfo.xml';env=env_make(route['path'],4200,trip)
    cnt=Counter();queue=[];infer=0.;arr3600=None
    try:
        obs,_=env.reset(seed=2028);o=batch(obs)
        for t in range(840):
            m=masks(env);start=time.perf_counter();a=choose(model.predict(o,m),m);infer+=time.perf_counter()-start
            o,_,done,info=step(env,a);cnt.update(info[AGENTS[0]]['traffic_counts']);queue.extend(info[x]['mean_queue_component'] for x in AGENTS)
            need(done==(t==839),'Wrong evaluation horizon')
            if t==719:arr3600=cnt['arrived']
        remaining=int(traci.simulation.getMinExpectedNumber())
    finally:env.close()
    counts={k:int(cnt[k]) for k in ('departed','arrived','teleports')}|{'remaining':remaining}
    metrics=ext.metrics(ext.parse_tripinfo(trip),route,counts)
    write(d/'result.json',{'method':method,'seed':seed,'demand':demand,'plan_sha':plan,'model_sha':sha(model_path(method,seed)),'route_sha':route['sha256'],'tripinfo_sha':sha(trip),'arrived_3600':arr3600,'mean_normalized_queue':mean(queue),'decision_ms_per_three_agents':1000*infer/840,**counts,**metrics})
    print('PASS:',method,seed,demand,counts,metrics['waiting_ranking_eligible'],flush=True)
def check_eval(method,seed,demand,route,plan):
    import v2_external_test_grid as ext
    d=eval_path(method,seed,demand)
    if not d.exists():return None
    r=read(d/'result.json');trip=d/'tripinfo.xml'
    need(r['plan_sha']==plan and r['model_sha']==sha(model_path(method,seed)) and r['tripinfo_sha']==sha(trip) and r['route_sha']==route['sha256'] and (r['method'],r['seed'],r['demand'])==(method,seed,demand),'Evaluation drift '+str(d))
    for k,v in ext.metrics(ext.parse_tripinfo(trip),route,{k:r[k] for k in ('departed','arrived','teleports','remaining')}).items():
        need(math.isclose(r[k],v,abs_tol=1e-7,rel_tol=0) if isinstance(v,float) else r[k]==v,'Metric drift '+k)
    return r

def summary(plan,routes,rows):
    import v2_external_test_grid as ext
    import v2_external_test_freeze as lock
    old=read(lock.FROZEN);oldsha=sha(lock.FROZEN)
    # Reuse original audit path: validates frozen metadata, tripinfo and checkpoint hashes.
    import v2_formal_train_grid as trained
    for case in old['expected_runs']:
        if case['variant']!='PPO-QN':continue
        modelsha=old['provenance']['model_checkpoint_sha256'][case['job_id']]
        job=next(j for j in lock.f24.jobs() if j['job_id']==case['job_id']);need(sha(trained.job_paths(job)[1])==modelsha,'Original PPO checkpoint changed')
        obj=ext.inspect(case,routes[case['test_demand_seed']],modelsha,oldsha);need(obj is not None,'Missing original PPO result')
        rows.append({'method':'PPO-QN','seed':case['training_seed'],'demand':case['test_demand_seed'],**obj})
    methods=(*METHODS,'PPO-QN');need(len(rows)==75,'Incomplete comparison')
    lb='cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s'; el='waiting_ranking_eligible'
    paired={(s,d):[next(r for r in rows if (r['method'],r['seed'],r['demand'])==(m,s,d)) for m in methods] for s in SEEDS for d in DEMANDS}
    good=[k for k,rs in paired.items() if all(r[el] for r in rs)]
    result=[];profiles=[]
    for m in methods:
        a=[r for r in rows if r['method']==m]; c=[paired[k][methods.index(m)] for k in good]
        result.append({'method':m,'runs':len(a),'eligible':sum(r[el] for r in a),'teleports_total':sum(r['teleports'] for r in a),'unfinished_total':sum(r['all_demand_unfinished'] for r in a),'cohort_completion_pct':100*mean(r['cohort_completed']/1200 for r in a),'lower_bound_mean_s':mean(r[lb] for r in a),'lower_bound_sd_s':stdev(r[lb] for r in a),'common_eligible_blocks':len(good),'waiting_common_s':mean(r['cohort_waiting_s_IF_ELIGIBLE'] for r in c) if c else None,'travel_common_s':mean(r['cohort_travel_s_IF_ELIGIBLE'] for r in c) if c else None,'timeloss_common_s':mean(r['cohort_timeloss_s_IF_ELIGIBLE'] for r in c) if c else None})
        for d in DEMANDS:
            b=[r for r in a if r['demand']==d];profiles.append({'method':m,'demand':d,'mean_lower_bound_s':mean(r[lb] for r in b),'eligible':sum(r[el] for r in b),'teleports':sum(r['teleports'] for r in b)})
    write(OUT/'comparison.json',{'status':'POSTHOC_DESCRIPTIVE','plan_sha':plan,'common_eligible_blocks':[list(k) for k in good],'methods':result,'demand_profiles':profiles,'all_runs':rows,'limitations':['Five demand seeds; repeated models not independent.','PPO-QN chosen after original test; comparison retrospective.','Tabular Q-learning has compressed state; DQN continuous features.','Fixed hyperparameters not optimized; equal interaction budget, not equal compute.','Waiting/travel/time-loss common-block results conditional, no global ranking unless all eligible.']})
    csvwrite(OUT/'comparison.csv',result);csvwrite(OUT/'demand_profiles.csv',profiles)
    print(json.dumps(result,indent=2));print('PASS: 75-run descriptive comparison')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Optional plots skipped: matplotlib unavailable');return
    plt.rcParams.update({'font.size':12,'axes.labelweight':'bold','axes.titleweight':'bold'})
    fig,ax=plt.subplots(figsize=(7.4,4.4))
    for i,m in enumerate(methods):
        vals=[x['mean_lower_bound_s'] for x in profiles if x['method']==m]
        ax.scatter([i]*len(vals),vals,alpha=.7,label='Среднее по реализации спроса' if i==0 else None)
        ax.scatter(i,result[i]['lower_bound_mean_s'],marker='D',s=75,color='black',label='Общее среднее' if i==0 else None)
    ax.set_xticks(range(len(methods)),methods);ax.set_ylabel('Нижняя граница времени до прибытия, с');ax.legend(fontsize=10);ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(OUT/'comparison_lower_bound_RU.png',dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,4.4))
    bars=ax.bar(list(methods),[x['teleports_total']/x['runs'] for x in result]);ax.bar_label(bars,fmt='%.2f');ax.set_ylabel('Телепортации на запуск');ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(OUT/'comparison_teleports_RU.png',dpi=300);plt.close(fig)
    print('PASS: two descriptive plots (not confidence intervals)')

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    for f in ('self-test','smoke','freeze','audit','train-next','train-all','test-next','test-all','summary'):g.add_argument('--'+f,action='store_true')
    a=p.parse_args()
    if a.self_test:self_test();return
    if a.smoke:
        for m in METHODS:train(m,11,None,True)
        return
    if a.freeze:write(OUT/'plan.json',plan_data());print('PASS: supplemental plan frozen (no test XML opened)');return
    plan=verify();jobs=[(m,s) for m in METHODS for s in SEEDS]; missing=[(m,s) for m,s in jobs if not check_model(m,s,plan)]
    print('Training complete:',10-len(missing),'/10')
    if a.train_next or a.train_all:
        for m,s in (missing[:1] if a.train_next else missing):train(m,s,plan)
        return
    if missing:
        if a.audit:return
        raise RuntimeError('Complete all 10 models before test access')
    routes=test_routes();complete=[];pending=[]
    for m,s in jobs:
        for d in DEMANDS:
            r=check_eval(m,s,d,routes[d],plan)
            if r is None:pending.append((m,s,d))
            else:complete.append(r)
    print('Evaluation complete:',len(complete),'/50')
    if a.test_next or a.test_all:
        for m,s,d in (pending[:1] if a.test_next else pending):evaluate(m,s,d,routes[d],plan)
    if a.summary:
        need(not pending,'Complete all 50 evaluations before summary');summary(plan,routes,complete)

if __name__=='__main__':main()
