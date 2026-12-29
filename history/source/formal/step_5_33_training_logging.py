"""Supplementary training diagnostics, separate from frozen V2 and step 5.34.
Only PPO-QN is retrained. Q-learning/DQN episode logs are reused read-only.
Checkpoint evaluation uses development demands 51007/51008, never 730xx.
"""
from __future__ import annotations
import argparse, csv, json, math, sys, tempfile, time, hashlib
from pathlib import Path
from statistics import mean, stdev
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'04_Experiments'/'multi_agent_design'
OUT=BASE/'v2_training_logging_SUPPLEMENTARY_POSTHOC_v1'
SEEDS=(11,22,33,44,55); DEMANDS=(51007,51008); AGENTS=('A2','A3','A4')
STEPS=57600; ROLLOUT=768; TICKS_EP=720
CHECKPOINTS=tuple(i*ROLLOUT for i in (0,15,30,45,60,75))
METHODS=('Q-learning-QN','DQN-QN','PPO-QN')
LB='cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s'
LOSS_KEYS=('policy_gradient_loss','value_loss','entropy_loss','approx_kl','clip_fraction','explained_variance')

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):
    with Path(p).open('x',encoding='utf-8') as f: json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)
def csvwrite(p,rows):
    need(bool(rows),'Empty CSV')
    with Path(p).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def csvread(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def close_num(a,b): return math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-6)
def finite(x): return math.isfinite(float(x))
def staging(label):
    d=OUT/'staging';d.mkdir(parents=True,exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=label+'_',dir=d))
def publish(d,target):
    target.parent.mkdir(parents=True,exist_ok=True); need(not target.exists(),'Refusing overwrite: '+str(target));d.rename(target)
def model_dir(seed):return OUT/'models'/f'PPO-QN_seed{seed}'
def eval_dir(seed,steps,demand):return OUT/'evaluation'/f'PPO-QN_seed{seed}_steps{steps:05d}_dev{demand}'
def ckpt(d,steps):return d/f'checkpoint_{steps:05d}.zip'

class EpisodeAccumulator:
    def __init__(self):self.rows=[];self.ticks=0;self.episode=0;self.clear()
    def clear(self):self.r=0.;self.q=0.;self.n=0;self.c=Counter()
    def add(self,rewards,queues,traffic):
        need(len(rewards)==len(queues)==3 and all(finite(x) for x in (*rewards,*queues)),'Invalid reward/queue')
        self.r+=sum(map(float,rewards));self.q+=sum(map(float,queues));self.n+=3;self.ticks+=1
        self.c.update({k:int(traffic[k]) for k in ('teleports','arrived')})
    def flush(self,complete,elapsed):
        need(self.n>0 and (self.n==2160 if complete else self.n<2160),'Episode length mismatch')
        self.rows.append({'episode':self.episode,'complete_episode':int(complete),'agent_transitions':self.ticks*3,'mean_step_reward':self.r/self.n,'mean_normalized_queue':self.q/self.n,'teleports':self.c['teleports'],'arrived':self.c['arrived'],'elapsed_seconds':elapsed})
        self.episode+=int(complete);self.clear()

def validate_episodes(rows):
    need(len(rows)==27,'Expected 26 complete episodes + partial')
    for i,r in enumerate(rows):
        need(int(r['episode'])==i and int(r['complete_episode'])==int(i<26) and int(r['agent_transitions'])==min((i+1)*2160,STEPS),'Episode index/budget mismatch')
        need(all(finite(r[k]) for k in ('mean_step_reward','mean_normalized_queue','elapsed_seconds')),'Nonfinite episode metrics')
        need(close_num(float(r['mean_step_reward']),-float(r['mean_normalized_queue'])),'QN reward must equal negative normalized queue')
        need(int(r['teleports'])>=0 and 0<=int(r['arrived'])<=1312 and float(r['elapsed_seconds'])>=0,'Invalid episode counters')
    need(all(float(b['elapsed_seconds'])>=float(a['elapsed_seconds']) for a,b in zip(rows,rows[1:])),'Non-monotonic elapsed time')
    return rows

def plan_data():
    import v2_formal_freeze as f
    import step_5_34_rl_baselines as old
    import v2_formal_development_grid as dev
    plan,digest=f.verify_plan()
    need(digest=='8290e8126bb80625460c0904666526159a9d74ddc1cb8b451d25843e99b1241b','Unexpected frozen V2 training plan')
    # verify() checks 5.34 source/runtime, training inputs and network; no held-out XML access.
    old_sha=old.verify()
    oldplan=read(old.OUT/'plan.json')
    logs={}
    for m in old.METHODS:
        for s in SEEDS:
            need(old.check_model(m,s,old_sha),'Missing 5.34 model')
            d=old.model_dir(m,s); rows=validate_episodes(csvread(d/'training.csv'))
            logs[f'{m}_seed{s}']={'training_sha':sha(d/'training.csv'),'metadata_sha':sha(d/'metadata.json')}
    routes=dev.verify_routes(plan)
    return {'status':'SUPPLEMENTARY_POSTHOC_TRAINING_DIAGNOSTICS','source_sha':sha(__file__),'original_training_plan_sha':digest,'step_5_34_plan_sha':old_sha,'original_rl_logs':logs,'seeds':list(SEEDS),'dev_routes':{str(k):v['sha256'] for k,v in routes.items()},'runtime':oldplan['runtime'],'network_sha':oldplan['network_sha'],'additional_sha':oldplan['additional_sha'],'steps':STEPS,'checkpoints':list(CHECKPOINTS),'policy':'PPO-QN','training_config':{'lr':.0003,'n_steps':256,'batch_size':64,'n_epochs':10,'gamma':.99,'gae_lambda':.95,'clip_range':.2,'net_arch':[64,64],'activation':'Tanh','cpu_threads':1},'eval_sumo_seed':2028,'eval_horizon':4200,'limitations':['PPO reruns, not historical V2 trajectories.','PPO-QN selected retrospectively.','Development routes were used in V1 history; not independent external validation.','Only PPO has periodic greedy evaluation; training curves include exploration, not directly comparable convergence rates.','No held-out route XML opened; no model selection.']}
def verify():
    p=OUT/'plan.json';need(p.is_file(),'Run --freeze first');need(read(p)==plan_data(),'Plan/runtime/source/log drift; STOP');return sha(p)

def train(seed,plan_sha,smoke=False):
    import numpy as np
    import torch
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
    from stable_baselines3.common.callbacks import BaseCallback
    from shared_masked_vec_env import SharedMaskedSUMOVecEnv
    import v2_maskable_experiment as orig
    torch.set_num_threads(1)
    routes=orig.train_routes();budget=ROLLOUT if smoke else STEPS
    need(smoke or not model_dir(seed).exists(),'Existing model')
    # Smoke lives outside research output. Completed research jobs publish only after validation.
    tmp=tempfile.TemporaryDirectory() if smoke else None
    d=Path(tmp.name) if smoke else staging(f'train_seed{seed}')
    print('WORK:',d,flush=True)
    start=time.perf_counter();acc=EpisodeAccumulator();loss_rows=[];ckhash={}
    class Cycling(orig.CyclingVecEnvMixin,SharedMaskedSUMOVecEnv):
        def __init__(self,env,schedule):super().__init__(env);self.setup(schedule)
    env=Cycling(orig._make_env('PPO-QN',routes[0].path,3600),orig.RouteSchedule(routes,seed))
    class Audit(BaseCallback):
        def __init__(self):super().__init__();self.checked=0
        def _on_step(self):
            m=np.asarray(self.locals['action_masks'],bool);a=np.asarray(self.locals['actions']).reshape(-1).astype(int);infos=self.locals['infos'];done=np.asarray(self.locals['dones'],bool)
            need(m.shape==(3,2) and np.array_equal(m,self.training_env.last_step_masks) and m[np.arange(3),a].all(),'Mask violation')
            need(all(i['rejected_switches']==0 and 'forced_max_green' not in i['outcomes'][1:] for i in infos),'Phase rule violation')
            need(not done.any() or done.all(),'Asynchronous done')
            # Callback runs before SB3 timeout value bootstrapping modifies rewards.
            acc.add(np.asarray(self.locals['rewards']).copy(),[i['mean_queue_component'] for i in infos],infos[0]['traffic_counts']);self.checked+=3
            if done.all():
                acc.flush(True,time.perf_counter()-start)
                print('EP',seed,acc.rows[-1],flush=True)
            return True
    class LoggedPPO(MaskablePPO):
        def train(self):
            super().train()
            row={'agent_transitions':int(self.num_timesteps),'optimizer_epochs':int(self._n_updates),'elapsed_seconds':time.perf_counter()-start}
            for k in LOSS_KEYS:
                x=self.logger.name_to_value.get('train/'+k)
                row[k]=float(x) if x is not None and finite(x) else None
            need(all(row[k] is not None for k in ('policy_gradient_loss','value_loss','entropy_loss','approx_kl','clip_fraction')),'Missing SB3 train logs')
            loss_rows.append(row)
            if self.num_timesteps in CHECKPOINTS or smoke:
                self.save(str(ckpt(d,self.num_timesteps)));ckhash[str(self.num_timesteps)]=sha(ckpt(d,self.num_timesteps))
                print('CHECKPOINT',seed,self.num_timesteps,flush=True)
    try:
        model=LoggedPPO('MlpPolicy',env,learning_rate=3e-4,n_steps=256,batch_size=64,n_epochs=10,gamma=.99,gae_lambda=.95,clip_range=.2,seed=seed,device='cpu',verbose=0,policy_kwargs={'net_arch':{'pi':[64,64],'vf':[64,64]},'activation_fn':torch.nn.Tanh})
        need(sum(p.numel() for p in model.policy.parameters())==13251 and env.observation_space.shape==(36,),'Policy architecture mismatch')
        model.save(str(ckpt(d,0)));ckhash['0']=sha(ckpt(d,0));audit=Audit()
        model.learn(total_timesteps=budget,callback=audit,use_masking=True)
        if acc.n:acc.flush(False,time.perf_counter()-start)
        need(audit.checked==budget and model.num_timesteps==budget and env.mask_checks>=budget and isinstance(model.rollout_buffer,MaskableRolloutBuffer),'Incomplete training audit')
        need(len(loss_rows)==budget//ROLLOUT and model._n_updates==10*budget//ROLLOUT,'Update budget mismatch')
        events=list(env.events)
    finally:env.close()
    if smoke:
        # Roundtrip the post-update checkpoint and run short masked inference on TRAIN only.
        from step_5_34_rl_baselines import env_make,batch,masks,step
        check=MaskablePPO.load(str(ckpt(d,budget)),device='cpu');e=env_make(routes[0].path,100)
        try:
            o,_=e.reset(seed=2028);o=batch(o)
            for t in range(20):
                m=masks(e);a,_=check.predict(o,action_masks=m,deterministic=True);need(m[np.arange(3),np.asarray(a,int)].all(),'Smoke mask violation');o,_,done,_=step(e,a);need(done==(t==19),'Smoke horizon mismatch')
        finally:e.close()
        tmp.cleanup();print('PASS: real SUMO smoke: PPO update/log/checkpoint/inference (not research data)');return
    validate_episodes(acc.rows)
    need(len(events)==27 and set(ckhash)==set(map(str,CHECKPOINTS)),'Schedule/checkpoint coverage mismatch')
    csvwrite(d/'training.csv',acc.rows);csvwrite(d/'ppo_updates.csv',loss_rows)
    write(d/'metadata.json',{'status':'PPO_QN_RETRAIN_LOGGED_POSTHOC','seed':seed,'plan_sha':plan_sha,'steps':budget,'route_events':events,'completed_episodes':26,'training_seconds_including_logging':time.perf_counter()-start,'training_sha':sha(d/'training.csv'),'updates_sha':sha(d/'ppo_updates.csv'),'checkpoints':ckhash})
    check_model(seed,plan_sha,d);publish(d,model_dir(seed));print('PASS: trained PPO-QN',seed,flush=True)

def check_model(seed,plan_sha,d=None):
    d=model_dir(seed) if d is None else d
    if not d.exists():return False
    m=read(d/'metadata.json');need(m['plan_sha']==plan_sha and m['seed']==seed and m['steps']==STEPS and m['completed_episodes']==26,'Model metadata drift')
    need(m['training_sha']==sha(d/'training.csv') and m['updates_sha']==sha(d/'ppo_updates.csv'),'Log hash drift')
    validate_episodes(csvread(d/'training.csv'))
    rows=csvread(d/'ppo_updates.csv');need(len(rows)==75,'PPO update logs incomplete')
    for i,r in enumerate(rows,1):need(int(r['agent_transitions'])==i*ROLLOUT and int(r['optimizer_epochs'])==i*10 and all(finite(r[k]) for k in LOSS_KEYS[:-1]),'Invalid PPO update record')
    need(set(m['checkpoints'])==set(map(str,CHECKPOINTS)) and all(sha(ckpt(d,int(s)))==h for s,h in m['checkpoints'].items()),'Checkpoint hash drift')
    events=m['route_events'];need(len(events)==27 and {int(e['demand_seed']) for e in events}==set(range(51001,51007)) and all(e['episode']==i and e['sumo_seed']==seed*100000+i+1 for i,e in enumerate(events)),'Schedule drift')
    return True

def dev_routes():
    import v2_formal_freeze as f
    import v2_formal_development_grid as dev
    plan,_=f.verify_plan();return dev.verify_routes(plan)
def evaluate(seed,steps,demand,route,plan_sha):
    import numpy as np
    import torch, traci
    from sb3_contrib import MaskablePPO
    from step_5_34_rl_baselines import env_make,batch,masks,step
    import v2_formal_development_grid as dev
    torch.set_num_threads(1);p=ckpt(model_dir(seed),steps);target=eval_dir(seed,steps,demand)
    need(not target.exists(),'Refusing overwrite');d=staging(f'eval_{seed}_{steps}_{demand}');print('WORK:',d,flush=True)
    model=MaskablePPO.load(str(p),device='cpu');trip=d/'tripinfo.xml';env=env_make(route['path'],4200,trip)
    c=Counter();q=[];reward=[];infer=0.;arr3600=None
    try:
        obs,_=env.reset(seed=2028);o=batch(obs)
        for t in range(840):
            m=masks(env);start=time.perf_counter();a,_=model.predict(o,action_masks=m,deterministic=True);infer+=time.perf_counter()-start
            a=np.asarray(a,int).reshape(-1);need(a.shape==(3,) and m[np.arange(3),a].all(),'Mask violation')
            o,r,done,info=step(env,a);c.update(info[AGENTS[0]]['traffic_counts']);q.extend(info[x]['mean_queue_component'] for x in AGENTS);reward.extend(map(float,r))
            need(done==(t==839),'Evaluation horizon mismatch')
            if t==719:arr3600=c['arrived']
        remaining=int(traci.simulation.getMinExpectedNumber())
    finally:env.close()
    counts={k:int(c[k]) for k in ('departed','arrived','teleports')}|{'remaining':remaining}
    metrics=dev.metrics(dev.parse_tripinfo(trip),route,counts)
    write(d/'result.json',{'seed':seed,'steps':steps,'demand':demand,'plan_sha':plan_sha,'checkpoint_sha':sha(p),'route_sha':route['sha256'],'tripinfo_sha':sha(trip),'mean_normalized_queue':mean(q),'mean_step_reward':mean(reward),'arrived_3600':arr3600,'decision_ms_per_three_agents':1000*infer/840,**counts,**metrics})
    check_eval(seed,steps,demand,route,plan_sha,d);publish(d,target);print('PASS: dev evaluation',seed,steps,demand,counts,flush=True)
def check_eval(seed,steps,demand,route,plan_sha,d=None):
    import v2_formal_development_grid as dev
    d=eval_dir(seed,steps,demand) if d is None else d
    if not d.exists():return None
    r=read(d/'result.json');trip=d/'tripinfo.xml'
    need((r['seed'],r['steps'],r['demand'])==(seed,steps,demand) and r['plan_sha']==plan_sha and r['checkpoint_sha']==sha(ckpt(model_dir(seed),steps)) and r['route_sha']==route['sha256'] and r['tripinfo_sha']==sha(trip),'Evaluation drift')
    for k,v in dev.metrics(dev.parse_tripinfo(trip),route,{k:r[k] for k in ('departed','arrived','teleports','remaining')}).items():need(close_num(r[k],v) if isinstance(v,float) else r[k]==v,'Metric drift '+k)
    need(close_num(r['mean_step_reward'],-r['mean_normalized_queue']),'Reward/queue mismatch');return r

def training_rows():
    import step_5_34_rl_baselines as old
    rows=[]
    for m in METHODS:
        for s in SEEDS:
            d=model_dir(s) if m=='PPO-QN' else old.model_dir(m,s)
            for r in validate_episodes(csvread(d/'training.csv')):
                rows.append({'method':m,'seed':s,'episode':int(r['episode']),'complete_episode':int(r['complete_episode']),'agent_transitions':int(r['agent_transitions']),'mean_step_reward':float(r['mean_step_reward']),'mean_normalized_queue':float(r['mean_normalized_queue']),'teleports':int(r['teleports']),'arrived':int(r['arrived']),'elapsed_seconds':float(r['elapsed_seconds']),'mean_td_loss':float(r['mean_td_loss']) if r.get('mean_td_loss') else None})
    return rows

def aggregates(rows):
    out=[]
    for m in METHODS:
        for ep in range(26):
            a=[r for r in rows if r['method']==m and r['episode']==ep and r['complete_episode']==1];need(len(a)==5,'Missing complete episode')
            out.append({'method':m,'episode':ep+1,'agent_transitions':(ep+1)*2160,**{f'{k}_{stat}':func(r[k] for r in a) for k in ('mean_step_reward','mean_normalized_queue','teleports','arrived') for stat,func in (('mean',mean),('sd',stdev))}})
    return out

def summary(plan_sha,ev):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    d=staging('summary');rows=training_rows();agg=aggregates(rows)
    csvwrite(d/'training_all_episodes.csv',rows);csvwrite(d/'training_episode_summary.csv',agg);csvwrite(d/'ppo_checkpoint_evaluation.csv',ev)
    profile=[]
    for step_n in CHECKPOINTS:
        a=[r for r in ev if r['steps']==step_n];need(len(a)==10,'Missing development checkpoint evaluation')
        profile.append({'steps':step_n,'runs':10,'eligible':sum(r['waiting_ranking_eligible'] for r in a),'mean_lower_bound_s':mean(r[LB] for r in a),'sd_lower_bound_s':stdev(r[LB] for r in a),'teleports_total':sum(r['teleports'] for r in a),'unfinished_total':sum(r['all_demand_unfinished'] for r in a),'mean_normalized_queue':mean(r['mean_normalized_queue'] for r in a)})
    csvwrite(d/'ppo_checkpoint_summary.csv',profile)
    updates=[{'seed':s,**r} for s in SEEDS for r in csvread(model_dir(s)/'ppo_updates.csv')];csvwrite(d/'ppo_updates_all.csv',updates)
    plt.rcParams.update({'font.size':12,'axes.labelweight':'bold','axes.titleweight':'bold','font.family':'DejaVu Sans'})
    def save(fig,name):
        fig.tight_layout();fig.savefig(d/(name+'.png'),dpi=300);fig.savefig(d/(name+'.svg'));plt.close(fig)
    labels={'Q-learning-QN':'Q-learning','DQN-QN':'DQN','PPO-QN':'PPO-QN (повторное обучение)'}
    for key,label,name in [('mean_step_reward','Среднее вознаграждение','01_training_reward_RU'),('mean_normalized_queue','Средняя нормированная очередь','02_training_queue_RU')]:
        fig,ax=plt.subplots(figsize=(8,4.7))
        for m in METHODS:
            b=[r for r in agg if r['method']==m];x=np.array([r['agent_transitions'] for r in b]);y=np.array([r[key+'_mean'] for r in b]);sd=np.array([r[key+'_sd'] for r in b]);line=ax.plot(x,y,label=labels[m],lw=2)[0];ax.fill_between(x,y-sd,y+sd,color=line.get_color(),alpha=.12)
        ax.set(xlabel='Переходы агентов',ylabel=label);ax.grid(alpha=.22);ax.legend(fontsize=9);ax.text(.01,.01,'Среднее ± SD по 5 моделям; 26 полных эпизодов',transform=ax.transAxes,fontsize=9);save(fig,name)
    fig,ax=plt.subplots(figsize=(8,4.7))
    for s in SEEDS:
        y=[mean(r[LB] for r in ev if r['seed']==s and r['steps']==x) for x in CHECKPOINTS];ax.plot(CHECKPOINTS,y,color='0.7',lw=1,marker='o',ms=3)
    ax.plot(CHECKPOINTS,[p['mean_lower_bound_s'] for p in profile],marker='D',lw=2.3,label='Среднее по 5 моделям и 2 сценариям');ax.set(xlabel='Переходы агентов',ylabel='Нижняя граница времени до прибытия, с');ax.legend(fontsize=9);ax.grid(alpha=.25);save(fig,'03_ppo_development_performance_RU')
    fig,ax=plt.subplots(figsize=(8,4.7));ax.plot(CHECKPOINTS,[p['eligible'] for p in profile],marker='o',lw=2);ax.set(xlabel='Переходы агентов',ylabel='Допустимые запуски (из 10)',ylim=(-.25,10.5),yticks=range(0,11,2));ax.grid(alpha=.25);save(fig,'04_ppo_development_reliability_RU')
    fig,axes=plt.subplots(3,1,figsize=(8,8),sharex=True)
    for ax,k,label in zip(axes,('policy_gradient_loss','value_loss','entropy_loss'),('Потери политики','Потери функции ценности','Энтропийная составляющая')):
        for s in SEEDS:
            r=[x for x in updates if x['seed']==s];ax.plot([int(x['agent_transitions']) for x in r],[float(x[k]) for x in r],alpha=.35,lw=.8)
        x=sorted({int(r['agent_transitions']) for r in updates});ax.plot(x,[mean(float(r[k]) for r in updates if int(r['agent_transitions'])==t) for t in x],color='black',lw=1.6);ax.set_ylabel(label,fontsize=10);ax.grid(alpha=.2)
    axes[-1].set_xlabel('Переходы агентов');save(fig,'05_ppo_losses_RU')
    fig,ax=plt.subplots(figsize=(8,4.7))
    for seed in SEEDS:
        a=[r for r in rows if r['method']=='DQN-QN' and r['seed']==seed and r['complete_episode']==1 and r['mean_td_loss'] is not None];need(bool(a),'DQN TD loss missing');ax.plot([r['agent_transitions'] for r in a],[r['mean_td_loss'] for r in a],alpha=.65,label=str(seed))
    ax.set(xlabel='Переходы агентов',ylabel='Средние TD-потери DQN');ax.legend(title='Seed',fontsize=9);ax.grid(alpha=.22);save(fig,'06_dqn_td_loss_RU')
    # Runtime measurements not comparable as matched compute benchmark: old scripts differ in instrumentation.
    import step_5_34_rl_baselines as old
    timing=[]
    for m in METHODS:
        for s in SEEDS:
            p=model_dir(s)/'metadata.json' if m=='PPO-QN' else old.model_dir(m,s)/'metadata.json';meta=read(p);timing.append({'method':m,'seed':s,'training_seconds':meta.get('training_seconds_including_logging',meta.get('training_seconds')),'scope':'different instrumentation; descriptive only'})
    csvwrite(d/'training_runtime_descriptive.csv',timing)
    write(d/'summary.json',{'status':'POSTHOC_DESCRIPTIVE_NOT_CONVERGENCE_PROOF','plan_sha':plan_sha,'training_rows':len(rows),'complete_episodes_per_model':26,'development_runs':len(ev),'checkpoint_profiles':profile,'limitations':read(OUT/'plan.json')['limitations'],'plots_uncertainty':'SD across training seeds; not confidence intervals.','file_sha256':{p.name:sha(p) for p in d.iterdir() if p.is_file()}})
    publish(d,OUT/'summary');print(json.dumps(profile,indent=2));print('PASS: 15 learning histories, 60 development evaluations, descriptive plots')

def self_test():
    a=EpisodeAccumulator()
    for t in range(STEPS//3):
        a.add([-.1,-.2,-.3],[.1,.2,.3],{'teleports':0,'arrived':1 if t%2==0 else 0})
        if (t+1)%TICKS_EP==0:a.flush(True,t+1)
    a.flush(False,STEPS//3);validate_episodes(a.rows)
    need(CHECKPOINTS==(0,11520,23040,34560,46080,57600),'Checkpoint schedule')
    data=[{'method':m,'seed':s,**r} for m in METHODS for s in SEEDS for r in a.rows];g=aggregates(data)
    need(len(g)==78 and close_num(g[0]['mean_step_reward_mean'],-.2),'Aggregation failed')
    bad=[dict(x) for x in a.rows];bad[-1]['agent_transitions']=0
    try:validate_episodes(bad)
    except RuntimeError:pass
    else:raise AssertionError('Invalid record accepted')
    with tempfile.TemporaryDirectory() as t:
        p=Path(t)/'log.csv';csvwrite(p,a.rows);validate_episodes(csvread(p))
        src=Path(t)/'stage';src.mkdir();dst=Path(t)/'completed';publish(src,dst);need(dst.exists(),'Publish failure')
    print('PASS: episode accumulation, full/partial budgets, 5-seed aggregation, CSV validation and staged publication; NO SUMO/SB3')

def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for k in ('self-test','smoke','freeze','audit','train-next','train-all','eval-next','eval-all','summary'):g.add_argument('--'+k,action='store_true')
    a=p.parse_args()
    if a.self_test:self_test();return
    if a.smoke:plan_data();train(11,None,True);return
    if a.freeze:
        OUT.mkdir(parents=True,exist_ok=True);write(OUT/'plan.json',plan_data());print('PASS: supplementary logging plan frozen');return
    plan_sha=verify();pending=[s for s in SEEDS if not check_model(s,plan_sha)];print('Training complete:',5-len(pending),'/5')
    if a.train_next or a.train_all:
        for s in (pending[:1] if a.train_next else pending):train(s,plan_sha)
        return
    if pending:
        if a.audit:print('Evaluation pending full training');return
        raise RuntimeError('Complete five PPO reruns first')
    routes=dev_routes();ev=[];jobs=[]
    for s in SEEDS:
        for n in CHECKPOINTS:
            for d in DEMANDS:
                r=check_eval(s,n,d,routes[d],plan_sha)
                if r is None:jobs.append((s,n,d))
                else:ev.append(r)
    print('Evaluation complete:',len(ev),'/60')
    if a.eval_next or a.eval_all:
        for s,n,d in (jobs[:1] if a.eval_next else jobs):evaluate(s,n,d,routes[d],plan_sha)
    if a.summary:
        need(not jobs,'Complete all 60 development evaluations first');need(not (OUT/'summary').exists(),'Summary already exists; no overwrite');summary(plan_sha,ev)
    if a.audit and (OUT/'summary'/'summary.json').exists():
        d=OUT/'summary';r=read(d/'summary.json');need(r['plan_sha']==plan_sha and all(sha(d/k)==v for k,v in r['file_sha256'].items()),'Summary artifact hash mismatch');print('PASS: summary artifact hashes')
if __name__=='__main__':main()
