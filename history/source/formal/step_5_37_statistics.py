"""Fresh synthetic demand seeds; demand-level paired analysis conditional on trained models."""
from __future__ import annotations
import argparse, json, math, tempfile, time
from pathlib import Path
from statistics import mean, stdev
import xml.etree.ElementTree as ET
import step_5_36_scalability as e
import step_5_35_sensitivity as s
OUT=s.BASE/'v3_fresh_test_STATISTICS_v1'; DEMANDS=tuple(range(84001,84021)); SEEDS=s.SEEDS
METHODS3=('Q-learning-QN','DQN-QN','PPO-QN','FT','MP'); METHODS7=('PPO-Q','PPO-QN','FT','MP')
need=s.need;read=s.read;write=s.write;sha=s.sha;csvwrite=s.csvwrite
# fixed before inspecting any fresh result; negative differences favor first member
CONTRASTS=[('primary',(3,'PPO-QN'),(3,'MP')),('secondary',(3,'PPO-QN'),(3,'Q-learning-QN')),('secondary',(3,'PPO-QN'),(3,'DQN-QN')),('secondary',(3,'PPO-QN'),(3,'FT')),('secondary',(7,'PPO-QN'),(7,'PPO-Q')),('secondary',(7,'PPO-QN'),(7,'MP')),('secondary',(7,'PPO-QN'),(7,'FT')),('secondary',(7,'PPO-QN'),(3,'PPO-QN'))]
def cases():return [dict(footprint=n,method=m,seed=k,demand=d) for n,ms in ((3,METHODS3),(7,METHODS7)) for m in ms for k in ((0,) if m in ('FT','MP') else SEEDS) for d in DEMANDS]
def stage(label):
    p=OUT/'staging';p.mkdir(parents=True,exist_ok=True);return Path(tempfile.mkdtemp(prefix=label+'_',dir=p))
def model_path(c):
    m,k,n=c['method'],c['seed'],c['footprint']
    if m in ('FT','MP'):return None
    if n==7:return e.model_path(m,k)
    if m=='PPO-QN':return s.original_model(0.,k)
    import step_5_34_rl_baselines as old
    return old.model_path(m,k)
def references():
    import step_5_34_rl_baselines as old
    h=e.verify();oh=old.verify();models={}
    for m in e.VARIANTS:
        for k in SEEDS:need(e.check_model(m,k,h),'Missing expanded model')
    for m in old.METHODS:
        for k in SEEDS:need(old.check_model(m,k,oh),'Missing RL baseline model')
    for c in cases():
        if c['demand']!=DEMANDS[0]:continue
        p=model_path(c)
        if p:models[str(p.relative_to(s.ROOT)).replace('\\','/')]=sha(p)
    import generate_demand_splits as gen
    return {'scalability_plan_sha':h,'rl_plan_sha':oh,'template_sha':sha(gen.SOURCE),'models':models,'source_hashes':{n:sha(s.ROOT/'tests'/n) for n in ('step_5_37_statistics.py','step_5_36_scalability.py','step_5_35_sensitivity.py','step_5_34_rl_baselines.py','generate_demand_splits.py')},'fresh_demands':list(DEMANDS),'training_seeds':list(SEEDS),'cases':cases(),'contrasts':[{'role':r,'a':list(a),'b':list(b)} for r,a,b in CONTRASTS],'scale':4,'sumo_seed':2028,'horizon':4200,'primary_metric':s.LB,'bootstrap_replicates':20000,'bootstrap_seed':20261204,'test':'exact two-sided paired sign test (nonzero demand differences), Holm across eight planned contrasts','scope':'fresh independent RNG draws conditional on same empirical synthetic template distribution and fixed model ensemble; not field or city validation; no model/parameter selection after results'}
def generate(folder):
    import generate_demand_splits as gen
    folder.mkdir();attrs,defs,strata,n,_=gen.load_templates();need(n==328,'Template count');hashes={}
    for d in DEMANDS:
        root,_=gen.create_one('fresh',d,attrs,defs,strata);p=folder/f'fresh_{d}.rou.xml';ET.ElementTree(root).write(p,encoding='utf-8',xml_declaration=True);r=s.expand(p,4);hashes[str(d)]=r['sha256']
    need(len(set(hashes.values()))==len(DEMANDS),'Duplicate route files');return hashes

def freeze():
    need(not (OUT/'inputs').exists(),'Inputs already frozen; do not overwrite');d=stage('inputs');p=references();p['route_hashes']=generate(d/'routes');write(d/'plan.json',p);s.publish(d,OUT/'inputs');print('FROZEN',sha(OUT/'inputs'/'plan.json'))
def verify():
    p=OUT/'inputs'/'plan.json';need(p.is_file(),'Run --freeze first');x=read(p);hashes=x.pop('route_hashes');need(x==references(),'Frozen references changed');routes={d:s.expand(OUT/'inputs'/'routes'/f'fresh_{d}.rou.xml',4) for d in DEMANDS};need(hashes=={str(d):r['sha256'] for d,r in routes.items()},'Fresh route drift');return sha(p),routes

def sign_test(delta):
    pos=sum(v>1e-10 for v in delta);neg=sum(v< -1e-10 for v in delta);n=pos+neg
    return min(1.,2*sum(math.comb(n,k) for k in range(min(pos,neg)+1))/2**n) if n else 1.
def holm(ps):
    order=sorted(range(len(ps)),key=lambda i:ps[i]);out=[0.]*len(ps);last=0.
    for j,i in enumerate(order):last=max(last,min(1.,(len(ps)-j)*ps[i]));out[i]=last
    return out

def inference(rows):
    import numpy as np
    # One value per demand/controller, averaging the five fixed trained policies.
    index={}
    for n,ms in ((3,METHODS3),(7,METHODS7)):
        for m in ms:
            for d in DEMANDS:
                a=[r for r in rows if (r['footprint'],r['method'],r['demand'])==(n,m,d)];need(len(a)==(1 if m in ('FT','MP') else 5),'Incomplete demand block');index[(n,m,d)]=mean(r[s.LB] for r in a)
    profiles=[{'footprint':n,'method':m,'demand':d,'lower_bound_mean_s':v} for (n,m,d),v in index.items()];out=[];paired=[];rng=np.random.default_rng(20261204);sample=rng.integers(0,len(DEMANDS),size=(20000,len(DEMANDS)))
    for role,a,b in CONTRASTS:
        av=np.array([index[(*a,d)] for d in DEMANDS]);bv=np.array([index[(*b,d)] for d in DEMANDS]);delta=av-bv;lo,hi=np.quantile(delta[sample].mean(axis=1),[.025,.975]);label=lambda x:f'{x[0]}TLS {x[1]}'
        out.append({'role':role,'a':label(a),'b':label(b),'n_demands':len(delta),'mean_difference_s':float(delta.mean()),'relative_reduction_pct':float(100*(bv.mean()-av.mean())/bv.mean()),'median_difference_s':float(np.median(delta)),'bootstrap_mean_ci95_low_s':float(lo),'bootstrap_mean_ci95_high_s':float(hi),'a_wins':int((delta< -1e-10).sum()),'b_wins':int((delta>1e-10).sum()),'ties':int((abs(delta)<=1e-10).sum()),'p_sign_two_sided':sign_test(delta)})
        paired.extend({'a':label(a),'b':label(b),'demand':d,'difference_s':float(v)} for d,v in zip(DEMANDS,delta))
    for r,p in zip(out,holm([r['p_sign_two_sided'] for r in out])):r['p_holm']=p
    return profiles,out,paired

def summary(rows,plan):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    need(len(rows)==580 and len({e.cid(r) for r in rows})==580,'Incomplete grid');d=stage('summary');groups=e.summarize(rows,d);profiles,stats,paired=inference(rows);csvwrite(d/'demand_profiles.csv',profiles);csvwrite(d/'paired_statistics.csv',stats);csvwrite(d/'paired_differences.csv',paired)
    # Eligible-only waiting comparison per pair, never silently exclude failed runs from primary inference.
    cond=[]
    lookup={(r['footprint'],r['method'],r['seed'],r['demand']):r for r in rows}
    for role,a,b in CONTRASTS:
        good=[];dem=set()
        for k in SEEDS:
            for seed in DEMANDS:
                x,y=[lookup[(n,m,0 if m in ('FT','MP') else k,seed)] for n,m in (a,b)]
                if x['eligible'] and y['eligible']:good.append((x,y));dem.add(seed)
        cond.append({'a':f'{a[0]}TLS {a[1]}','b':f'{b[0]}TLS {b[1]}','common_blocks':len(good),'total_blocks':len(SEEDS)*len(DEMANDS),'demands_represented':len(dem),'waiting_a_s':mean(x['waiting_s_IF_ELIGIBLE'] for x,y in good) if good else None,'waiting_b_s':mean(y['waiting_s_IF_ELIGIBLE'] for x,y in good) if good else None,'travel_a_s':mean(x['travel_s_IF_ELIGIBLE'] for x,y in good) if good else None,'travel_b_s':mean(y['travel_s_IF_ELIGIBLE'] for x,y in good) if good else None,'timeloss_a_s':mean(x['timeloss_s_IF_ELIGIBLE'] for x,y in good) if good else None,'timeloss_b_s':mean(y['timeloss_s_IF_ELIGIBLE'] for x,y in good) if good else None})
    csvwrite(d/'common_eligible_pairs.csv',cond)
    fig,ax=plt.subplots(figsize=(10,6));y=list(range(len(stats)))
    for i,r in enumerate(stats):
        ax.plot([r['bootstrap_mean_ci95_low_s'],r['bootstrap_mean_ci95_high_s']],[i,i],color='tab:blue');ax.scatter(r['mean_difference_s'],i,color='tab:blue',zorder=3)
    ax.axvline(0,color='gray',linestyle='--');ax.set_yticks(y,[f"{r['a']} − {r['b']}" for r in stats],fontsize=10);ax.invert_yaxis();ax.set_xlabel('Средняя парная разность, с (95% bootstrap ДИ)');ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(d/'paired_CI_RU.png',dpi=200);fig.savefig(d/'paired_CI_RU.svg');plt.close(fig)
    write(d/'summary.json',{'plan_sha':plan,'groups':groups,'statistics':stats,'notes':['Negative differences favor a on censored lower-bound metric; inspect reliability too.','CI conditional on trained ensemble and original route template; percentile intervals are not multiplicity-adjusted.','Sign test assesses directional consistency, not equality of mean; Holm adjusted across all 8.','Conditional waiting/travel comparison excludes blocks failing eligibility; descriptive only.'],'hashes':{p.name:sha(p) for p in d.iterdir() if p.is_file()}});s.publish(d,OUT/'summary');print('PASS: 580 runs, 20 demand blocks',json.dumps(stats,indent=2))

def self_test():
    need(len(cases())==580 and len({e.cid(c) for c in cases()})==580,'Grid');need(abs(sign_test([-1.]*20)-2/2**20)<1e-12 and sign_test([1,-1,0])==1 and holm([.01,.04,.03])==[.03,.06,.06],'Statistics');
    with tempfile.TemporaryDirectory() as d:generate(Path(d)/'routes')
    rows=[{**c,s.LB:200.+(0 if c['method']=='PPO-QN' else 10.)} for c in cases()];_,r,_=inference(rows);need(r[0]['mean_difference_s']==-10 and r[-1]['p_sign_two_sided']==1,'Paired analysis');print('PASS: 20 fresh routes, 580-case grid, paired sign/Holm/bootstrap logic; NO SUMO')
def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    for cmd in ('self-test','freeze','test-next','test-all','audit','summary'):g.add_argument('--'+cmd,action='store_true')
    a=p.parse_args()
    if a.self_test:self_test();return
    if a.freeze:freeze();return
    plan,routes=verify();rows=[];todo=[]
    for c in cases():
        d=OUT/'evaluation'/e.cid(c);r=e.check_eval(c,routes[c['demand']],plan,d,model_path(c))
        if r is None:todo.append(c)
        else:rows.append(r)
    print('Evaluation complete:',len(rows),'/580')
    if a.audit:return
    if a.test_next or a.test_all:
        for c in (todo[:1] if a.test_next else todo):
            d=stage(e.cid(c));m=model_path(c);r=e.evaluate(c,routes[c['demand']],plan,d,m);e.check_eval(c,routes[c['demand']],plan,d,m);s.publish(d,OUT/'evaluation'/e.cid(c));print('PASS',e.cid(c),r['eligible'],flush=True)
    else:need(not todo,'Complete testing first');summary(rows,plan)
if __name__=='__main__':main()
