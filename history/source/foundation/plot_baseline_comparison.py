"""Read-only supplementary comparison of frozen PPO and post-hoc baselines.
Run: python tests/plot_baseline_comparison.py --root . [--out NEW_DIRECTORY]
Or: python plot_baseline_comparison.py --zip Traffic_RL_Research.zip --out NEW_DIRECTORY
Requires Python >=3.9, matplotlib, numpy. No SUMO or model loading.
"""
import argparse, csv, hashlib, json, math, platform, zipfile
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ARMS=['FT_10_10','MP_H0p20','PPO-Q','PPO-QN','PPO-QP','PPO-QPN']
DEMAND=list(range(73001,73006)); TRAIN=[11,22,33,44,55]
BASE='04_Experiments/multi_agent_design/'
DIRS=[BASE+'v2_baseline_test_SUPPLEMENTARY_POSTHOC_v1/runs/',BASE+'v2_external_test_v1/runs/']
LOW='cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s'
COLORS=['#788797']*2+['#326a9b']*4

def check(ok,msg):
    if not ok: raise ValueError(msg)

def read_rows(root, archive):
    entries=[]
    if archive:
        with zipfile.ZipFile(archive) as z:
            for n in sorted(z.namelist()):
                for d in DIRS:
                    if n.startswith('Traffic_RL_Research/'+d) and n.endswith('.json'):
                        entries.append((n.removeprefix('Traffic_RL_Research/'),z.read(n)))
    else:
        for d in DIRS:
            for p in sorted((root/d).glob('*.json')):
                entries.append((p.relative_to(root).as_posix(),p.read_bytes()))
    rows=[]; hashes={}
    for p,b in entries:
        r=json.loads(b); r['method']=r.get('variant',r.get('config_id')); rows.append(r)
        hashes[p]=hashlib.sha256(b).hexdigest()
    return rows,hashes

def audit(rows):
    keys=[(r['method'],r.get('training_seed'),r['test_demand_seed']) for r in rows]
    expected={(a,s,d) for a in ARMS for s in ([None] if a in ARMS[:2] else TRAIN) for d in DEMAND}
    check(len(keys)==110 and set(keys)==expected,'Incorrect run grid')
    check(len({r['run_id'] for r in rows})==110,'Duplicate run ID')
    for r in rows:
        baseline=r['method'] in ARMS[:2]
        check(r['status']==('SUPPLEMENTARY_POST_HOC_BASELINE_NO_SELECTION' if baseline else 'V2_FROZEN_HELDOUT_TEST_NO_SELECTION'),'Unexpected provenance status')
        check((r['sumo_seed'],r['episode_seconds'],r['cohort_size'])==(2028,4200,1200),'Scenario settings differ')
        gate=(r['departed']==r['arrived']==1312 and r['remaining']==r['teleports']==0 and r['cohort_completed']==1200)
        check(type(r['waiting_ranking_eligible']) is bool and r['waiting_ranking_eligible']==gate,'Gate mismatch')
        check((r['cohort_waiting_s_IF_ELIGIBLE'] is not None)==gate,'Waiting gate mismatch')
        check(0<=r['arrived']<=r['departed']<=1312 and 0<=r['cohort_completed']<=1200,'Invalid counts')
        check(r['all_demand_unfinished']==1312-r['arrived'] and r['cohort_unfinished']==1200-r['cohort_completed'],'Unfinished mismatch')
        check(r['teleports']>=0 and math.isfinite(r[LOW]) and 0<=r[LOW]<=4200,'Invalid outcome')
    for d in DEMAND:
        check(len({r['route_sha256'] for r in rows if r['test_demand_seed']==d})==1,'Recorded route hashes differ')
    for baseline,field in [(True,'supplemental_plan_sha256'),(False,'frozen_evaluation_plan_sha256')]:
        check(len({r[field] for r in rows if (r['method'] in ARMS[:2])==baseline})==1,'Plan hash mismatch')

def summarize(rows):
    out=[]; demand=[]
    for a in ARMS:
        r=[x for x in rows if x['method']==a]
        def agg(q):
            n=len(q); k=sum(x['waiting_ranking_eligible'] for x in q); t=sum(x['teleports'] for x in q); u=sum(x['all_demand_unfinished'] for x in q)
            return dict(method=a,n_runs=n,eligible=k,eligible_percent=100*k/n,teleports_total=t,teleports_per_run=t/n,unfinished_total=u,unfinished_per_run=u/n,lower_bound_mean_s=mean(x[LOW] for x in q))
        out.append(agg(r))
        for d in DEMAND: demand.append(dict(test_demand_seed=d,**agg([x for x in r if x['test_demand_seed']==d])))
    return out,demand

def write_csv(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

T={
'EN':dict(elig='Eligibility across all evaluation runs', pct='Eligible runs (%)', rel='Reliability across all evaluation runs', tele='Teleport events per run', unf='Unfinished vehicles per run', low='Restricted scheduled-to-arrival lower bound', sec='Seconds per scheduled cohort vehicle', profile='Eligibility by test demand seed', seed='Test demand seed', note='Supplementary post-hoc FT/MP comparison; descriptive only. PPO repeats 5 training seeds per demand.', gate='Gate: 1312 departed and arrived; 1200 cohort arrivals; zero remaining and teleports.', reliability='All runs retained. Values normalized by runs (FT/MP: 5 each; PPO: 25 each).', lower='Censoring at 4200 s; NOT waiting time. Teleport-affected runs retained. Dots: demand-level means.', demand='Cells show eligible / total runs; FT/MP: 1 per demand, PPO: 5 per demand.'),
'RU':dict(elig='Допустимость результатов всех тестовых запусков',pct='Допустимые запуски (%)',rel='Надёжность по всем тестовым запускам',tele='События телепортации на запуск',unf='Незавершённые поездки на запуск',low='Нижняя граница времени от планового отправления до прибытия',sec='Секунд на автомобиль плановой когорты',profile='Допустимость по тестовым сценариям спроса',seed='Seed тестового сценария спроса',note='Дополнительное сравнение FT/MP post hoc; описательный анализ. PPO: 5 seed обучения на сценарий.',gate='Критерий: 1312 отправлений и прибытий; 1200 прибытий из когорты; 0 остатка и телепортаций.',reliability='Учтены все запуски. Нормировка на число запусков (FT/MP: по 5; PPO: по 25).',lower='Цензурирование на 4200 с; НЕ время ожидания. Учтены телепортации. Точки: средние по сценариям.',demand='В ячейках: допустимые / все запуски; FT/MP: 1 на сценарий, PPO: 5 на сценарий.')}

def plot_all(out,s,d):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'path','figure.facecolor':'white','savefig.facecolor':'white'})
    x=np.arange(6)
    for lang,t in T.items():
        folder=out/lang;folder.mkdir()
        def save(fig,name,note):
            fig.text(.5,.048,note,ha='center',fontsize=9,color='#344054')
            fig.text(.5,.021,t['note'],ha='center',fontsize=8.5,color='#344054')
            fig.tight_layout(rect=(.01,.095,.99,.95))
            for fmt in ['png','svg']: fig.savefig(folder/(name+'.'+fmt),dpi=300)
            plt.close(fig)
        def bar(ax,key,ylabel,labels,lim):
            ax.bar(x,[r[key] for r in s],color=COLORS,width=.65)
            ax.set_xticks(x,ARMS,rotation=15,ha='right');ax.set_ylabel(ylabel);ax.set_ylim(0,lim)
            ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
            for i,r in enumerate(s):ax.annotate(labels(r),(i,r[key]),xytext=(0,5),textcoords='offset points',ha='center',fontsize=10)
        fig,ax=plt.subplots(figsize=(10,5));fig.suptitle(t['elig'],fontsize=15,fontweight='bold')
        bar(ax,'eligible_percent',t['pct'],lambda r:f"{r['eligible']}/{r['n_runs']} ({r['eligible_percent']:.0f}%)",112)
        ax.set_yticks([0,20,40,60,80,100]);save(fig,'11_baseline_eligibility',t['gate'])
        fig,axes=plt.subplots(1,2,figsize=(13,5));fig.suptitle(t['rel'],fontsize=15,fontweight='bold')
        for ax,k,lab,lim in [(axes[0],'teleports_per_run','tele',3),(axes[1],'unfinished_per_run','unf',13)]:
            bar(ax,k,t[lab],lambda r,k=k:f'{r[k]:.2f}'.replace('.',',' if lang=='RU' else '.'),lim)
        save(fig,'12_baseline_reliability',t['reliability'])
        fig,ax=plt.subplots(figsize=(11,5.7));fig.suptitle(t['low'],fontsize=14,fontweight='bold')
        for i,r in enumerate(s):
            vals=[q['lower_bound_mean_s'] for q in d if q['method']==r['method']]
            ax.scatter(np.full(5,i)+np.linspace(-.13,.13,5),vals,s=30,facecolors='white',edgecolors=COLORS[i],zorder=3)
            ax.scatter(i,r['lower_bound_mean_s'],marker='D',s=65,color=COLORS[i],zorder=4)
            ax.annotate(f"{r['lower_bound_mean_s']:.2f}".replace('.',',' if lang=='RU' else '.'),(i,r['lower_bound_mean_s']),xytext=(12,0),textcoords='offset points',va='center',fontsize=9)
        ax.set_xticks(x,ARMS,rotation=15,ha='right');ax.set_ylabel(t['sec']);ax.grid(axis='y',alpha=.2);ax.set_xlim(-.5,5.65)
        save(fig,'13_baseline_censored_lower_bound',t['lower'])
        fig,ax=plt.subplots(figsize=(10,5.5));fig.suptitle(t['profile'],fontsize=15,fontweight='bold')
        mat=np.array([[q['eligible_percent'] for q in d if q['method']==a] for a in ARMS]);im=ax.imshow(mat,vmin=0,vmax=100,cmap=LinearSegmentedColormap.from_list('eligible',['#f6e5d7','#c7d9e8','#326a9b']),aspect='auto')
        ax.set_xticks(range(5),DEMAND);ax.set_yticks(range(6),ARMS);ax.set_xlabel(t['seed']);ax.tick_params(length=0)
        for i,a in enumerate(ARMS):
            for j,q in enumerate([q for q in d if q['method']==a]):ax.text(j,i,f"{q['eligible']}/{q['n_runs']}",ha='center',va='center',color='white' if mat[i,j]>=80 else '#172b40',fontweight='bold')
        fig.colorbar(im,ax=ax,label=t['pct'],shrink=.85);save(fig,'14_baseline_demand_profile',t['demand'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--zip',type=Path);p.add_argument('--out',type=Path);args=p.parse_args()
    out=args.out or args.root/'05_Research_Figures'/'baseline_comparison_en_ru'
    check(not out.exists(),f'Refusing to overwrite existing directory: {out}')
    rows,hashes=read_rows(args.root,args.zip);audit(rows);s,d=summarize(rows)
    out.mkdir(parents=True);write_csv(out/'method_summary.csv',s);write_csv(out/'demand_summary.csv',d);plot_all(out,s,d)
    record=dict(status='SUPPLEMENTARY_POST_TEST_BASELINE_COMPARISON_DESCRIPTIVE_ONLY',n_runs=110,eligible_runs=sum(r['eligible'] for r in s),route_hash_check='Recorded JSON route hashes agree within demand; actual route bytes not audited here.',limitations=['No confirmatory inference, model selection or retraining.','Unequal sample sizes; PPO runs share training and demand seeds.','FT/MP execution designed after V2 test inspection; baseline configurations predetermined using V1 validation.','Stored outcomes used; XML tripinfo metrics not independently recomputed.','Lower bound is not waiting time; censoring and teleport influence retained.'],source_sha256=hashes,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),versions=dict(python=platform.python_version(),matplotlib=matplotlib.__version__,numpy=np.__version__),outputs_sha256={p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*')) if p.is_file()})
    (out/'provenance.json').write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8');print('PASS: 110 runs; 16 figures; 2 CSVs; provenance.json')
if __name__=='__main__':main()
