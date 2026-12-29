"""Step 5.50: corrected factorial development and real seven-agent training."""
from itertools import product
from pathlib import Path
from statistics import mean

import corrected_549_core as c
import corrected_549_engine as engine
import step_5_49_corrected_training as train49
import step_5_34_rl_baselines as old

STEP=50
OUT=c.step(STEP)
NAMES=('FT','MP',*old.METHODS,'A','B','C','D')
NEIGHBORS=('PPO-Q','PPO-QN','PPO-QP','PPO-QPN')
DIRECTIONS={'B-A':(1,-1),'C-A':(2,-1),'D-B':(3,-2),'D-C':(3,-3),'D-A':(3,-1)}


def summarize(rows,metric='lower_bound_s'):
    groups={}
    for r in rows:
        key=(r['method'],r['footprint'],r['scale'])
        groups.setdefault(key,[]).append(r)
    return [{'method':method,'footprint':n,'scale':x,'runs':len(group),
             'training_seeds':len({r['seed'] for r in group}),'demands':len({r['demand'] for r in group}),
             **{k:mean(r[k] for r in group) for k in ('lower_bound_s','cohort_completion_pct',
                           'teleports','unfinished','mean_normalized_queue','throughput_per_hour','decision_ms')}}
            for (method,n,x),group in sorted(groups.items())]


def effects(rows,labels,interaction):
    by={}
    for r in rows:
        if r['method'] in labels and r['footprint']==3:
            by.setdefault((r['method'],r['demand'],r['scale']),[]).append(r)
    cells=sorted({(d,x) for m,d,x in by})
    results=[]
    for d,x in cells:
        for metric in ('lower_bound_s','cohort_completion_pct','teleports','mean_normalized_queue'):
            a,b,k,e=(mean(r[metric] for r in by[m,d,x]) for m in labels)
            if interaction=='reward':
                val={'B-A':b-a,'C-A':k-a,'D-B':e-b,'D-C':e-k,'D-A':e-a,'interaction':e-k-b+a}
            else:
                val={'effect_neighbor':((b-a)+(e-k))/2,'effect_pressure':((k-a)+(e-b))/2,'interaction':e-k-b+a}
            results.extend({'demand':d,'scale':x,'metric':metric,'contrast':m,'difference':y} for m,y in val.items())
    return results


def plots(summary,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name,predicate in [('density_comparison',lambda r:r['method'] in NAMES),
                           ('factorial_comparison',lambda r:r['method'] in ('A','B','C','D')),
                           ('scalability',lambda r:r['method'] in ('S7-Q','S7-QN','S3-Q','S3-QN','S7-FT','S7-MP'))]:
        p=out/f'{name}_RU.png'
        if p.exists():
            continue
        fig,ax=plt.subplots(figsize=(8,4))
        for method in dict.fromkeys(r['method'] for r in summary if predicate(r)):
            values=[r for r in summary if r['method']==method]
            ax.plot([328*r['scale'] for r in values],[r['lower_bound_s'] for r in values],'o-',label=method)
        ax.set(xlabel='Плановое количество ТС',ylabel='Нижняя граница времени поездки, с')
        ax.legend(ncols=2)
        fig.tight_layout()
        fig.savefig(p,dpi=300)
        plt.close(fig)


def execute():
    a49=c.require(49)
    models49=c.read(c.step(49)/'model_registry.json')
    selection=c.step(49)/'summary/reward_selection.json'
    chosen=c.read(selection)
    c.need(chosen['development_only'],'Candidate selection leakage')
    winner=chosen['selected']['method']
    new={'C':c.config(distribution='multi'),'D':c.config(reward=chosen['configuration']['reward'],distribution='multi'),
         'S7-Q':c.config(neighbor=False,footprint=7),'S7-QN':c.config(footprint=7)}
    plans={str(s):engine.schedule(new['C'],s) for s in c.SEEDS}
    c.put(OUT/'multidemand_schedule.json',plans)
    route_manifest=c.step(49)/'development_routes/route_manifest.json'
    routes=c.split_routes(route_manifest.parent,c.DEV,'corrected_dev')
    data={'step':STEP,'step49_plan_sha':a49['plan_sha'],'selected':winner,'training':new,
          'seeds':list(c.SEEDS),'demand_seeds':list(c.DEV),'scale_weights':[.2]*5,
          'scope':'same network, 3/7 TLS, development only',
          'native_baselines':{'FT':'10 s both phases, historical fixed','MP':'signed phase score, hysteresis .20'},
          'source_hashes':c.source_lock(STEP,__file__,Path(engine.__file__),selection,route_manifest,
                                       c.step(49)/'model_registry.json',OUT/'multidemand_schedule.json')}
    c.put(OUT/'plan.json',data)
    c.validate_sources(data)
    digest=c.sha(OUT/'plan.json')
    added=c.train_models(STEP,new,digest)
    registry={}
    for label in ('A','B',*old.METHODS,*NEIGHBORS):
        source=winner if label=='B' else 'PPO-QN' if label=='A' else label
        for s in c.SEEDS:
            registry[f'{label}:{s}']=c.verify_model(models49[f'{source}:{s}'])
    registry.update(added)
    c.put(OUT/'model_registry.json',registry)
    requests=[]
    for name,d,x in product(NAMES,c.DEV,c.SCALES):
        for s in ((0,) if name in ('FT','MP') else c.SEEDS):
            model=registry.get(f'{name}:{s}')
            requests.append((name,c.candidate(name,model,d,x,routes[d])))
    for label,d,s in product(NEIGHBORS,c.DEV,c.SEEDS):
        requests.append((label,c.candidate(label,registry[f'{label}:{s}'],d,4,routes[d])))
    for label,d,x in product(('S7-Q','S7-QN','S7-FT','S7-MP','S3-Q','S3-QN'),c.DEV,(4,6)):
        method=label.removeprefix('S7-')
        for s in ((0,) if method in ('FT','MP') else c.SEEDS):
            model=registry[f'PPO-{label[3:]}:{s}'] if label.startswith('S3') else registry.get(f'{label}:{s}')
            requests.append((label,c.candidate(method,model,d,x,routes[d],7 if label.startswith('S7') else 3)))
    rows,n=c.evaluate_grid(STEP,digest,requests)
    c.need(len(rows)==2240,'Incomplete 5.50 analysis grid')
    expo=[]
    architecture=[]
    training=[]
    for key,m in added.items():
        name,seed=key.split(':')
        meta=c.read(c.checked_path(m['metadata']))
        training.append({'method':name,'seed':seed,'transitions':m['configuration']['training_transitions'],
                         'wall_training_s':meta['wall_training_s'],'cpu_s':meta['cpu_s'],
                         'peak_python_ram':meta['python_peak_rss_bytes'],'peak_sumo_ram':meta['sumo_sampled_peak_rss_bytes']})
        architecture.append({**training[-1],'neural_parameters':meta['neural_parameters'],
                             'footprint':m['configuration']['footprint'],
                             'observation_dimensions':15+18+m['configuration']['footprint']})
        if name in ('C','D'):
            c.need(meta['routes']==plans[seed],'Multi-demand schedule did not match frozen schedule')
            last=0
            for event,tr in zip(meta['routes'],c.csv_read(c.checked_path(m['training_log'])),strict=True):
                actual=int(tr['transitions'])-last
                c.need(actual==event['planned_transitions'],'Multi-demand exposure drift')
                expo.append({'method':name,'seed':seed,**event,'transitions':actual,
                             'completed_episode':tr['complete_episode'],'reset':1})
                last+=actual
    summary=OUT/'summary'
    summary.mkdir(exist_ok=True)
    by=summarize(rows)
    for p,r in [(OUT/'training_exposure.csv',expo),(OUT/'training_manifest.csv',training),
                (OUT/'scalability_manifest.csv',architecture),(summary/'all_runs.csv',rows),
                (summary/'density_summary.csv',[r for r in by if r['method'] in NAMES]),
                (summary/'multidemand_summary.csv',[r for r in by if r['method'] in ('A','B','C','D')]),
                (summary/'scalability_summary.csv',[r for r in by if r['method'].startswith(('S7','S3'))]),
                (summary/'factorial_effects.csv',effects(rows,('A','B','C','D'),'reward')),
                (summary/'neighbor_ablation.csv',effects(rows,NEIGHBORS,'neighbor'))]:
        train49.csv(p,r)
    plots(by,summary)
    c.put(summary/'candidate_registry.json',registry)
    c.put(summary/'FINAL_TEST_PROPOSED_PLAN.json',{'model_registry_sha':c.sha(OUT/'model_registry.json'),
                    'future_seeds':list(c.FINAL),'route_generation_allowed_after_precommitment':True})
    train49.text(summary/'STEP_5_50_REPORT_RU.md',f'# Скорректированное обобщение\n\n20 новых моделей, {n} уникальных запусков. Факторные эффекты и масштабирование оценены на наборе разработки и на одной сети.\n')
    train49.text(summary/'STEP_5_50_REPORT_VI.md',f'# Tổng quát hóa corrected\n\n20 mô hình mới, {n} lượt duy nhất. Hiệu ứng factorial và mở rộng 3/7 tác tử được đo trên cùng mạng và tập dev.\n')
    c.finish(STEP,{'new_models':20,'unique_dev_evaluations':n,'plan_sha':digest})


def audit():
    return all(c.sha(c.ROOT/k)==v for k,v in c.require(STEP)['outputs'].items())
