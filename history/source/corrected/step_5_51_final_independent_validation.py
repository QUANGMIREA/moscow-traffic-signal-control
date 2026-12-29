"""Step 5.51: held-out materialization after methods and hypotheses are frozen."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import shutil
from statistics import mean, median, stdev

import numpy as np

import corrected_549_core as c
import corrected_549_engine as engine
import step_5_49_corrected_training as t49
import step_5_50_corrected_generalization as t50
import step_5_34_rl_baselines as old

STEP=51
OUT=c.step(STEP)
MAIN=(('D','A'),('B','A'),('C','A'),('D','B'),('D','C'),('D',old.METHODS[0]),
      ('D',old.METHODS[1]),('D','FT'),('D','MP'),('A',old.METHODS[0]),('A',old.METHODS[1]),('A','MP'))
NEIGH=(('PPO-QN','PPO-Q'),('S7-QN','S7-Q'),('S7-QN','PPO-QN'))
PRESS=tuple((t49.absolute(b),t49.signed(b)) for b in t49.ABS)
B=20000
BOOTSTRAP=20261211


def registry():
    a=c.require(50)
    models=c.read(c.step(50)/'model_registry.json')
    history=c.read(c.step(49)/'model_registry.json')
    for key,m in history.items():
        models.setdefault(key,m)
    for m in models.values():
        c.verify_model(m)
    return models,a


def expected(models):
    requests=[]
    for label,d,x in product(t50.NAMES,c.FINAL,c.SCALES):
        for s in ((0,) if label in ('FT','MP') else c.SEEDS):
            requests.append((label,s,d,x,3))
    pressure=list(dict.fromkeys([*t50.NEIGHBORS,*[t49.signed(b) for b in t49.SIGNED],
                                  *map(t49.absolute,t49.ABS),
                                  *(m for m in ('SP-OCC','SP-QUEUE') if f'{m}:11' in models)]))
    for label,d,s in product(pressure,c.FINAL,c.SEEDS):
        requests.append((label,s,d,4,3))
    for label,d in product(('S7-Q','S7-QN','S7-FT','S7-MP'),c.FINAL):
        for s in ((0,) if label in ('S7-FT','S7-MP') else c.SEEDS):
            requests.append((label,s,d,4,7))
    return requests


def freeze(models,a):
    model_info={k:{'config':v['configuration'],'final':v['checkpoints'][-1]} for k,v in sorted(models.items())}
    intents=expected(models)
    sample=[]
    for p in (c.step(50)/'completed').glob('*/attempt.json'):
        info=c.read(p)
        size=sum(q.stat().st_size for q in p.parent.iterdir() if q.is_file())
        sample.append({'path':c.core.rel(p.parent),'wall_s':info['wall_seconds'],'bytes':size})
        if len(sample)==30:
            break
    c.need(len(sample)==30,'Missing measured resource pilot inputs from 5.50')
    expected_upper=len(intents)
    estimate={'basis':'first 30 completed 5.50 full-horizon development cases; conservative raw disk headroom',
              'n':len(sample),'samples':sample,'max_bytes':max(r['bytes'] for r in sample),
              'estimated_serial_wall_h':mean(r['wall_s'] for r in sample)*expected_upper/3600,
              'reserved_bytes':max(r['bytes'] for r in sample)*expected_upper*2+10*1024**3}
    c.need(shutil.disk_usage(c.BASE).free>estimate['reserved_bytes'],'Insufficient measured-pilot disk headroom')
    c.put(OUT/'resource_pilot.json',estimate)
    precommit={'mode':'FULL','step50_audit_sha':c.sha(c.step(50)/'FINAL_AUDIT.json'),
               'registry':model_info,'demand_seeds':list(c.FINAL),'scale_weights':[.2]*5,
               'sumo_seed':2028,'horizon_s':4200,'cohort':'planned departure 300 <= t < 3600, unfinished censored at 4200',
               'primary':'T_LB, all valid runs including teleports and unfinished','ties_abs_s':1e-10,
               'families':{'main':list(map(list,MAIN)),'neighbor':list(map(list,NEIGH)),'pressure':list(map(list,PRESS))},
               'bootstrap_draws':B,'bootstrap_seed':BOOTSTRAP,'uncorrected_CI':True,'p_adjustment':'Holm within family',
               'benchmark':{'training_seed':11,'demand_seeds':list(c.FINAL[:5]),
                            'scales':[4,5],'replicates':3},
               'diagnostics':{'demand_seeds':list(c.DEV[:5]),'scales':[4,5,6],'training_seed':11,
                              'footprints':[3,7],'same_state_MP':True},
               'independent_replay':{'methods':['A','MP','S7-QN'],'demand':c.FINAL[0],'scale':4,'training_seed':11},
               'requests':[list(r) for r in intents],
               'source_hashes':c.source_lock(STEP,__file__,Path(engine.__file__),c.step(50)/'model_registry.json',
                                             c.step(49)/'model_registry.json',c.BASE/'environment.json',
                                             OUT/'resource_pilot.json')}
    c.put(OUT/'PRECOMMITMENT.json',precommit)
    c.validate_sources(precommit)
    routes=c.split_routes(OUT/'independent_routes',c.FINAL,'corrected_final')
    run_list=[]
    for label,s,d,x,n in intents:
        ctrl=label.removeprefix('S7-')
        model=models.get(f'{label}:{s}')
        run_list.append((label,c.candidate(ctrl,model,d,x,routes[d],n)))
    data={**precommit,'precommitment_sha':c.sha(OUT/'PRECOMMITMENT.json'),
          'route_manifest':c.artifact(OUT/'independent_routes/route_manifest.json'),
          'canonical_cases':len({(r[1]['configuration_id'],r[1]['demand'],r[1]['scale'],r[1]['configuration']['footprint'])
                                 for r in run_list}),
          'resource_method':'corrected 5.50 full-horizon dev timing and storage extrapolation; serial execution',
          'technical_failures':'retry confirmed TraCI connection failure only, preserve attempts'}
    p=OUT/'FINAL_TEST_FROZEN_PLAN.json'
    c.put(p,data)
    return run_list,c.sha(p),data


def statistics(rows):
    grouped=defaultdict(list)
    for r in rows:
        grouped[r['method'],r['demand'],r['scale']].append(r)
    bootstrap=np.random.default_rng(BOOTSTRAP).integers(0,20,size=(B,20))
    stats,differences,eligible=[],[],[]
    for family,contrasts,scales in [('main',MAIN,c.SCALES),('neighbor',NEIGH,(4,)),('pressure',PRESS,(4,))]:
        family_rows=[]
        for a,b in contrasts:
            diff,refs=[],[]
            for d in c.FINAL:
                blocks=[(grouped[a,d,x],grouped[b,d,x]) for x in scales]
                av,bv=(mean(mean(r['lower_bound_s'] for r in pair[i]) for pair in blocks) for i in (0,1))
                diff.append(av-bv)
                refs.append(bv)
                rec={'family':family,'method':a,'reference':b,'demand':d,'difference_T_LB_s':av-bv}
                for metric in ('cohort_completion_pct','teleports','unfinished'):
                    rec[f'difference_{metric}']=mean(mean(r[metric] for r in u)-mean(r[metric] for r in v) for u,v in blocks)
                differences.append(rec)
                for x,(one,two) in zip(scales,blocks,strict=True):
                    for left,right in product(one,two):
                        valid_seeds=left['seed']==right['seed'] or min(left['seed'],right['seed'])==0
                        if valid_seeds and left['eligible'] and right['eligible']:
                            eligible.append({'family':family,'method':a,'reference':b,'demand':d,'scale':x,
                                  'seed':max(left['seed'],right['seed']),
                                  **{k:left[k]-right[k] for k in ('waiting_s_IF_ELIGIBLE','travel_s_IF_ELIGIBLE',
                                                                'timeloss_s_IF_ELIGIBLE')}})
            x=np.asarray(diff)
            lo,hi=np.quantile(x[bootstrap].mean(axis=1),[.025,.975])
            family_rows.append({'family':family,'method':a,'reference':b,'demand_blocks':20,
                 'mean_difference_s':mean(diff),'sd_s':stdev(diff),'median_s':median(diff),
                 'IQR_s':float(np.quantile(x,.75)-np.quantile(x,.25)),'CI95_low_s':float(lo),'CI95_high_s':float(hi),
                 'relative_reduction_pct':-100*mean(diff)/mean(refs),'wins':int((x < -1e-10).sum()),
                 'ties':int((abs(x)<=1e-10).sum()),'losses':int((x>1e-10).sum()),
                 'p_sign':c.core.common.statistics.sign_test(x)})
        adjusted=c.core.common.statistics.holm([r['p_sign'] for r in family_rows])
        stats.extend(dict(r,p_holm=p) for r,p in zip(family_rows,adjusted,strict=True))
    return stats,differences,eligible


def plots(rows,stats,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups=t50.summarize(rows)
    for name,y,label in [('final_generalization','lower_bound_s','Нижняя граница времени поездки, с'),
                         ('final_completion','cohort_completion_pct','Завершённые поездки, %')]:
        p=summary/f'{name}_RU.png'
        if p.exists():
            continue
        fig,ax=plt.subplots(figsize=(8,4))
        for method in t50.NAMES:
            found=[r for r in groups if r['method']==method]
            ax.plot([328*r['scale'] for r in found],[r[y] for r in found],'o-',label=method)
        ax.set(xlabel='Плановые ТС',ylabel=label)
        ax.legend(ncols=2)
        fig.tight_layout()
        fig.savefig(p,dpi=300)
        plt.close(fig)
    path=summary/'paired_CI_RU.png'
    if not path.exists():
        r=[d for d in stats if d['family']=='main']
        fig,ax=plt.subplots(figsize=(9,5))
        for j,d in enumerate(r):
            ax.hlines(j,d['CI95_low_s'],d['CI95_high_s'])
            ax.scatter(d['mean_difference_s'],j)
        ax.axvline(0,color='gray',linestyle='--')
        ax.set_yticks(range(len(r)),[f"{i['method']} − {i['reference']}" for i in r])
        ax.set_xlabel('Парная разность, с (нескорректированный 95%-й ДИ)')
        fig.tight_layout()
        fig.savefig(path,dpi=300)
        plt.close(fig)


def execute():
    models,prior=registry()
    requests,digest,plan=freeze(models,prior)
    rows,n=c.evaluate_grid(STEP,digest,requests)
    c.need(len(rows)==len(requests) and n==plan['canonical_cases'],'Incomplete final grid')
    stats,paired,eligible=statistics(rows)
    summary=OUT/'summary'
    summary.mkdir(exist_ok=True)
    by=t50.summarize(rows)
    for name,result in [('all_runs',rows),('method_by_scale',by),('paired_statistics',stats),('paired_differences',paired),
        ('pressure_sensitivity',[r for r in by if r['method'].startswith(('ABS','SIGNED','SP-')) or r['method']=='PPO-QPN']),
        ('neighbor_ablation',[r for r in by if r['method'] in t50.NEIGHBORS or r['method'].startswith('S7')]),
        ('factorial_effects',t50.effects(rows,('A','B','C','D'),'reward'))]:
        t49.csv(summary/f'{name}.csv',result)
    path=summary/'common_eligible_pairs.csv'
    if not path.exists():
        c.csv_write(path,eligible,['family','method','reference','demand','scale','seed','waiting_s_IF_ELIGIBLE',
                                   'travel_s_IF_ELIGIBLE','timeloss_s_IF_ELIGIBLE'])
    plots(rows,stats,summary)
    t49.text(summary/'STEP_5_51_REPORT_RU.md',f'# Независимая проверка\n\nВыполнено {n} уникальных запусков по 20 сценариям спроса. Интервалы условны на фиксированных моделях и не скорректированы. Для p применяется поправка Холма по семейству.\n')
    t49.text(summary/'STEP_5_51_REPORT_VI.md',f'# Xác nhận độc lập\n\nĐã chạy {n} lượt duy nhất trên 20 seed nhu cầu mới. KTC là có điều kiện trên tập mô hình cố định. Giá trị p được hiệu chỉnh Holm theo family.\n')
    c.finish(STEP,{'unique_final_runs':n,'analysis_records':len(rows),'plan_sha':digest,'demand_blocks':20})


def audit():
    return all(c.sha(c.ROOT/k)==v for k,v in c.require(STEP)['outputs'].items())
