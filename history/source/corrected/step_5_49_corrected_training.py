"""Step 5.49: corrected canonical model registry, learning curves and dev-only reward choice."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

import corrected_549_core as c
import corrected_549_engine as engine
import step_5_34_rl_baselines as old

STEP=49
OUT=c.step(STEP)
SIGNED=(.03,.05,.10,.20,.30)
ABS=(.05,.10,.20)
BASELINE='PPO-QN'
SELECTION=('Among modified candidates, prefer cohort completion no more than 1 percentage point below '
           'PPO-QN and mean teleports no more than 0.5 above it. Within the qualifying pool minimize T_LB; '
           'for candidates within 1 s of the minimum rank by higher completion, lower teleports, then ID. '
           'If no candidate qualifies, flag the fallback and use all modified candidates. Ranking is dev-only.')


def configurations(pilot):
    result={'PPO-Q':c.config(neighbor=False),BASELINE:c.config(),
            'PPO-QP':c.config(reward={'beta':.10,'pressure':'signed'},neighbor=False),
            **{algo:c.config(algo) for algo in old.METHODS}}
    result.update({signed(k):c.config(reward={'beta':k,'pressure':'signed'}) for k in SIGNED})
    result.update({absolute(k):c.config(reward={'beta':k}) for k in ABS})
    observations=c.csv_read(c.step(48)/'all_runs.csv')
    training=c.read(c.step(48)/'FINAL_AUDIT.json')['training_penalty_activation']
    availability={}
    for arm,label in [('C','SP-OCC'),('D','SP-QUEUE')]:
        eval_rate=mean(float(r['penalty_activation_rate']) for r in observations if r['arm']==arm)
        eligible=training[arm]>0. and eval_rate>0.
        availability[label]={'pilot_arm':arm,'include':eligible,'training_activation_rate':training[arm],
                             'evaluation_activation_rate':eval_rate}
        if eligible:
            result[label]=c.config(reward=pilot['variants'][arm])
    return result,availability


def signed(b):
    return 'PPO-QPN' if b==.1 else f'SIGNED-{b:.2f}'


def absolute(b):
    return f'ABS-{b:.2f}'


def reuse(configs,pilot):
    reuse={}
    fund=c.step(48)
    names={'A':BASELINE,'B':absolute(.05),'C':'SP-OCC','D':'SP-QUEUE'}
    h=pilot['hyperparameters']
    c.need((h['lr'],h['steps_per_agent'],h['epochs'],h['batch_size'],h['gamma'],h['gae_lambda'],
            h['clip_range'],h['architecture'],h['activation'],h['cpu_threads'])==
           (.0003,256,10,64,.99,.95,.2,[64,64],'Tanh',1),'Pilot training hyperparameters differ')
    c.need(not pilot['legacy_initialization'] and pilot['same_training_routes']=={str(r.seed):r.digest for r in
           c.orig.train_routes()},'Pilot training route/init mismatch')
    for arm,s in product(names,(11,22,33)):
        name=names[arm]
        if name not in configs:
            continue
        folder=fund/'models'/f'{arm}_seed{s}'
        p=folder/'model.json'
        m=c.read(p)
        cfg=configs[name]
        want=c.orig.RouteSchedule(c.orig.train_routes(),s)
        expected=[]
        for _ in range(27):
            e,r,ss=want.next()
            expected.append({'episode':e,'demand_seed':r.seed,'route_sha256':r.digest,'sumo_seed':ss})
        c.need(cfg['reward']==m['variant']==pilot['variants'][arm] and m['corrected'] and not m['smoke']
               and m['seed']==s and m['arm']==arm and m['training_transitions']==57600
               and m['plan_sha']==c.sha(fund/'pilot_plan.json') and m['route_events']==expected
               and m['training_log_sha']==c.sha(folder/'reward_components.csv'),'Incompatible 5.48 checkpoint')
        records=[{**c.artifact(folder/x['file']),'transition':x['transitions']} for x in m['checkpoints']]
        c.need([v['transition'] for v in records]==list(c.pilot.STEPS) and
               all(v['sha256']==x['sha256'] for v,x in zip(records,m['checkpoints'],strict=True)),
               '5.48 checkpoint drift')
        reuse[c.model_key(cfg,s)]={'configuration':cfg,'seed':s,'checkpoints':records,
            'metadata':c.artifact(p),'training_log':c.artifact(folder/'reward_components.csv'),
            'origin':'5.48','limitation':'Optimizer internals, full CPU and RSS were not captured in 5.48.'}
    return reuse


def freeze(pilot,hashes):
    config,eligible=configurations(pilot)
    reused=reuse(config,pilot)
    routes=c.split_routes(OUT/'development_routes',c.DEV,'corrected_dev')
    payload={'step':STEP,'configurations':config,'downstream_scope':eligible,'pilot_inputs':hashes,
             'seeds':list(c.SEEDS),'model_count':len(set(c.model_key(x,s) for x,s in product(config.values(),c.SEEDS))),
             'reused_model_count':len(reused),'selection_rule':SELECTION,
             'source_hashes':c.source_lock(STEP,__file__,Path(engine.__file__)),
             'split':'development only, never 950xx or 960xx',
             'route_manifest':c.artifact(OUT/'development_routes/route_manifest.json'),
             'learning_checkpoint_demands':list(c.DEV[:2]),
             'training_transitions_per_model':57600}
    c.put(OUT/'plan.json',payload)
    c.put(OUT/'configuration_registry.json',{'configuration':config,'reuse':reused})
    c.validate_sources(payload)
    return payload,routes,reused,c.sha(OUT/'plan.json')


def select(rows):
    by=defaultdict(list)
    for r in rows:
        by[r['method']].append(r)
    scores=[{'method':m,'runs':len(rs),'mean_T_LB_s':mean(r['lower_bound_s'] for r in rs),
             'completion_pct':mean(r['cohort_completion_pct'] for r in rs),
             'teleports_per_run':mean(r['teleports'] for r in rs),'unfinished':mean(r['unfinished'] for r in rs),
             'mean_queue':mean(r['mean_normalized_queue'] for r in rs),
             'throughput_per_hour':mean(r['throughput_per_hour'] for r in rs),
             'seed_means_T_LB_s':'|'.join(f"{seed}:{mean(r['lower_bound_s'] for r in rs if r['seed']==seed):.6f}"
                                         for seed in c.SEEDS)}
            for m,rs in by.items()]
    base=next(r for r in scores if r['method']==BASELINE)
    pool=[r for r in scores if r['method'].startswith(('SIGNED','ABS','SP-')) or r['method']=='PPO-QPN']
    ok=[r for r in pool if r['completion_pct']>=base['completion_pct']-1 and
        r['teleports_per_run']<=base['teleports_per_run']+.5]
    best=min(r['mean_T_LB_s'] for r in (ok or pool))
    shortlist=[r for r in (ok or pool) if r['mean_T_LB_s']<=best+1.]
    selected=min(shortlist,key=lambda r:(-r['completion_pct'],r['teleports_per_run'],r['method']))
    return scores,{'selected':selected,'baseline':base,'development_only':True,'fallback':not bool(ok),
                   'rule':SELECTION,'eligible':[r['method'] for r in ok]}


def csv(path,rows):
    if not path.exists():
        c.csv_write(path,rows)


def text(path,s):
    if not path.exists():
        path.write_text(s,encoding='utf-8')


def plot(output,scores,learning):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for lang in ('RU','VI'):
        p=output/f'learning_combined_{lang}.png'
        if p.exists():
            continue
        f,ax=plt.subplots(figsize=(8,4))
        for name in (BASELINE,*old.METHODS):
            data=[r for r in learning if r['method']==name]
            ax.plot([r['transition'] for r in data],[r['mean_T_LB_s'] for r in data],'o-',label=name)
        ax.set(xlabel='Переходы' if lang=='RU' else 'Transitions',
               ylabel='Нижняя граница времени поездки, с' if lang=='RU' else 'Cận dưới thời gian chuyến đi, giây')
        ax.legend()
        f.tight_layout()
        f.savefig(p,dpi=300)
        plt.close(f)
    p=output/'reward_comparison_RU.png'
    if not p.exists():
        f,ax=plt.subplots(figsize=(10,5))
        ax.bar([r['method'] for r in scores],[r['mean_T_LB_s'] for r in scores])
        ax.tick_params(axis='x',rotation=40)
        ax.set_ylabel('Средняя нижняя граница времени поездки, с')
        f.tight_layout()
        f.savefig(p,dpi=300)
        plt.close(f)


def execute():
    pilot,hashes=c.verify48()
    plan,routes,reused,digest=freeze(pilot,hashes)
    configs=plan['configurations']
    models=c.train_models(STEP,configs,digest,reused)
    c.put(OUT/'model_registry.json',models)
    comparisons=[(m,c.candidate(m,models[f'{m}:{s}'],d,4,routes[d]))
                 for m,s,d in product(configs,c.SEEDS,c.DEV)]
    learning_names=(BASELINE,*old.METHODS)
    learning=[(f'checkpoint:{m}',c.candidate(m,models[f'{m}:{s}'],d,4,routes[d],mark=t))
              for m,s,d,t in product(learning_names,c.SEEDS,c.DEV[:2],c.pilot.STEPS)]
    rows,n=c.evaluate_grid(STEP,digest,comparisons+learning)
    main=[r for r in rows if not r['method'].startswith('checkpoint:')]
    checkpoint=[dict(r,method=r['method'].split(':')[1]) for r in rows if r['method'].startswith('checkpoint:')]
    c.need(len(main)==50*len(configs) and len(checkpoint)==180,'Incomplete corrected development grid')
    scores,selected=select(main)
    selected['configuration']=configs[selected['selected']['method']]
    summary=OUT/'summary'
    summary.mkdir(exist_ok=True)
    c.put(summary/'reward_selection.json',selected)
    checkpoint_summary=[]
    for name,t in product(learning_names,c.pilot.STEPS):
        group=[r for r in checkpoint if (r['method'],r['checkpoint_transition'])==(name,t)]
        checkpoint_summary.append({'method':name,'transition':t,'runs':len(group),
                                   'mean_T_LB_s':mean(r['lower_bound_s'] for r in group),
                                   'completion_pct':mean(r['cohort_completion_pct'] for r in group)})
    training=[]
    trained=[]
    parts=[]
    for name,m in models.items():
        meta=c.read(c.checked_path(m['metadata']))
        label,seed=name.split(':')
        trained.append({'method':label,'seed':int(seed),'origin':m['origin'],
                        'transitions':m['configuration']['training_transitions'],
                        'training_seconds':meta.get('wall_training_s'),
                        'peak_python_ram':meta.get('python_peak_rss_bytes'),
                        'quality_note':m.get('limitation','')})
        training.extend({'method':label,'seed':int(seed),**p} for p in m['checkpoints'])
        parts.extend({'method':label,'seed':int(seed),**p} for p in c.csv_read(c.checked_path(m['training_log'])))
    for path,data in [(OUT/'training_manifest.csv',trained),(OUT/'checkpoints_manifest.csv',training),
                      (summary/'training_summary.csv',trained),(summary/'checkpoint_runs.csv',checkpoint),
                      (summary/'learning_summary.csv',checkpoint_summary),(summary/'reward_dev_summary.csv',scores),
                      (summary/'all_runs.csv',main),(summary/'training_reward_components.csv',parts),
                      (summary/'pressure_sensitivity.csv',[r for r in scores if r['method'].startswith(('SIGNED','ABS')) or r['method'] in (BASELINE,'PPO-QPN')])]:
        csv(path,data)
    csv(summary/'hyperparameter_summary.csv',[{'parameter':key,'value':str(v),
          'basis':'historical frozen protocol, not tuned in this study'} for key,v in pilot['hyperparameters'].items()])
    plot(summary,scores,checkpoint_summary)
    text(summary/'STEP_5_49_REPORT_RU.md',f"# Обучение скорректированных моделей\n\nПроверено {len(models)} моделей и {n} уникальных оценок. Для проверки на следующем этапе выбран {selected['selected']['method']} на наборе разработки. Данные прежнего пилота не содержат полного журнала потерь, CPU и RAM. Выбор не является подтверждением превосходства.\n")
    text(summary/'STEP_5_49_REPORT_VI.md',f"# Huấn luyện corrected\n\nĐã kiểm tra {len(models)} mô hình và {n} lượt đánh giá duy nhất. Ứng viên dev là {selected['selected']['method']}. Một số checkpoint pilot tái sử dụng không có đầy đủ loss, CPU và RAM. Kết quả chọn dev chưa xác nhận ưu thế.\n")
    c.finish(STEP,{'status':'PASS_WITH_LIMITATIONS','models':len(models),'reused_models':len(reused),
                   'runs':n,'pilot_losses_missing_for_reused':True,'plan_sha':digest})


def audit():
    data=c.require(STEP)
    return all(c.sha(c.ROOT/k)==v for k,v in data['outputs'].items())
