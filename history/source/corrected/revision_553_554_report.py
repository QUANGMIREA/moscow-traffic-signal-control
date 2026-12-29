"""Analysis and publication for complete, paired new-test grids."""
from collections import defaultdict
from statistics import mean, stdev
from pathlib import Path
import math
import zipfile

import numpy as np
import corrected_549_core as c


def report(stage,number,rows,plan):
    from run_revision_553_554 import table, METRICS, NAMES53, NAMES54, FINAL
    methods=NAMES53 if number==53 else NAMES54
    grouped=defaultdict(list)
    unique=set()
    for r in rows:
        key=(r['method'],r['seed'],r['demand'],r['scale'])
        c.need(key not in unique,'Duplicate final cell')
        unique.add(key)
        grouped[r['method'],r['demand'],r['scale']].append(r)
    for m in methods:
        for d in FINAL:
            for x in c.SCALES:
                c.need({r['seed'] for r in grouped[m,d,x]}==({0} if m=='MP' else set(c.SEEDS)), 'Missing scenario/seed')
    def scenario(method,demand,scale,metric):
        return mean(r[metric] for r in grouped[method,demand,scale])
    summary=[]
    for m in methods:
        for x in (*c.SCALES,0):
            scales=c.SCALES if not x else (x,)
            summary.append({'method':m,'scale':x,'vehicles':328*x if x else 'all_equal_weight',
                **{k:mean(scenario(m,d,s,k) for d in FINAL for s in scales) for k in METRICS}})
    table(stage/'all_runs.csv',rows)
    table(stage/'summary_by_demand.csv',summary)
    family=plan['statistics'][f'family{number}']
    bootstrap=np.random.default_rng(plan['statistics']['bootstrap_seed']).integers(0,20,size=(20000,20))
    stats=[]
    for x in (*c.SCALES,0):
        scales=(x,) if x else c.SCALES
        for metric in METRICS:
            subset=[]
            for a,b in family:
                def v(m,d): return mean(scenario(m,d,s,metric) for s in scales)
                if a=='interaction':
                    diff=np.array([(v('multi_172800',d)-v('multi_57600',d))-(v('nominal_172800',d)-v('nominal_57600',d)) for d in FINAL])
                    refs=None
                else:
                    diff=np.array([v(a,d)-v(b,d) for d in FINAL])
                    refs=mean(v(b,d) for d in FINAL)
                point=float(diff.mean())
                low,high=np.quantile(diff[bootstrap].mean(axis=1),[.025,.975])
                neg=int((diff < -1e-10).sum()); pos=int((diff > 1e-10).sum())
                n=neg+pos
                p=min(1.,2*sum(math.comb(n,k) for k in range(min(neg,pos)+1))/2**n) if n else 1.
                sd=stdev(diff)
                higher=metric in ('cohort_completion_pct','all_completion_pct','cohort_completed','arrived','throughput_per_hour','mean_green_s','median_green_s')
                subset.append({'method':a,'reference':b,'metric':metric,'scale':x,'n_scenarios':20,
                    'mean_difference':point,'CI95_low':float(low),'CI95_high':float(high),
                    'paired_standardized_effect':point/sd if sd else None,
                    'relative_difference_pct':100*point/refs if refs else None,
                    'wins':pos if higher else neg,'ties':20-n,'losses':neg if higher else pos,'p_raw':p,
                    'hypothesis':'primary' if metric=='lower_bound_s' and x==0 else 'exploratory'})
            adjusted=c.core.common.statistics.holm([r['p_raw'] for r in subset])
            stats.extend({**r,'p_holm':p} for r,p in zip(subset,adjusted))
    table(stage/'paired_statistics.csv',stats)
    if number==54:
        table(stage/'budget_interaction.csv',[r for r in stats if r['method']=='interaction'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def chart(name,metrics):
        fig,axs=plt.subplots(1,len(metrics),figsize=(6*len(metrics),4),squeeze=False)
        for ax,(metric,ylabel) in zip(axs[0],metrics):
            for m in methods:
                selected=[r for r in summary if r['method']==m and r['scale']]
                ax.plot([r['vehicles'] for r in selected],[r[metric] for r in selected],'o-',label=m)
            ax.set(xlabel='Плановое количество ТС',ylabel=ylabel)
            ax.grid(alpha=.2)
        axs[0,0].legend(fontsize=8); fig.tight_layout()
        fig.savefig(stage/name,dpi=300); plt.close(fig)
    if number==53:
        chart('figure_switching_tradeoff_RU.png',[('lower_bound_s','Нижняя граница времени поездки, с'),('switches_per_agent_hour','Переключений на объект в час')])
        chart('figure_switching_metrics_RU.png',[('cohort_completion_pct','Завершённые поездки, %'),('median_green_s','Медианная длительность зелёной фазы, с'),('teleports','Телепортации')])
    else:
        chart('figure_budget_comparison_RU.png',[('lower_bound_s','Нижняя граница времени поездки, с'),('cohort_completion_pct','Завершённые поездки, %')])
        curves=c.csv_read(stage/'training_learning_curves.csv')
        fig,ax=plt.subplots(figsize=(8,4))
        for mode in ('nominal','multi'):
            g=defaultdict(list)
            for r in curves:
                if r['method']==mode: g[int(r['transitions'])].append(float(r['reward_corrected'])/float(r['samples']))
            ax.plot(sorted(g),[mean(g[t]) for t in sorted(g)],label=mode)
        ax.set(xlabel='Переходы (суммарно по агентам)',ylabel='Среднее вознаграждение за эпизод')
        ax.legend(); fig.tight_layout(); fig.savefig(stage/'figure_budget_learning_RU.png',dpi=300); plt.close(fig)
    primary=[r for r in stats if r['hypothesis']=='primary']
    text=f'# Bước 5.{number}\n\nPASS. Đủ {len(rows)} lượt final, 20 kịch bản độc lập theo seed, mỗi mức nhu cầu có trọng số bằng nhau. Tất cả chuyến chưa hoàn tất và teleport được giữ trong T_LB.\n\n'
    for r in primary:
        text+=f"- {r['method']} so với {r['reference']}: chênh lệch {r['mean_difference']:.2f} s, CI 95% [{r['CI95_low']:.2f}, {r['CI95_high']:.2f}], p Holm={r['p_holm']:.5g}.\n"
    (stage/'README_VI.md').write_text(text,encoding='utf8')
    outputs={p.name:c.sha(p) for p in stage.iterdir() if p.is_file() and p.name!='audit.json'}
    c.put(stage/'audit.json',{'status':'PASS','final_expected':len(rows),'final_actual':len(rows),'missing':0,
          'independent_scenarios':20,'technical_attempt_failures':sum(c.read(p)['exit_code']!=0 for p in stage.glob('attempts/*/attempt.json')),
          'outputs':outputs})


def package(base):
    from run_revision_553_554 import table
    sections=[]
    for n in (53,54):
        stage=base/f'step_5_{n}'
        c.need(c.read(stage/'audit.json')['status']=='PASS','Incomplete analysis')
        stats=c.csv_read(stage/'paired_statistics.csv')
        lines=[]
        for r in stats:
            if r['hypothesis']=='primary':
                lines.append(f"- {r['method']} – {r['reference']}: {float(r['mean_difference']):.2f} с, 95%-й ДИ [{float(r['CI95_low']):.2f}; {float(r['CI95_high']):.2f}], p Холма = {float(r['p_holm']):.5g}.")
        sections.append('\n'.join(lines))
    paper='# Предложения для рукописи\n\n## Аннотация\n\nПроведены два дополнительных эксперимента на 20 новых реализациях спроса, пяти уровнях нагрузки и пяти начальных состояниях обучения.\n\n## 4.3. Бюджет обучения\n\n'+sections[1]+'\n\n## 4.5. Ограничение переключений\n\n'+sections[0]+'\n\n## Заключение\n\nРезультаты относятся к исследованной сети и заданным бюджетам. Статистически значимыми считаются заранее заданные сопоставления T_LB с p Холма < 0,05.\n\nТаблицы: summary_by_demand.csv, paired_statistics.csv, budget_interaction.csv. Рисунки: figure_switching_tradeoff_RU.png, figure_switching_metrics_RU.png, figure_budget_learning_RU.png, figure_budget_comparison_RU.png.\n'
    (base/'PAPER_UPDATE_RU.md').write_text(paper,encoding='utf8')
    raw=[]
    for stage in (base/'step_5_53',base/'step_5_54'):
        for p in stage.rglob('*'):
            if p.is_file(): raw.append({'path':c.core.rel(p),'sha256':c.sha(p),'bytes':p.stat().st_size})
    table(base/'raw_artifacts_manifest.csv',raw)
    archive=base/'Research_Steps_5_53_5_54_Final.zip'
    tmp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in base.rglob('*'):
            if p.is_file() and p not in (tmp,archive) and not any(part.startswith('preflight_revision_') for part in p.relative_to(base).parts) and not any(part in ('models','attempts','final','diagnostic','development','tuning_dev','smoke_train','smoke_eval','calibration') for part in p.relative_to(base).parts):
                if p.suffix in ('.md','.csv','.json','.png','.xml','.log') and p.name!='runner.lock': z.write(p,p.relative_to(base))
        for p in (c.ROOT/'tests').glob('*553_554*'):
            if p.suffix in ('.py','.ps1'): z.write(p,'source/'+p.name)
    with zipfile.ZipFile(tmp) as z: c.need(z.testzip() is None,'ZIP CRC failure')
    tmp.replace(archive)
    (base/(archive.name+'.sha256')).write_text(c.sha(archive)+'  '+archive.name+'\n',encoding='utf8')
