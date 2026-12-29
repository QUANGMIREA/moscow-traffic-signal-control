"""Run only 5.53, reusing the locked 5.53 development and training artifacts."""
import json
import os
from itertools import product
from pathlib import Path
from statistics import mean
import traceback
import uuid
import zipfile

import psutil
import corrected_549_core as c
import run_revision_553_554 as r
from revision_553_554_report import report

BASE, STAGE = r.BASE, r.S53


def package():
    audit = c.read(STAGE/'audit.json')
    c.need(audit['status']=='PASS', 'Step 5.53 audit incomplete')
    stats = c.csv_read(STAGE/'paired_statistics.csv')
    primary = [v for v in stats if v['hypothesis']=='primary']
    lines = [f"- {v['method']} – {v['reference']}: {float(v['mean_difference']):.2f} с, "
             f"95%-й ДИ [{float(v['CI95_low']):.2f}; {float(v['CI95_high']):.2f}], "
             f"p Холма = {float(v['p_holm']):.5g}." for v in primary]
    text = ('# Предложения для рукописи\n\n## Аннотация\n\n'
            'Проверено влияние ограничений переключения фаз на новой выборке из 20 реализаций спроса '
            'при пяти уровнях нагрузки и пяти начальных состояниях обучения PPO.\n\n'
            '## 4.3. Бюджет обучения\n\n'
            'Дополнительная проверка бюджета обучения (5.54) исключена из текущего объёма исследования.\n\n'
            '## 4.5. Ограничение переключений\n\n'+'\n'.join(lines)+
            '\n\n## Заключение\n\n'
            'Выводы ограничены исследованной сетью, заданными ограничениями и бюджетом обучения. '
            'Статистическая значимость оценена по заранее заданным сравнениям T_LB с поправкой Холма.\n\n'
            'Таблицы: summary_by_demand.csv, paired_statistics.csv. '
            'Рисунки: figure_switching_tradeoff_RU.png, figure_switching_metrics_RU.png.\n')
    (BASE/'PAPER_UPDATE_5_53_RU.md').write_text(text, encoding='utf8')
    raw = [{'path':c.core.rel(p),'sha256':c.sha(p),'bytes':p.stat().st_size}
           for p in STAGE.rglob('*') if p.is_file()]
    r.table(BASE/'raw_artifacts_5_53_manifest.csv',raw)
    archive=BASE/'Research_Step_5_53_Final.zip'
    tmp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in STAGE.iterdir():
            if p.is_file():
                z.write(p,p.relative_to(BASE))
        for name in ('PRECOMMITMENT.json','SCOPE_5_53_ONLY.json','preflight.json','resource_pilot.json',
                     'route_disjointness.json','real_observation_occupancy.csv','PAPER_UPDATE_5_53_RU.md',
                     'raw_artifacts_5_53_manifest.csv','progress.log'):
            p=BASE/name
            if p.is_file(): z.write(p,name)
        for folder in ('occupancy_probe','new_test_routes'):
            for p in (BASE/folder).rglob('*'):
                if p.is_file(): z.write(p,p.relative_to(BASE))
        for pattern in ('*553_554*.py','*553_only*'):
            for p in (c.ROOT/'tests').glob(pattern):
                if p.suffix in ('.py','.ps1'): z.write(p,'source/'+p.name)
    with zipfile.ZipFile(tmp) as z:
        c.need(z.testzip() is None,'ZIP CRC failure')
    tmp.replace(archive)
    (BASE/(archive.name+'.sha256')).write_text(c.sha(archive)+'  '+archive.name+'\n',encoding='utf8')


def execute():
    plan=c.read(BASE/'PRECOMMITMENT.json')
    c.validate_sources(plan)
    digest=c.sha(BASE/'PRECOMMITMENT.json')
    scope={'requested_steps':[53],'cancelled_steps':[54],'original_precommitment_sha':digest,
           'reason':'User narrowed scope before final testing. All 5.53 configurations, seeds, hypotheses and development results retained.',
           'runner_sha':c.sha(Path(__file__)),
           'resume_script_sha':c.sha(c.ROOT/'tests/resume_revision_553_only.ps1'),
           'final_expected':2100,'final_archive':'Research_Step_5_53_Final.zip'}
    c.put(BASE/'SCOPE_5_53_ONLY.json',scope)
    r.preflight()
    dev_all=c.split_routes(c.step(49)/'development_routes',c.DEV,'corrected_dev')
    dev={d:dev_all[d] for d in r.DEV}
    models=c.read(c.step(49)/'model_registry.json')
    diag_models={seed:c.verify_model(models[f'PPO-QN:{seed}'],c.config()) for seed in c.SEEDS}
    diag_cfg={f'diagnostic_min{m}':r.config(minimum=m) for m in (10,15,20)}
    diag={(label,s):diag_models[s] for label,s in product(diag_cfg,c.SEEDS)}
    sm=r.model(STAGE,'min20_penalty_smoke',11,r.config(minimum=20,penalty=.05),digest,True)
    smoke_log=c.csv_read(c.checked_path(sm['training_log']))
    c.need(sum(float(v['switch_penalty']) for v in smoke_log)>0,'Training switch penalty did not activate')
    smoke_result=r.evaluate(STAGE,'smoke_eval','smoke',11,r.DEV[0],4,dev[r.DEV[0]],
                            r.config(minimum=20,penalty=.05),sm['checkpoints'][-1],digest)
    c.need(smoke_result['actual_switches']>0,'No actual switch in smoke')
    diag_rows=r.grid(STAGE,'diagnostic',diag_cfg,diag,dev,digest,(2,4,6),53)
    r.table(STAGE/'switching_audit.csv',diag_rows)
    tune=plan['tuning_configurations']
    base53=plan['base53']
    models_t=r.train_grid(STAGE,tune,digest,53)
    tune_rows=r.grid(STAGE,'tuning_dev',tune,models_t,dev,digest,(2,4,6),53)
    r.table(STAGE/'tuning_results.csv',tune_rows)
    selected=min(tune,key=lambda a:(mean(v['lower_bound_s'] for v in tune_rows if v['method']==a),tune[a]['lambda_switch']))
    c.put(STAGE/'lambda_selection.json',{'selected':selected,'development_only':True,
          'means':{a:mean(v['lower_bound_s'] for v in tune_rows if v['method']==a) for a in tune}})
    models_53=r.train_grid(STAGE,base53,digest,53)
    models_53.update({('penalty',s):models_t[selected,s] for s in c.SEEDS})
    configs53={**base53,'penalty':tune[selected],'MP':c.config(algorithm='MP')}
    r.training_logs(STAGE,{**models_53,**models_t},list(models_53)+list(models_t))
    c.put(STAGE/'frozen_plan.json',{'precommitment':c.artifact(BASE/'PRECOMMITMENT.json'),
          'scope':c.artifact(BASE/'SCOPE_5_53_ONLY.json'),
          'configurations':configs53,'models':{f'{l}:{s}':m for (l,s),m in models_53.items()},
          'test_requests':2100,'test_seeds':list(r.FINAL),'scales':list(c.SCALES)})
    routes=r.freeze_routes()
    rows=r.grid(STAGE,'final',configs53,models_53,routes,c.sha(STAGE/'frozen_plan.json'),c.SCALES,53)
    c.need(len(rows)==2100,'Incomplete 5.53 test grid')
    report(STAGE,53,rows,plan)
    r.status(53,'audit',2100,2100,state='PASS')
    package()
    r.status(53,'complete',2100,2100,detail='5.54 cancelled by user; 5.53 ZIP ready',state='COMPLETE')


if __name__=='__main__':
    lock=BASE/'runner.lock'
    if lock.exists():
        owner=c.read(lock)
        c.need(not psutil.pid_exists(owner['pid']),'Runner lock owner alive')
        lock.rename(BASE/f'runner.interrupted.{uuid.uuid4().hex}.json')
    with lock.open('x',encoding='utf8') as f: json.dump({'pid':os.getpid()},f)
    try: execute()
    except Exception as e:
        traceback.print_exc()
        r.save(BASE/'blocker_5_53.json',{'exception':repr(e),'traceback':traceback.format_exc()})
        last=c.read(BASE/'pipeline_status.json')
        r.status(53,'blocked',last['completed'],last['total'],str(e),state='PARTIAL')
        raise
    finally: lock.unlink()
