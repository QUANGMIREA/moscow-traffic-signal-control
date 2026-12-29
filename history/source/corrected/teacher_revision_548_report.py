"""Validated summaries and reproducibility bundle for step 5.48."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZIP_DEFLATED, ZipFile

import teacher_revision_later as core

METRICS=('lower_bound_s','cohort_completion_pct','teleports','unfinished','mean_queue_component',
         'throughput_vehicles_per_hour','weighted_penalty','penalty_activation_rate')


def pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def threshold_plot(rows,target):
    p=target/'threshold_activation_RU.png'
    if p.exists():
        return
    plt=pyplot()
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,signal,title in zip(axes,('occ','queue'),('Занятость полосы','Нормированная очередь')):
        for scale in (4,5,6):
            by=defaultdict(list)
            for r in rows:
                if r['signal']==signal and r['scale']==scale:
                    by[r['kappa']].append(r['decision_activation'])
            ax.plot(sorted(by),[100*mean(by[k]) for k in sorted(by)],'o-',label=str(328*scale))
        ax.set(title=title,xlabel='Порог κ',ylabel='Доля решений со штрафом, %')
        ax.legend(title='Плановые ТС')
    fig.tight_layout()
    fig.savefig(p,dpi=300)
    plt.close(fig)


def write_text(path,s):
    if not path.exists():
        with path.open('x',encoding='utf-8') as f:
            f.write(s)


def ensure_csv(path,rows):
    if not path.exists():
        core.csv_write(path,rows)


def aggregate(rows,plan):
    cells=defaultdict(list)
    for r in rows:
        cells[r['arm'],r['scale']].append(r)
    summaries=[]
    for arm,scale in product(plan['variants'],plan['scales']):
        data=cells[arm,scale]
        core.need(len(data)==30,'Incomplete arm/scale')
        summaries.append({'arm':arm,'scale':scale,'runs':len(data),
                           **{name:mean(r[name] for r in data) for name in METRICS},
                           'T_LB_SD_s':stdev(r['lower_bound_s'] for r in data),
                           'seed_means_T_LB_s':'|'.join(f"{seed}:{mean(r['lower_bound_s'] for r in data if r['seed']==seed):.6f}"
                                                       for seed in plan['training_seeds'])})
    ix={(r['arm'],r['scale'],r['demand'],r['seed']):r for r in rows}
    pairs=[]
    for arm,scale,demand in product(('B','C','D'),plan['scales'],plan['dev_seeds']):
        a,b=([ix[k,scale,demand,seed] for seed in plan['training_seeds']] for k in (arm,'A'))
        pairs.append({'arm':arm,'reference':'A','scale':scale,'demand':demand,'seeds':len(a),
                      **{f'delta_{k}':mean(x[k]-y[k] for x,y in zip(a,b,strict=True)) for k in METRICS}})
    return summaries,pairs


def compare_plot(summaries,dest,language):
    plt=pyplot()
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for arm in ('A','B','C','D'):
        rows=[r for r in summaries if r['arm']==arm]
        for ax,metric in zip(axes,('lower_bound_s','cohort_completion_pct')):
            ax.plot([328*r['scale'] for r in rows],[r[metric] for r in rows],'o-',label=arm)
    titles={'RU':('Плановое число автомобилей','Нижняя граница времени поездки, с','Завершение поездок, %'),
            'VI':('Số xe theo kế hoạch','Cận dưới thời gian chuyến đi, giây','Tỷ lệ hoàn tất, %')}
    xlabel,t1,t2=titles[language]
    for ax,title in zip(axes,(t1,t2)):
        ax.set(xlabel=xlabel,ylabel=title)
        ax.legend()
    fig.tight_layout()
    p=dest/f'pilot_comparison_{language}.png'
    if not p.exists():
        fig.savefig(p,dpi=300)
    plt.close(fig)


def publish(manifest,training,runs,plan,digest,out):
    expected={(arm,s,d,x) for arm,s,d,x in product(plan['variants'],plan['training_seeds'],
                                                  plan['dev_seeds'],plan['scales'])}
    actual={(r['arm'],r['seed'],r['demand'],r['scale']) for r in runs}
    core.need(actual==expected and len(actual)==len(runs)==360 and len(manifest)==72,'Final grid mismatch')
    descriptions={'A':'QN','B':'ABS','C':'SP-OCC','D':'SP-QUEUE'}
    flat=[{k:v for k,v in r.items() if k!='variant'}|{'reward_config':str(r['variant'])} for r in runs]
    summaries,pairs=aggregate(runs,plan)
    for name,lst in [('training_manifest',manifest),('training_reward_components',training),('all_runs',flat),
                     ('pilot_summary',summaries),('paired_differences',pairs)]:
        ensure_csv(out/f'{name}.csv',lst)
    for lang in ('RU','VI'):
        compare_plot(summaries,out,lang)
    selection=core.read(out/'threshold_selection.json')['signals']
    stats=defaultdict(lambda:[0,0])
    for r in training:
        stats[r['arm']][0]+=int(r['active_penalty_samples'])
        stats[r['arm']][1]+=int(r['samples'])
    active={a:stats[a][0]/stats[a][1] for a in descriptions}
    core.need(active['A']==active['B']==0.,'Nonzero weighted penalty in unpenalized control')
    lines=['| Arm | Scale | T_LB, s | Completion, % | Teleports/run | Penalty activation |',
           '|---|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"| {r['arm']} {descriptions[r['arm']]} | {r['scale']} | {r['lower_bound_s']:.3f} | "
                     f"{r['cohort_completion_pct']:.2f} | {r['teleports']:.3f} | {r['penalty_activation_rate']:.3%} |")
    table='\n'.join(lines)
    occ=selection['occ']['selected']
    q=selection['queue']['selected']
    finding_ru='\n'.join(f"- {a} − A при масштабе {scale}: Δ T_LB = " +
                         f"{mean(x['delta_lower_bound_s'] for x in pairs if x['arm']==a and x['scale']==scale):+.3f} с." for a,scale in product(('B','C','D'),plan['scales']))
    finding_vi='\n'.join(f"- {a} − A tại scale {scale}: Δ T_LB = " +
                         f"{mean(x['delta_lower_bound_s'] for x in pairs if x['arm']==a and x['scale']==scale):+.3f} giây." for a,scale in product(('B','C','D'),plan['scales']))
    narrative_ru=f"""# 5.48 · Калибровка и пилотное обучение

Двенадцать моделей 36D обучены с нуля, каждая на 57 600 переходах. Проверены 72 контрольные точки и 360 запусков на наборе разработки 85501–85510. Масштабы 4, 5 и 6 соответствуют 1312, 1640 и 1968 плановым автомобилям. В 40D проверена интеграция среды. Тест 950xx не открывался.

На этапе калибровки MP выполнено 6 запусков. Выбраны κ_occ={occ['kappa']} и κ_queue={q['kappa']}. Частоты активации при высокой нагрузке составили {occ['high_load_activation']:.3%} и {q['high_load_activation']:.3%}. Положительный штраф наблюдался в {active['C']:.3%} решений обучения C и {active['D']:.3%} решений обучения D. Используется λ=0,10. Для B значение β=0,05 является исходным параметром пилота.

{table}

{finding_ru}

Разности описательные, по одним и тем же seed спроса и трём seed обучения. Вознаграждения разных функций не сравниваются по величине. T_LB включает незавершённые поездки с горизонтом 4200 с. Телепортации включены. Следующий этап требует отдельного решения после обзора данных.
"""
    narrative_vi=f"""# 5.48 · Hiệu chuẩn và huấn luyện pilot

Đã huấn luyện mới 12 mô hình 36D, mỗi mô hình 57.600 agent transitions. Audit xác minh 72 checkpoint và 360 lượt đánh giá trên tập dev 85501–85510. Scale 4, 5 và 6 tương ứng 1.312, 1.640 và 1.968 xe theo kế hoạch. Môi trường 40D đã qua smoke test tích hợp. Tập 950xx không được mở.

Sáu lượt MP dùng để hiệu chuẩn. Ngưỡng chọn trước huấn luyện là κ_occ={occ['kappa']} và κ_queue={q['kappa']}, với tỷ lệ kích hoạt ở tải cao tương ứng {occ['high_load_activation']:.3%} và {q['high_load_activation']:.3%}. Trong huấn luyện, penalty dương xuất hiện ở {active['C']:.3%} quyết định của C và {active['D']:.3%} quyết định của D. Hai nhánh dùng λ=0,10. β=0,05 của B là giá trị tham chiếu pilot.

{table}

{finding_vi}

Các chênh lệch là mô tả trên cùng seed nhu cầu và ba seed huấn luyện. Báo cáo dùng T_LB tính cả hành trình chưa hoàn tất với chân trời 4.200 giây và giữ các lượt có teleport. Giá trị reward của các hàm khác nhau không được dùng để xếp hạng. 5.49 chờ duyệt riêng.
"""
    for lang,text in [('RU',narrative_ru),('VI',narrative_vi)]:
        write_text(out/f'STEP_5_48_REPORT_{lang}.md',text)
    write_text(out/'occupancy_queue_analysis_RU.md',f"""# Занятость, очередь и движения

Калибровка использует шесть прогонов MP на двух реализациях разработки при трёх уровнях спроса. В таблице threshold_calibration.csv приведены квантильный профиль, частота активных полос и решений, средний и максимальный штраф, связь с альтернативным сигналом, прибытиями сети и телепортациями. Таблица threshold_rare_signals.csv выделяет страты с долей менее 1%. Корреляции описательные, измерения сети повторяются для нескольких агентов одного решения. Занятость и очередь представляют прокси, а непосредственное распространение подпора не измерялось.

Для κ_occ={occ['kappa']} и κ_queue={q['kappa']} правило содержит условие встречного сигнала и целевой диапазон активации. Переход к запасному правилу для occupancy: {selection['occ']['fallback']}; для queue: {selection['queue']['fallback']}. Частота активации на траекториях MP не гарантирует такую же частоту при обучении PPO.
""")
    if not (out/'STEP_5_49_PROPOSED_PLAN.json').exists():
        core.write(out/'STEP_5_49_PROPOSED_PLAN.json',{'status':'PROPOSED_REVIEW_REQUIRED','run_automatically':False,
                   'requirements':['Review paired dev differences and effects on completion and teleports',
                                   'Inspect penalty activation and sensitivity by model seed',
                                   'Freeze methods, error criteria and new independent test seeds only after review'],
                   'prior_950xx':'legacy results only','selected_for_final':None})
    if not (out/'FINAL_AUDIT.json').exists():
        core.write(out/'FINAL_AUDIT.json',{'status':'COMPLETE','pilot_plan_sha':digest,'models':12,'checkpoints':72,
                    'evaluations':360,'calibration_runs':6,'tripinfo_recomputed':True,'trained_corrected':True,
                    'training_penalty_activation':active,'training_budget_per_model':57600,
                    'final_test_accessed':False,'step_5_49_started':False})
    p=out/'Step_5_48_Corrected_Reward_Pilot.zip'
    files=[f for f in out.iterdir() if f.is_file() and f.name not in (p.name,'manifest.sha256')]
    files += list((out/'inputs').glob('*.xml'))
    files += list((out/'calibration').glob('*/*.csv.gz'))
    files += list((out/'calibration').glob('*/result.json'))
    files += list((out/'models').glob('*/model.json'))
    files += list((out/'smoke').glob('*/*.json'))
    files += [Path(__file__), core.ROOT/'tests/corrected_research_env_v6.py',
              core.ROOT/'tests/step_5_48_corrected_pilot.py',core.ROOT/'tests/resume_step_5_48.ps1']
    entries={f.relative_to(out).as_posix() if out in f.parents else core.rel(f):f for f in files}
    hash_lines=''.join(f'{core.sha(f)}  {name}\n' for name,f in sorted(entries.items()))
    if not (out/'manifest.sha256').exists():
        write_text(out/'manifest.sha256',hash_lines)
    if not p.exists():
        stage=core.common.stage(out,'archive')/p.name
        with ZipFile(stage,'x',ZIP_DEFLATED) as z:
            for name,f in entries.items():
                z.write(f,name)
            z.write(out/'manifest.sha256','manifest.sha256')
        with ZipFile(stage) as z:
            core.need(z.testzip() is None,'ZIP CRC failure')
        stage.rename(p)
    print(p,flush=True)
