"""Evidence tables, figures, bilingual reports and ZIP for the completed corrected series."""
from collections import defaultdict
from pathlib import Path
import math
import shutil
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


def write_text(path,s):
    if not path.exists():
        with path.open('x',encoding='utf-8') as f:
            f.write(s)


def ensure_csv(c,path,rows):
    if not path.exists():
        c.csv_write(path,rows)


def figures(c,figures,tables):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','svg'):
            p=figures/f'{name}_RU.{ext}'
            if not p.exists():
                fig.savefig(p,dpi=300)
        plt.close(fig)

    fig,ax=plt.subplots(figsize=(11,3))
    parts=['SUMO / TraCI','Локальные признаки,\nсоседи и выходы','Общая политика\nMaskablePPO','Маска и фазы']
    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    ax.set_axis_off()
    for i,part in enumerate(parts):
        x=.12+i*.25
        ax.text(x,.5,part,ha='center',va='center',bbox=dict(boxstyle='round',fc='#edf4f8',ec='#37627d'))
        if i:
            ax.annotate('',xy=(x-.10,.5),xytext=(x-.15,.5),arrowprops=dict(arrowstyle='->'))
    save(fig,'01_architecture')
    import sumolib
    net=sumolib.net.readNet(str(c.core.expanded.NET))
    fig,ax=plt.subplots(figsize=(6,6))
    for edge in net.getEdges():
        xy=np.asarray(edge.getShape())
        if len(xy):
            ax.plot(xy[:,0],xy[:,1],color='#999999',lw=.45)
    for label,tls in c.core.expanded.TLS.items():
        x,y=net.getNode(tls).getCoord()
        ax.scatter(x,y,color='#008b82' if label in ('A2','A3','A4') else '#cb6726',s=14)
        ax.text(x,y,label,fontsize=7)
    ax.set_aspect('equal')
    ax.set(xlabel='Координата x, м',ylabel='Координата y, м')
    save(fig,'02_network')
    known=[
        (49,'learning_combined_RU.png','03_learning'),(49,'reward_comparison_RU.png','04_reward'),
        (50,'density_comparison_RU.png','06_demand'),(50,'factorial_comparison_RU.png','07_multidemand'),
        (50,'scalability_RU.png','09_scalability'),(51,'paired_CI_RU.png','10_statistics')]
    for stage,file,name in known:
        shutil.copyfile(c.step(stage)/'summary'/file,figures/f'{name}_RU.png')
    shutil.copyfile(c.step(49)/'summary/learning_combined_VI.png',figures/'03_learning_VI.png')
    detail=[
        (51,'pressure_sensitivity.csv','05_beta','method','lower_bound_s','Нижняя граница времени поездки, с'),
        (50,'neighbor_ablation.csv','08_ablation','contrast','difference','Разность нижней границы, с'),
        (52,'phase_behavior_summary.csv','11_switching','method','switch_fraction','Доля переключений'),
        (52,'failure_cases.csv','12_congestion','method','teleports','Телепортаций на запуск'),
        (52,'timing_summary.csv','13_cost','method','median_run_p95_ms','Медиана p95 контроллера, мс'),
    ]
    for step,src,name,group,metric,label in detail:
        rows=c.csv_read(c.step(step)/'summary'/src)
        agg=defaultdict(list)
        for r in rows:
            if name=='08_ablation' and r['metric']!='lower_bound_s':
                continue
            if name=='13_cost' and r['segment']!='controller_total_ns':
                continue
            if r[metric]:
                agg[r[group]].append(float(r[metric]))
        fig,ax=plt.subplots(figsize=(9,4))
        ax.bar(list(agg),list(map(mean,agg.values())),color='#347e81')
        ax.tick_params(axis='x',rotation=35)
        ax.set_ylabel(label)
        save(fig,name)
    v5=c.pilot.V5
    rows=c.csv_read(v5/'pilot_results.csv')
    fig,ax=plt.subplots(figsize=(7,4))
    for dim in ('3','7'):
        z=[r for r in rows if r['footprint']==dim]
        ax.scatter([float(r['raw_mean']) for r in z],[float(r['observation_mean_occupancy']) for r in z],
                   label=f'{dim} TLS')
    ax.set(xlabel='Сырая доля занятости',ylabel='Занятость в векторе наблюдений')
    ax.legend()
    save(fig,'14_occupancy')


def publish(c,phase,fail,timing,independent,plan,digest):
    root,summary=c.BASE,c.step(52)/'summary'
    final_reports=root/'final_reports'
    final_tables=root/'final_tables'
    final_figures=root/'final_figures'
    for d in (final_reports,final_tables,final_figures):
        d.mkdir(exist_ok=True)
    stats=c.csv_read(c.step(51)/'summary/paired_statistics.csv')
    main=next(r for r in stats if (r['method'],r['reference'],r['family'])==('D','A','main'))
    score=c.read(c.step(49)/'summary/reward_selection.json')
    audit48,audit49,audit50,audit51=(c.require(i) for i in range(48,52))
    count_models=(audit48['models']+audit49['models']-audit49['reused_models']+audit50['new_models'])
    transitions=(57600*(audit48['models']+audit49['models']-audit49['reused_models'])+1920000)
    evidence=[
        ('1',48,'corrected_environment_audit.json','implementation','feature definitions, dimensionless'),
        ('2',49,'configuration_registry.json','protocol','dimensionless reward and coefficients'),
        ('3',49,'plan.json','protocol','steps, seconds, model and demand seeds'),
        ('4',49,'summary/learning_summary.csv','development','seconds and percent'),
        ('5',50,'summary/neighbor_ablation.csv','development','seconds, percentage points and counts'),
        ('6',50,'summary/density_summary.csv','development','seconds, vehicle counts and rates'),
        ('7',51,'summary/method_by_scale.csv','final','seconds, cohort percent and counts'),
        ('8',51,'summary/paired_statistics.csv','final','seconds, block counts and probability'),
        ('9',52,'summary/timing_summary.csv','final replay benchmark','milliseconds'),
        ('10',52,'summary/phase_behavior_summary.csv','final replay diagnostics','seconds and fractions')]
    provenance=[]
    for number,n,name,split,units in evidence:
        p=c.step(n)/name
        if p.suffix=='.csv':
            shutil.copyfile(p,final_tables/f'Table_{number}_{p.name}')
            rows=c.csv_read(p)
            counts={key:sum(int(r[key]) for r in rows if r.get(key,'').isdigit())
                    for key in ('runs','training_seeds','demands','demand_blocks')}
        else:
            shutil.copyfile(p,final_tables/f'Table_{number}_{p.name}')
            counts={}
        provenance.append({'table':number,'step':f'5.{n}','data_source':c.core.rel(p),'split':split,
             'n_rows':len(rows) if p.suffix=='.csv' else None,'units':units,'sha256':c.sha(p),
             'run_count_in_source':counts.get('runs'),'training_seed_count_per_model_family':3 if n==48 else 5,
             'demand_seed_count_in_split':20 if split=='final' else 10 if split=='development' else 5 if 'replay' in split else None})
    ensure_csv(c,final_tables/'TABLE_PROVENANCE.csv',provenance)
    figures(c,final_figures,final_tables)
    claims=[]
    for j,r in enumerate(stats):
        significant=float(r['p_holm'])<.05
        claims.append({'claim_id':f'F51-{j+1:02d}','claim_ru':f"Парная разность T_LB для {r['method']} относительно {r['reference']}",
                       'value':r['mean_difference_s'],'method':r['method'],'comparator':r['reference'],
                       'split':'corrected final','sample_size':r['demand_blocks'],
                       'ci_low':r['CI95_low_s'],'ci_high':r['CI95_high_s'],'adjusted_p':r['p_holm'],
                       'source_csv':c.core.rel(c.step(51)/'summary/paired_statistics.csv'),
                       'evidence_strength':'sign test Holm adjusted below 0.05' if significant else 'descriptive',
                       'limitations':'Demand-block test conditional on fixed trained ensemble; reliability metrics separate.'})
    ensure_csv(c,final_reports/'SCIENTIFIC_CLAIMS_VERIFIED.csv',claims)
    requirements=[
        ('Динамика обучения Q-learning, DQN и PPO','5.49','learning_summary.csv','PARTIAL',
         'Для повторно использованных весов 5.48 нет полного журнала потерь, CPU и RAM.'),
        ('Давление и корректировка занятости','5.47–5.51','pressure_sensitivity.csv','COMPLETE','Прокси затора ограничены наблюдаемыми признаками.'),
        ('Пространственная абляция и изменяющийся спрос','5.50–5.51','factorial_effects.csv','COMPLETE','Одна транспортная сеть.'),
        ('Независимая статистическая проверка','5.51','paired_statistics.csv','COMPLETE','Интервалы условны на фиксированных моделях.'),
        ('Поведение MP, телепортации и заторы','5.52','failure_cases.csv','PARTIAL',
         'Диагностика описательная. Не все предупреждения сопоставлены с состоянием автомобиля и полосы.'),
        ('Вычислительные затраты','5.52','timing_summary.csv','COMPLETE','Измерения на одном компьютере.'),
    ]
    ensure_csv(c,final_reports/'TEACHER_REQUIREMENTS_COMPLIANCE.csv',
               ({'requirement_ru':a,'step':b,'evidence':d,'status':e,'limitations':f,
                 'source':'Step 5.39–5.46 handoff and 5.49–5.52 specification, not a verbatim Word comment'}
                for a,b,d,e,f in requirements))
    write_text(final_reports/'TEACHER_REQUIREMENTS_COMPLIANCE_RU.md',
               '# Соответствие замечаниям\n\nСписок сопоставлен с предоставленным планом работ и архивом предыдущей редакции. В проверенных версиях Word отдельные встроенные комментарии отсутствуют. Исходная рукопись не изменялась.\n\n'+
               '\n'.join(f'- {a} ({b}) · {e}. {f}' for a,b,d,e,f in requirements)+'\n')
    ru=f"""# Итоговый отчёт скорректированной серии

После аудита Lane API признаки занятости для 36D/40D рассчитываются из доли. Калибровка и подбор R* ({score['selected']['method']}) выполнены на разработке. Суммарно обучено {count_models} новых моделей, {transitions:,} переходов. Для 5.49 повторно использовано {audit49['reused_models']} совместимых моделей 5.48. Обучение использует общую архитектуру, маски допустимых действий и сохраняет журналы по реальным контрольным точкам.

В 5.49 получены кривые обучения и чувствительность к давлению, в 5.50 факторный эксперимент и оценки трёх и семи агентов. Результаты разработки и независимой проверки приведены в отдельных таблицах.

Независимая выборка содержит 20 новых сценариев и {audit51['unique_final_runs']} уникальных запусков. D − A по T_LB = {float(main['mean_difference_s']):+.3f} с, 95%-й ДИ [{float(main['CI95_low_s']):.3f}, {float(main['CI95_high_s']):.3f}], p Холма = {float(main['p_holm']):.5g}. Вместе с T_LB следует учитывать долю завершения, телепортации и незавершённые поездки. T_LB включает все технически корректные запуски.

В 5.52 оценены расхождения действий с MP в том же состоянии, очереди и занятость после действия, вычислительные задержки и память. Диагностика не устанавливает причинность. Независимо повторено {len(independent)} заранее выбранных запусков, совпадений по указанным детерминированным показателям {sum(r['deterministic_match'] for r in independent)}. Подтверждение на других дорожных сетях и в дорожной эксплуатации отсутствует.
"""
    vi=f"""# Báo cáo nghiên cứu corrected

Sau kiểm toán Lane API, các đặc trưng occupancy trong 36D/40D dùng đơn vị tỷ lệ. Hiệu chuẩn và chọn ứng viên R* ({score['selected']['method']}) thực hiện trên dev. Tổng cộng có {count_models} mô hình huấn luyện mới và {transitions:,} agent transitions. Bước 5.49 tái sử dụng {audit49['reused_models']} mô hình tương thích từ 5.48.

Bước 5.49 có learning curves từ checkpoint thật và so sánh pressure. Bước 5.50 kiểm tra factorial và mở rộng 3/7 tác tử trong cùng mạng. Bảng dev và final được xuất riêng.

Tập xác nhận độc lập có 20 seed mới và {audit51['unique_final_runs']} lượt duy nhất. Hiệu D − A là {float(main['mean_difference_s']):+.3f} giây, KTC 95% [{float(main['CI95_low_s']):.3f}, {float(main['CI95_high_s']):.3f}], p Holm = {float(main['p_holm']):.5g}. Cần đọc đồng thời T_LB, hoàn tất, teleport và xe chưa đến đích. Mọi lượt hợp lệ kỹ thuật đều được tính.

5.52 so sánh quyết định PPO và MP tại cùng trạng thái, theo dõi thay đổi queue/occupancy và đo thời gian cùng bộ nhớ. Đây là phân tích mô tả, không chứng minh nhân quả. Đã chạy lại {len(independent)} lượt được chọn trước, {sum(r['deterministic_match'] for r in independent)} lượt khớp các chỉ số deterministic đã đăng ký. Bài nghiên cứu chưa xác nhận khả năng triển khai trên mạng khác hoặc trong điều kiện thực tế.
"""
    for lang,report in [('RU',ru),('VI',vi)]:
        write_text(final_reports/f'FINAL_RESEARCH_REPORT_{lang}.md',report)
    write_text(final_reports/'PAPER_REVISION_PLAN_RU.md',
       '# Обновление рукописи\n\nВ аннотации использовать результаты независимой проверки. Во введении описать границы вклада. В постановке задачи определить ограничения фаз и когорту T_LB. В методе включить вектор наблюдений, награду и маскирование. В экспериментах разделить разработку и финальную проверку. В результатах выбрать абляцию, спрос и ключевые парные сравнения. В заключении указать неблагоприятные результаты и ограничения. В доступности материалов сослаться на контрольные суммы и код. Исходный Word сохранён.\n')
    write_text(final_reports/'PAPER_REVISION_PLAN_VI.md',
       '# Cập nhật bài báo\n\nDùng kết quả độc lập cho tóm tắt. Nêu phạm vi đóng góp trong mở đầu. Phần bài toán trình bày ràng buộc pha và cohort T_LB. Phần phương pháp đưa vào đặc trưng, reward và mask. Tách dev và final trong thực nghiệm. Chọn ablation, nhu cầu và phép so sánh ghép cặp cho kết quả. Kết luận giữ phát hiện bất lợi và giới hạn. Phần dữ liệu dẫn tới mã và manifest. Bản Word gốc được giữ nguyên.\n')
    c.put(root/'FINAL_AUDIT.json',{'status':'PASS_WITH_LIMITATIONS','models_total_fresh_since_5_48':count_models,
          'training_agent_transitions':transitions,'step52_plan_sha':digest,'holdout_unique_runs':audit51['unique_final_runs'],
          'independent_repeats':independent,'interpretation':'Output integrity and a prespecified small replay sample. No whole-pipeline independent rerun.',
          'paper_word_modified':False,'original_teacher_comment_verbatim_available':False})


def archive(c):
    root=c.BASE
    target=root/'Corrected_Research_549_552_Final.zip'
    if target.exists():
        with ZipFile(target) as z:
            c.need(z.testzip() is None,'Final ZIP failed CRC')
        return
    files=[root/n for n in ('environment.json','pipeline_plan.json','FINAL_AUDIT.json')]
    for name in ('final_figures','final_tables','final_reports'):
        files+=list((root/name).glob('*'))
    for i in range(48,53):
        step=c.step(i)
        files+=[p for p in step.iterdir() if p.is_file() and p.suffix in ('.csv','.json','.md','.sha256')]
        for folder in ('summary','inputs','development_routes','independent_routes'):
            files+=[p for p in (step/folder).glob('*') if p.is_file()]
    files+=[p for p in (c.ROOT/'tests').glob('*.py') if p.name.startswith(
        ('corrected_549','run_corrected_549_552','teacher_revision_552','step_5_49','step_5_50','step_5_51','step_5_52'))]
    files+=[c.ROOT/'tests/resume_corrected_549_552.ps1',c.ROOT/'tests/corrected_research_env_v6.py']
    raw_manifest=root/'raw_artifacts_manifest.csv'
    if not raw_manifest.exists():
        records=[]
        for stage in range(48,53):
            step=c.step(stage)
            for pool in ('models','completed','runs','calibration'):
                for p in sorted((step/pool).rglob('*')):
                    if not p.is_file() or p.suffix not in ('.npz','.zip','.pt','.xml','.gz','.json'):
                        continue
                    records.append({'step':f'5.{stage}','path':c.core.rel(p),'sha256':c.sha(p),'bytes':p.stat().st_size})
        c.csv_write(raw_manifest,records)
    files.append(raw_manifest)
    entries={p.relative_to(root).as_posix() if root in p.parents else c.core.rel(p):p for p in files}
    sums=''.join(f'{c.sha(p)}  {name}\n' for name,p in sorted(entries.items()))
    manifest=root/'manifest.sha256'
    write_text(manifest,sums)
    c.need(manifest.read_text(encoding='utf-8')==sums,'Final archive manifest drift')
    stage=c.core.common.stage(root,'package')/target.name
    with ZipFile(stage,'x',ZIP_DEFLATED) as z:
        for name,p in entries.items():
            z.write(p,name)
        z.write(manifest,manifest.name)
    with ZipFile(stage) as z:
        c.need(z.testzip() is None,'Final archive CRC failure')
    stage.rename(target)
    write_text(root/'Corrected_Research_549_552_Final.zip.sha256',f'{c.sha(target)}  {target.name}\n')
    print(target,flush=True)
