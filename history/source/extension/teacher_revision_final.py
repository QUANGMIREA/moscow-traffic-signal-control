"""Build the bilingual teacher handoff only after every full step is audited."""
from __future__ import annotations

from pathlib import Path
import shutil
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import teacher_revision_later as core

COUNTS = {39:100,40:200,41:120,42:600,43:900,44:4200,45:180,46:300}
REUSE = {39:300,40:225,41:60,43:100}
TASKS = (
    ('Quan sát lân cận ở 3 và 7 tác tử','Влияние соседних наблюдений для 3 и 7 агентов'),
    ('Khả năng tổng quát khi thay đổi nhu cầu','Переносимость при изменении спроса'),
    ('Động học học tập trên cùng các mốc checkpoint','Динамика обучения на сопоставимых контрольных точках'),
    ('Triệt tiêu dấu và reward thay thế','Компенсация знаков и альтернативные награды'),
    ('Huấn luyện đa nhu cầu theo thiết kế 2×2','Многорежимное обучение и факторная схема 2×2'),
    ('Xác nhận tham số trên tập độc lập','Независимая проверка параметров'),
    ('Đối chiếu quyết định Max-Pressure và PPO','Сопоставление решений Max-Pressure и PPO'),
    ('Đo chi phí đầy đủ của chu kỳ điều khiển','Вычислительные затраты полного цикла'),
)
BIBLIOGRAPHY = """
1. Wei H., Chen C., Zheng G., Wu K., Gayah V., Xu K., Li Z. PressLight: Learning Max Pressure Control to Coordinate Traffic Signals in Arterial Network // Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. – 2019. – P. 1290–1298. – DOI: 10.1145/3292500.3330949. [Издание / Nguồn](https://pure.psu.edu/en/publications/presslight-learning-max-pressure-control-to-coordinate-traffic-si/)
2. Zhang L., Wu Q., Shen J., Lü L., Du B., Wu J. Expression might be enough: representing pressure and demand for reinforcement learning based traffic signal control // Proceedings of the 39th International Conference on Machine Learning. – 2022. – Vol. 162. – P. 26645–26654. [Издание / Nguồn](https://proceedings.mlr.press/v162/zhang22ah.html)
3. Jiang H., Li Z., Li Z., Bai L., Mao H., Ketter W., Zhao R. A General Scenario-Agnostic Reinforcement Learning for Traffic Signal Control // IEEE Transactions on Intelligent Transportation Systems. – 2024. – Vol. 25. – No. 9. – P. 11330–11344. – DOI: 10.1109/TITS.2024.3377106. [Издание / Nguồn](https://ieeexplore.ieee.org/document/10481508)
4. Müller A., Sabatelli M. Bridging the Reality Gap of Reinforcement Learning based Traffic Signal Control using Domain Randomization and Meta Learning // arXiv. – 2023. – arXiv:2307.11357. [Препринт / Bản thảo](https://arxiv.org/abs/2307.11357)
5. Stable Baselines3 Contrib. Maskable PPO // Documentation. [Документация / Tài liệu](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html)
6. Agarwal R., Schwarzer M., Castro P. S., Courville A. C., Bellemare M. G. Deep Reinforcement Learning at the Edge of the Statistical Precipice // Advances in Neural Information Processing Systems. – 2021. – Vol. 34. – P. 29304–29320. [Издание / Nguồn](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)
"""


def result_rows(status):
    data = {}
    for step, count in COUNTS.items():
        state = status[f'5.{step}']
        core.need(state['state']=='COMPLETE' and state['new_completed']==count and
                  state['verified_reuse']==REUSE.get(step,0), f'Incomplete verified grid 5.{step}')
        data[step] = core.read(core.require_summary(step))
    return data


def write_report(dest,summaries):
    selected = core.read(core.folder(42)/'summary/reward_selection.json')['selected']
    case45 = core.csv_read(core.folder(45)/'summary/paired_replays.csv')
    timing = core.csv_read(core.folder(46)/'summary/timing_summary.csv')
    p = summaries[44]['primary']
    mp = next(r for r in core.csv_read(core.folder(44)/'summary/paired_statistics.csv') if
              (r['семейство'],r['вариант'],r['база'])==('confirmatory','D','MP'))
    diagnostic = mean(float(r['разность_T_LB_с']) for r in case45)
    p95 = {r['метод']:float(r['медиана_p95_мс']) for r in timing if r['масштаб']=='4' and
           r['агентов']=='3' and r['этап']=='controller_total_ns'}
    stat_lines_ru,stat_lines_vi = [],[]
    for stat in summaries[39]['statistics']:
        n,delta,lo,hi,p_adj = (stat[k] for k in ('footprint','delta_T_LB_s','ci_low','ci_high','p_holm'))
        stat_lines_ru.append(f'- {n} агентов. QN − Q по T_LB = {delta:.3f} с, 95%-й ДИ [{lo:.3f}, {hi:.3f}], p по Холму = {p_adj:.4g}.')
        stat_lines_vi.append(f'- {n} tác tử. QN − Q theo T_LB = {delta:.3f} giây, KTC 95% [{lo:.3f}, {hi:.3f}], p Holm = {p_adj:.4g}.')
    report_ru = f"""# Итоговый отчёт о доработке исследования

## Подход и вклад

Исследование оценивает совместно используемую политику MaskablePPO в симуляции SUMO 1.28.0. Сравнение включает альтернативные награды, распределения спроса и базовые контроллеры. T_LB рассчитана для всех транспортных средств с плановым отправлением в [300, 3600). Для незавершённых поездок используется горизонт 4200 с. Телепортации включены в учёт. Выбор функции награды выполнялся на 85001–85010. Подтверждающая выборка использовала новые реализации 95001–95020.

Давление как компонент управления рассматривается в PressLight и Advanced-XLight [1–2]. Обучение с различными сценариями рассмотрено в GESA и работе по рандомизации домена [3–4]. Вклад данной работы состоит в контролируемом сравнении вариантов награды с явной проверкой компенсации знаков, одинаковым бюджетом и факторным планом на одной сети. Реализация использует маскирование MaskablePPO [5]. Условные интервалы на блоках спроса учитывают конечное число реализаций [6].

## Результаты по замечаниям

### 5.39. Наблюдения соседей

Проверено 400 оценок, из них 100 новых. Сравнение ретроспективное.
{chr(10).join(stat_lines_ru)}

### 5.40–5.41. Спрос и динамика

В 5.40 проверены 425 оценок при пяти уровнях спроса. Описательные показатели для каждого метода приведены в density_summary_5methods.csv. В 5.41 сопоставлены 180 оценок на двух маршрутах разработки, включая 60 архивных оценок PPO. Динамика построена по измеренным журналам и 60 новым контрольным точкам Q-learning/DQN.

### 5.42–5.43. Награда и факторный эксперимент

5.42 использует 600 оценок на наборе разработки и 30 вновь обученных моделей. Для дальнейшей проверки выбран вариант {selected['family']} с β={selected['beta']} и λ={selected['spillback_weight']}. В 5.43 проверены 1000 оценок для A/B/C/D. Модели C/D обучались по одному сбалансированному расписанию для данного seed. На этапах разработки сравнения имеют описательный характер.

### 5.44. Независимая оценка

FULL включает 4200 уникальных запусков. Для D − A условная парная разность T_LB составляет {p['разность_T_LB_с']:.3f} с, ДИ 95% [{p['ДИ95_низ_с']:.3f}, {p['ДИ95_верх_с']:.3f}], p по Холму = {p['p_Holm']:.4g}. Завершение изменилось на {p['завершение_пп']:.3f} п.п., телепортации на {p['телепортации']:.3f} за запуск.

Для D − MP соответствующие показатели составили {float(mp['разность_T_LB_с']):.3f} с, {float(mp['завершение_пп']):.3f} п.п. и {float(mp['телепортации']):.3f} телепортации за запуск. Общее улучшение требует рассмотрения всех трёх метрик. Пороги −1 п.п. и +0,5 телепортации описательные. Интервалы условны на фиксированных моделях и не скорректированы на множественные сравнения.

### 5.45–5.46. Решения и затраты

В 180 диагностических воспроизведениях средняя парная разность PPO-QN − MP составила {diagnostic:.3f} с. Таблицы содержат сравнение решений на одинаковом состоянии и диагностику решений только при доступности обоих действий.

В 300 последовательных измерениях собраны 248400 циклов после прогрева. При масштабе 4 и трёх агентах медиана p95 контроллера составила {p95['D']:.3f} мс для D и {p95['MP']:.3f} мс для MP. Полный цикл, действия, симуляция и оставшееся время приведены отдельно в таблицах. Отсутствие внешних датчиков и задержек сети ограничивает перенос выводов.

## Ограничения и рукопись

Новые маршруты получены из общего синтетического шаблона и не дают оценки переноса на другую сеть. Раздел метода следует дополнить определениями награды, схемой сравнения A/B/C/D и протоколом оценки. В результатах следует разместить ретроспективную серию, разработку, независимую проверку и диагностику отдельными подразделами. Сравнение моделей сопровождается результатами по завершению и телепортациям, включая неудачные эпизоды.

## Литература
{BIBLIOGRAPHY}
"""
    report_vi = f"""# Báo cáo tổng hợp chỉnh sửa nghiên cứu

## Phương pháp và đóng góp

Nghiên cứu đánh giá chính sách MaskablePPO chia sẻ tham số trên SUMO 1.28.0. T_LB tính từ giờ khởi hành dự kiến cho toàn bộ cohort [300, 3600). Xe chưa hoàn tất dùng mốc 4200 giây. Teleport vẫn được ghi nhận. Bộ seed 85001–85010 dùng cho lựa chọn reward và 95001–95020 dành cho xác nhận độc lập.

PressLight và Advanced-XLight đã nghiên cứu pressure trong điều khiển tín hiệu [1–2]. GESA và công trình domain randomization đã nghiên cứu huấn luyện trên nhiều kịch bản [3–4]. Đóng góp của nghiên cứu này là đối chiếu có kiểm soát các reward với phép kiểm tra triệt tiêu dấu, ngân sách bằng nhau và thiết kế nhân tố trên cùng mạng. Điều kiện hành động dùng MaskablePPO [5]. Khoảng tin cậy ghép theo block nhu cầu để phản ánh số hữu hạn các kịch bản [6].

## Kết quả theo góp ý

### 5.39. Quan sát lân cận

Đã kiểm tra 400 lượt, gồm 100 lượt mới. Đây là phân tích hồi cứu.
{chr(10).join(stat_lines_vi)}

### 5.40–5.41. Nhu cầu và động học học tập

Bước 5.40 kiểm tra 425 lượt ở năm mức nhu cầu. Bảng density_summary_5methods.csv ghi các chỉ số mô tả theo phương pháp. Bước 5.41 sử dụng 180 lượt trên hai tuyến dev, gồm 60 lượt PPO lịch sử. Đường học được xây dựng từ nhật ký và 60 checkpoint thực của Q-learning/DQN.

### 5.42–5.43. Reward và thiết kế nhân tố

Bước 5.42 có 600 lượt dev và 30 mô hình mới. Cấu hình dùng để kiểm chứng tiếp là {selected['family']} với β={selected['beta']} và λ={selected['spillback_weight']}. Bước 5.43 có 1.000 lượt cho A/B/C/D. Hai nhánh C/D dùng chung lịch huấn luyện đa nhu cầu đối với mỗi seed. Các so sánh ở đây mang tính mô tả trên dev.

### 5.44. Xác nhận độc lập

Lưới FULL có 4.200 lượt duy nhất. Hiệu D − A theo T_LB là {p['разность_T_LB_с']:.3f} giây, KTC 95% [{p['ДИ95_низ_с']:.3f}, {p['ДИ95_верх_с']:.3f}], p Holm = {p['p_Holm']:.4g}. Tỷ lệ hoàn tất thay đổi {p['завершение_пп']:.3f} điểm phần trăm và số teleport thay đổi {p['телепортации']:.3f} mỗi lượt.

Với D − MP, các giá trị tương ứng là {float(mp['разность_T_LB_с']):.3f} giây, {float(mp['завершение_пп']):.3f} điểm phần trăm và {float(mp['телепортации']):.3f} teleport mỗi lượt. Nhận định về cải thiện giao thông phải xem cả ba chỉ số. Ngưỡng −1 điểm phần trăm và +0,5 teleport mỗi lượt là ngưỡng mô tả. Khoảng tin cậy có điều kiện trên tập mô hình cố định và chưa chỉnh cho nhiều phép so sánh.

### 5.45–5.46. Quyết định và chi phí

180 replay cho thấy chênh lệch trung bình ghép cặp PPO-QN − MP là {diagnostic:.3f} giây trong tập chẩn đoán. Bảng quyết định đối chiếu MP trên chính trạng thái của PPO, với tỷ lệ bất đồng chỉ tính khi cả hai hành động hợp lệ.

300 lượt đo tuần tự ghi nhận 248.400 chu kỳ sau warm-up. Ở scale 4 và ba tác tử, trung vị p95 của bộ điều khiển là {p95['D']:.3f} ms cho D và {p95['MP']:.3f} ms cho MP. Bảng ghi thời gian chu kỳ, tính hành động, SUMO và phần thời gian còn lại. Phép đo chỉ bao quát môi trường mô phỏng trên máy thử nghiệm.

## Giới hạn và cách bố trí bài báo

Các tuyến chung nguồn template tổng hợp, nên kết quả chỉ áp dụng cho mạng đã mô phỏng. Phần phương pháp cần nêu công thức reward, thiết kế A/B/C/D và giao thức đánh giá. Phần kết quả nên trình bày lần lượt bằng chứng hồi cứu, lựa chọn dev, xác nhận độc lập, chẩn đoán và thời gian tính toán. Giữ các kết quả có teleport hoặc xe chưa hoàn tất trong bảng và thảo luận.

## Tài liệu tham khảo
{BIBLIOGRAPHY}
"""
    for lang,content in [('RU',report_ru),('VI',report_vi)]:
        (dest/f'FINAL_RESEARCH_REPORT_{lang}.md').write_text(content,encoding='utf-8')


def publish(status):
    from run_revision_539_546 import verify_sources

    verify_sources()
    summaries = result_rows(status)
    archive = core.BASE/'Teacher_Revision_539_546_Summary.zip'
    published = core.BASE/'FINAL_HANDOFF'
    if archive.is_file():
        with ZipFile(archive) as z:
            core.need(z.testzip() is None,'Final archive CRC failed')
        return archive
    if not published.exists():
        temp = core.common.stage(core.BASE,'final_handoff')
        figures,tables,plans = (temp/n for n in ('final_figures','final_tables','plans'))
        for p in (figures,tables,plans):
            p.mkdir()
        matrix = []
        audited = {}
        for (step,count),(vi,ru) in zip(COUNTS.items(),TASKS,strict=True):
            stepdir = core.folder(step)
            summary = core.require_summary(step)
            entry = {'новых_запусков':count,'архивных_запусков':REUSE.get(step,0),
                     'plan_sha':core.sha(stepdir/'plan.json'),'summary_sha':core.sha(summary)}
            audited[f'5.{step}'] = entry
            matrix.append({'этап':f'5.{step}','замечание':ru,'gop_y':vi,'статус':'COMPLETE',
                           'новых_запусков':count,'архивных_запусков':REUSE.get(step,0)})
            plan_dir = plans/f'5_{step}'
            plan_dir.mkdir()
            for p in (stepdir/'plan.json',stepdir/'smoke.json',summary):
                shutil.copyfile(p,plan_dir/p.name)
            for name in ('resource_pilot.json','combo_frozen.json','environment.json'):
                if (stepdir/name).exists():
                    shutil.copyfile(stepdir/name,plan_dir/name)
            for p in summary.parent.iterdir():
                if p.suffix in ('.png','.svg'):
                    shutil.copyfile(p,figures/f'5_{step}_{p.name}')
                elif p.is_file() and p.suffix in ('.csv','.sha256','.md','.json') and p != summary:
                    shutil.copyfile(p,tables/f'5_{step}_{p.name}')
        core.csv_write(temp/'TEACHER_REQUIREMENTS_MATRIX.csv',matrix)
        core.write(temp/'FINAL_AUDIT.json',{'status':'COMPLETE','historical_hashes_verified':True,
                   'case_audit':'frozen inputs, unique keys, model/route/TripInfo hashes and metric recomputation',
                   'sumo_independent_rerun':'not part of final audit','steps':audited,
                   'case_manifest_sha256':core.sha(core.BASE/'case_manifest.csv'),
                   'raw_root':core.rel(core.BASE),'final_mode':'FULL'})
        write_report(temp,summaries)
        for name in ('case_manifest.csv','environment.json','source_manifest.sha256','pipeline_status.json',
                     'pipeline_plan.json','DECISIONS.md'):
            shutil.copyfile(core.BASE/name,temp/name)
        tests = temp/'tests'
        tests.mkdir()
        for p in (core.ROOT/'tests').glob('*.py'):
            if p.name.startswith(('teacher_revision_','run_revision_539_546',*tuple(f'step_5_{s}_' for s in COUNTS))):
                shutil.copyfile(p,tests/p.name)
        watcher = core.ROOT/'tests/run_revision_after_542.ps1'
        shutil.copyfile(watcher,tests/watcher.name)
        (temp/'README_REPRODUCE.md').write_text(
            '# Воспроизводимость / Tái lập\n\n'
            'Корень проекта / Thư mục dự án ..\n\n'
            '    .\\.venv\\Scripts\\python.exe tests\\run_revision_539_546.py --resume\n\n'
            'Сырые TripInfo, checkpoint и трассы находятся в каталогах отдельных этапов. '
            'Đường dẫn, hash và nguồn của từng lượt nằm trong case_manifest.csv. '
            'Các tệp nặng được lưu tại project để truy xuất từ bảng kiểm.\n',encoding='utf-8')
        checks = {p.relative_to(temp).as_posix():core.sha(p) for p in temp.rglob('*') if p.is_file()}
        (temp/'reproducibility_manifest.sha256').write_text(
            ''.join(f'{h}  {n}\n' for n,h in sorted(checks.items())),encoding='utf-8')
        temp.rename(published)
    stage = core.common.stage(core.BASE,'final_archive')/archive.name
    with ZipFile(stage,'x',ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(published.rglob('*')):
            if p.is_file():
                z.write(p,p.relative_to(published).as_posix())
    with ZipFile(stage) as z:
        core.need(z.testzip() is None,'Final archive CRC failed')
    stage.rename(archive)
    return archive
