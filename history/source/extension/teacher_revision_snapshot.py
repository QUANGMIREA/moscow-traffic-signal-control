"""Package an audited, timestamped intermediate handoff."""
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

from run_revision_539_546 import MODE, RESUME, status, verify_sources
from teacher_revision_common import BASE, ROOT, NAMES, audit, csvwrite, folder, read, write

REQUIREMENTS = (
    ('Quan sát lân cận ở 3 và 7 tác tử', 'Соседние наблюдения для 3 и 7 агентов'),
    ('Tổng quát hóa theo nhu cầu', 'Переносимость при изменении спроса'),
    ('Động học học tập trên cùng checkpoint và tuyến dev', 'Динамика обучения на сопоставимых контрольных точках'),
    ('Triệt tiêu dấu và reward thay thế', 'Компенсация знаков и альтернативные награды'),
    ('Huấn luyện đa nhu cầu theo thiết kế 2×2', 'Обучение при разном спросе и факторный план 2×2'),
    ('Xác nhận tham số trên tập độc lập', 'Подтверждение на независимой выборке'),
    ('Đối chiếu quyết định Max-Pressure và PPO', 'Сопоставление решений Max-Pressure и PPO'),
    ('Đo đầy đủ chi phí tính toán', 'Полная оценка вычислительных затрат'),
)


def main():
    verify_sources()
    now = datetime.now().astimezone()
    owner_path = BASE / 'runner.lock/owner.json'
    owner = read(owner_path) if owner_path.exists() else None
    states = status()
    suffix = now.strftime('%Y%m%d_%H%M%S')
    destination = BASE / 'handoff' / suffix
    destination.mkdir(parents=True)
    checked = {}
    for step in (39, 40):
        if (folder(step) / 'plan.json').exists():
            rows, full, digest = audit(step)
            checked[step] = {'new': sum(r['origin'] == 'new' for r in rows),
                             'historical': sum(r['origin'] == 'historical' for r in rows),
                             'complete_grid': full, 'plan_sha': digest,
                             'new_runs_with_teleports': sum(r['origin'] == 'new' and r['teleports'] > 0
                                                            for r in rows)}
            if rows:
                csvwrite(destination / f'5_{step}_provenance_snapshot.csv', rows)
    matrix = []
    for s, req in zip(NAMES, REQUIREMENTS, strict=True):
        label = f'5.{s}'
        current = states[label]
        complete = (folder(s) / 'summary/summary.json').exists()
        matrix.append({'шаг': label, 'требование': req[1], 'yeu_cau': req[0],
                       'статус': 'COMPLETE' if complete else 'PARTIAL' if s <= 42 else 'BLOCKED',
                       'новых_аудит': checked.get(s, {}).get('new', current['new_completed']),
                       'новых_по_плану': current['new_expected'],
                       'архивных_по_плану': current['reuse_expected']})
    csvwrite(destination / 'TEACHER_REQUIREMENTS_MATRIX.csv', matrix)
    nominal = sorted((folder(39) / 'completed').glob('*/attempt.json'))
    timing = [read(p)['wall_seconds'] for p in nominal]
    sizes = [(p.parent / 'tripinfo.xml').stat().st_size for p in nominal]
    pilot = {'role': 'nominal V2 throughput; does not validate the final mixed-load resource budget',
             'sample_size': len(timing), 'median_wall_seconds': median(timing) if timing else None,
             'median_tripinfo_bytes': median(sizes) if sizes else None,
             '4200_times_median_wall_hours': 4200 * median(timing) / 3600 if timing else None,
             '4200_times_median_tripinfo_GiB': 4200 * median(sizes) / 1024**3 if sizes else None}
    write(destination / 'INTERIM_AUDIT.json',
          {'timestamp': now.isoformat(), 'verified_historical_source_manifest': True,
           'snapshot_runner': owner, 'final_mode_planned': MODE, 'audited_research_cases': checked,
           'status_snapshot': states, 'nominal_throughput': pilot})
    run = checked.get(39, {'new': 0, 'historical': 0, 'new_runs_with_teleports': 0})
    counts = run['new'], run['historical'], run['new_runs_with_teleports']
    vi = """# Báo cáo nghiên cứu giữa kỳ 5.39–5.46

## Thiết kế

T_LB dùng giờ khởi hành đã lên lịch của toàn bộ cohort [300, 3600). Xe chưa đến được tính với mốc 4200 giây. Số teleport và tỷ lệ hoàn tất được giữ lại trong dữ liệu đối chiếu.

## Kết quả kiểm tra hiện có

- 5.39 đã kiểm tra lại %d/100 lượt mới và %d/300 lượt lịch sử từ 5.37. Có %d lượt mới phát sinh teleport và chúng vẫn thuộc mẫu. Suy luận thống kê cần đủ lưới.
- 5.40 đã kiểm tra sơ bộ 225 lượt lịch sử và 200 cặp mô hình/tuyến. 5.41 đã qua self-test, hai smoke test SUMO và kiểm tra nguồn gốc 60 lượt PPO-QN từ 5.33. Các checkpoint bổ sung và đánh giá của 5.41 chờ quy trình tuần tự.
- 5.42 đã kiểm tra công thức signed, absolute và occupancy bằng unit test và SUMO. Quy tắc chọn reward trên dev đã có self-test. Quy trình huấn luyện và đánh giá chính thức vẫn chưa triển khai. 5.43–5.46 còn chờ triển khai. FULL là cấu hình dự kiến cho 5.44.
- Audit lịch sử lưu trong historical_audit/. Bản replay riêng của 5.38 nằm tại formal_preflight/beta_temporal_replay_v1/pair_beta0.10_seed11. Kiểm tra hash và tính lại TripInfo xác minh tính toàn vẹn của dữ liệu đã lưu.

Báo cáo này ghi nhận tiến độ và tài liệu tái lập. Lưới xác nhận độc lập, kết luận về hiệu năng và bộ hình cuối cùng còn chờ dữ liệu.
""" % counts
    ru = """# Промежуточный отчёт по этапам 5.39–5.46

## Протокол

Метрика T_LB использует запланированное время отправления для всех поездок когорты [300, 3600). Для незавершённых поездок используется горизонт 4200 с. Телепортации и доля завершённых поездок учитываются в каждой серии.

## Выполненные проверки

- На этапе 5.39 проверены %d/100 новых и %d/300 архивных запусков из 5.37. В %d новых запусках отмечена телепортация. Эти запуски входят в выборку. Статистическое сравнение требует полной сетки.
- Для 5.40 предварительно проверены 225 архивных запусков и 200 пар модели и маршрута. Для 5.41 пройдены автономная проверка, две короткие проверки SUMO и проверка происхождения 60 оценок PPO-QN из 5.33. Новые контрольные точки и оценки 5.41 ожидают завершения предыдущих этапов.
- Для 5.42 проверены компоненты награды и расчёт на шагах SUMO, а также правило выбора на наборе разработки. Автоматизация обучения и оценки ещё не реализована. Этапы 5.43–5.46 ожидают реализации. Для 5.44 запланирован режим FULL.
- Аудит архивов находится в historical_audit/. Воспроизведение 5.38 хранится отдельно в formal_preflight/beta_temporal_replay_v1/pair_beta0.10_seed11. Хеширование и перерасчёт TripInfo подтверждают целостность сохранённых данных.

Для независимого подтверждения, статистических выводов и итоговых графиков требуется полный набор наблюдений.
""" % counts
    for language, report in [('VI', vi), ('RU', ru)]:
        (destination / f'INTERIM_RESEARCH_REPORT_{language}.md').write_text(report, encoding='utf-8')
    (destination / 'NEXT_ACTIONS.md').write_text(
        '## Tiếp tục quy trình\n\n'
        'Chờ tiến trình đang chạy và tiến trình nối tiếp nhả khóa trước khi chạy resume.\n\n'
        f'    cd /d "{ROOT}"\n    {RESUME}\n\n'
        'Resume tiếp tục các bước 5.39–5.41, kiểm tra đầu ra đã công bố và dừng có thông báo ở 5.42.\n'
        'Triển khai 5.42 trước rồi nối 5.43–5.46. Chỉ tạo tuyến final 95001–95020 sau khi khóa mô hình, '
        'lựa chọn dev, đối chiếu thống kê và chế độ FULL. Chạy pilot hỗn hợp trước khi mở lưới FULL.\n'
        'Checkpoint và TripInfo thô ở từng thư mục bước. Xem case_manifest.csv và progress.log để truy xuất.\n',
        encoding='utf-8')
    inputs = [p for p in destination.iterdir() if p.is_file()]
    inputs += [BASE / n for n in ('environment.json', 'pipeline_plan.json', 'source_manifest.sha256',
                                  'README_RU.md', 'DECISIONS.md')]
    inputs.extend((BASE / 'historical_audit').glob('*.log'))
    inputs.extend(BASE.glob('step_*/plan.json'))
    inputs.extend(BASE.glob('step_*/staging/preflight*/smoke.json'))
    inputs.extend(BASE.glob('step_*/staging/preflight_smoke_*/attempt.json'))
    inputs += [ROOT / 'tests' / n for n in ('teacher_revision_common.py', 'run_revision_539_546.py',
               'step_5_39_extended_neighbor.py', 'step_5_40_extended_demand.py',
               'step_5_41_extended_learning.py', 'teacher_revision_reward.py',
               'teacher_revision_reward_selection.py', Path(__file__).name)]
    archive = destination / f'Teacher_Revision_539_546_Summary_PARTIAL_{suffix}.zip'
    manifest = destination / 'reproducibility_manifest.sha256'
    copies = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in inputs}
    manifest.write_text(''.join(f'{sha256(data).hexdigest()}  {name}\n' for name, data in sorted(copies.items())),
                        encoding='utf-8')
    with ZipFile(archive, 'x', ZIP_DEFLATED) as z:
        for name, data in copies.items():
            z.writestr(name, data)
        z.write(manifest, manifest.relative_to(ROOT))
    with ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(sha256(z.read(name)).digest() == sha256(data).digest() for name, data in copies.items())
    print(archive, flush=True)
    print(pilot, flush=True)


if __name__ == '__main__':
    main()
