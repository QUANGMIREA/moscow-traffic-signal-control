"""Audit historical data and publish reproducible bilingual 5.47 artifacts."""
from __future__ import annotations

from collections import defaultdict
import csv
import gzip
from itertools import groupby
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

import teacher_revision_later as core
from step_5_47_occupancy_audit import OUT, TAG

V4 = core.BASE
need, sha, read, write = core.need, core.sha, core.read, core.write
LANE = 'https://github.com/eclipse-sumo/sumo/blob/v1_28_0/src/libsumo/Lane.cpp'
NETTO = 'https://github.com/eclipse-sumo/sumo/blob/v1_28_0/src/microsim/MSLane.cpp'
ARCHIVE = 'Step_5_47_Occupancy_Audit.zip'
IMPACT = [
    ('V1 / baseline sources before V2', 'V1 observation does not call Lane occupancy API; inspect each dependency before reuse',
     'retain occupancy-independent evidence; original baseline choices still have their original scope'),
    ('V2 36D original PPO-Q/QN/QP/QPN and derived sensitivity models', 'features 18,19,21; downstream in every arm even with Neighbor off; 20 V2 formal checkpoints and 20 new 5.35 signed checkpoints plus exploratory models',
     'retrain relevant policies, refreeze and rerun their dependent tests'),
    ('5.33 PPO-QN checkpoint series', 'five V2 training seeds; 60 matched evaluations','retrain/rerun for corrected learning curves'),
    ('5.34 Q-learning-QN and DQN-QN', 'ten baseline final policies; both receive 36D observation; tabular state bins use the downstream features',
     'retrain/rerun both before corrected RL comparisons; fixed-time and Max-Pressure controls eligible for reuse'),
    ('5.35 signed beta and density sensitivity', 'legacy 36D checkpoints; all PPO traffic curves conditional on legacy observation',
     'retrain matched signed controls and rerun RL; preserve FT/MP under exact route/network provenance'),
    ('5.36–5.37 7TLS and fresh comparisons', '40D features 22,23,25; ten 7TLS PPO weights; 5.37 also includes 36D RL',
     'retrain both 40D variants and rerun RL arms and paired statistics; retain unchanged native controls'),
    ('5.38 archived 32D replay', 'raw fractions mislabeled as percent in telemetry only; original 32D policy and reward do not consume occupancy',
     'correct table labels and interpretation; preserve replay trajectories, TripInfo and traffic metrics'),
    ('5.39 extended Neighbor ablation', 'all 400 PPO evaluations depend on 36D or 40D legacy weights',
     'redo 3/7TLS RL ablation and paired inference; keep legacy as diagnostic'),
    ('5.40 demand generalization', '375 RL evaluations use legacy weights; 50 FT/MP evaluations unaffected by occupancy',
     'redo RL arms then pooled comparisons; retain exact-match FT/MP raw runs'),
    ('5.41 Q/DQN/PPO learning dynamics', 'all 180 evaluations; 60 new Q/DQN checkpoints and legacy PPO checkpoints',
     'redo training curves and paired dev checkpoints; retain historical logs'),
    ('5.42 reward optimization', 'all 60 policies use scaled-down feature inputs; 15 penalty checkpoints (SP and ABS-SP) had ineffective penalty in legacy runs; 600 dev evaluations',
     'retrain controls and candidates and rerun dev selection; old beta/lambda choice cannot stand in for corrected selection'),
    ('5.43 multi-demand factorial', '20 policies and 1000 dev evaluations all use legacy observation; A/B inherited and D depends on dev selection',
     'reuse route schedule and budget, redo corrected factorial with independently frozen dev selection'),
    ('5.44 FULL independent validation', '4000 RL and 200 native FT/MP evaluations; all cross-controller corrected inference depends on new RL policies',
     'retain audited historical results; use fresh held-out cohort for corrected claims; historical FT/MP can serve frozen-grid audit, run again on new routes for paired inference'),
    ('5.45 Max-Pressure replay', 'lane_trace occupancy and per-agent occupancy divided by 100; 150 PPO and 30 MP trajectories',
     'regenerate descriptive occupancy and occupancy-binned results from traces; retain native MP actions, pressure scores and traffic metrics; redo PPO replays for corrected policies'),
    ('5.46 computational cost', 'historical instrumentation does not validate corrected runtime',
     'retain native benchmark and legacy timing evidence; remeasure corrected RL/full-cycle comparison with matching native references'),
]


def historical():
    entries = core.csv_read(V4/'step_5_42/summary/reward_components.csv')
    proxy = [float(r['прокси_переполнения']) for r in entries]
    rows = core.csv_read(V4/'step_5_44/summary/all_runs.csv')
    by = {(r['method'],r['seed'],r['demand']):r for r in rows if r['scale']=='4'}
    aliases = read(V4/'step_5_44/plan.json')['reward_method_map']
    combo = next(k for k in aliases if k.startswith('ABS-SP_'))
    beta = combo.split('_')[1]
    cases = [(k,'signed_b0.00_l0.00') for k in aliases if k.startswith('SP_')]
    cases.append((combo,f'ABS_{beta}_l0.00'))
    compare_fields = ('departed','arrived','teleports','remaining','cohort_completed','cohort_completion_pct',
                      'all_completion_pct','unfinished','uninserted','eligible','lower_bound_s',
                      'waiting_s_IF_ELIGIBLE','travel_s_IF_ELIGIBLE','timeloss_s_IF_ELIGIBLE','arrived_3600',
                      'mean_normalized_queue')
    comparison = []
    for a,b in cases:
        pairs = [(r,by[aliases[b],seed,demand]) for (m,seed,demand),r in by.items() if m==aliases[a]]
        need(len(pairs)==100,'Unexpected historical pairing grid')
        comparison.append({'variant':a,'reference':b,'pairs':len(pairs),
                           'exact_traffic_matches':sum(all(x[k]==y[k] for k in compare_fields) for x,y in pairs),
                           'tripinfo_hash_matches':sum(x['tripinfo_sha']==y['tripinfo_sha'] for x,y in pairs)})
    timing = core.csv_read(V4/'step_5_46/summary/timing_runs.csv')
    timing_ids = {(r['method'],r['footprint'],r['demand'],r['scale'],r['replicate']) for r in timing}
    trace = core.csv_read(V4/'step_5_45/summary/case_diagnostics.csv')
    return {'5.42_proxy_rows':len(proxy),'5.42_proxy_zero_rows':sum(v==0 for v in proxy),
            '5.42_proxy_max':max(proxy),'5.44_exact_metric_columns':compare_fields,'5.44_paired_comparisons':comparison,
            '5.44_native_runs':sum(r['method'] in ('FT','MP') for r in rows),
            '5.45_native_replays':sum(r['метод']=='MP' for r in trace),
            '5.46_native_runs':sum(key[0] in ('FT','MP') for key in timing_ids),
            '5.46_rl_runs':sum(key[0] not in ('FT','MP') for key in timing_ids)}


def inventory():
    call = subprocess.run(['rg','--json','--hidden','--no-ignore','-g','*.{py,cpp,h,java,js,ts,md,ipynb,ps1}',
                           '-g','!**/.venv/**','-g','!**/.git/**',
                           '-g','!**/v5_occupancy_correction_v1/**',r'getLastStepOccupancy', '.'],
                          cwd=core.ROOT,stdout=subprocess.PIPE,check=True)
    found = []
    for line in call.stdout.splitlines():
        element = json.loads(line)
        if element['type']!='match':
            continue
        row = element['data']
        path = row['path']['text'].removeprefix('.\\').replace('\\','/')
        found.append({'path':path,'line':row['line_number'],'text':row['lines']['text'].strip()})
    return found


def old_manifest():
    records = {}
    manifest = V4/'source_manifest.sha256'
    for line in manifest.read_text(encoding='utf-8-sig').splitlines():
        digest,name = line.split('  ',1)
        need(sha(core.ROOT/name)==digest,f'Legacy hash drift {name}')
    package = V4/'Teacher_Revision_539_546_Summary.zip'
    with ZipFile(package) as z:
        need(z.testzip() is None,'Historical package CRC failed')
        original = z.read('reproducibility_manifest.sha256').decode('utf-8-sig').splitlines()
        for row in original:
            digest,name = row.split('  ',1)
            need(sha(V4/'FINAL_HANDOFF'/name)==digest,f'Historical handoff digest mismatch {name}')
    for p in (manifest,package,V4/'step_5_44/plan.json',
              V4/'step_5_42/summary/reward_components.csv',V4/'step_5_44/summary/all_runs.csv'):
        records[core.rel(p)] = sha(p)
    return records


def corrected_replay_bins():
    """Reconstruct occupancy-only bins from 5.45 traces without changing trajectories."""
    from occupancy_corrected_v5 import occupancy_fraction
    from v2_downstream_core import load_movement_topology

    summary = V4/'step_5_45/summary'
    lanes3 = load_movement_topology(core.legacy.MOVEMENTS)
    lanes7 = {a:top['outgoing'] for a,top in core.topology().items()}
    groups = defaultdict(lambda: [0,0,0.])
    load = defaultdict(lambda:[0,0,0.])
    samples,saturated,maximum = 0,0,0.
    by_cycle = lambda r:(r['run'],r['second'])
    with gzip.open(summary/'lane_trace.csv.gz','rt',encoding='utf-8-sig',newline='') as lane_file, \
         gzip.open(summary/'decision_trace.csv.gz','rt',encoding='utf-8-sig',newline='') as dec_file:
        lanes = groupby(csv.DictReader(lane_file),key=by_cycle)
        decisions = groupby(csv.DictReader(dec_file),key=by_cycle)
        for (lane_key,ls),(decision_key,ds) in zip(lanes,decisions,strict=True):
            need(lane_key==decision_key,'Archived lane and decision cycle mismatch')
            footprint,method,*parts = lane_key[0].split('_')
            scale = int(parts[-2][1:])
            stratum = load[footprint,scale]
            raw = {}
            for entry in ls:
                legacy = float(entry['occupancy'])
                need(0. <= legacy < 1., 'Archived clipping prevents exact reconstruction')
                value = legacy*100.
                raw[entry['lane']] = occupancy_fraction(value)
                samples += 1
                saturated += int(raw[entry['lane']]>=.8)
                maximum = max(maximum,value)
                stratum[0] += 1
                stratum[1] += int(raw[entry['lane']]>=.8)
                stratum[2] = max(stratum[2], value)
            outgoing = lanes3 if footprint=='3TLS' else lanes7
            for entry in ds:
                if entry['optional']!='1':
                    continue
                chosen = [raw[l] for l in outgoing[entry['agent']]]
                average = sum(chosen)/len(chosen)
                bucket = '0–0.5' if average<.5 else '0.5–0.8' if average<.8 else '0.8–1'
                group = groups[footprint,method,scale,bucket]
                group[0] += 1
                group[1] += int(entry['disagreement'])
                group[2] += average
    path = OUT/'legacy_545_rebinned_occupancy.csv'
    if not path.exists():
        core.csv_write(path,({'footprint':n,'method':m,'scale':s,'mean_downstream_occupancy_bin':b,
                              'optional_decisions':k,'disagreements':v,'disagreement_rate':v/k,
                              'mean_downstream_occupancy_fraction':total/k}
                             for (n,m,s,b),(k,v,total) in sorted(groups.items())))
    return {'source':'5.45 legacy trajectories; occupancy reconstructed only',
            'sampled_lane_rows':samples,'fraction_lane_rows_ge_0_8':saturated/samples,
            'maximum_reconstructed_raw_occupancy':maximum,'original_clip_ceiling_hits':0,
            'by_footprint_scale':[{'footprint':n,'scale':s,'n':k,'fraction_ge_0_8':v/k,'max_raw':p}
                                 for (n,s),(k,v,p) in sorted(load.items())],
            'precision':'limited by decimal serialization in archived trace'}


def affected_checkpoint_inventory():
    directories = {
        'v2_formal_train_v1':36,'v2_downstream_exploratory_train_v1':36,
        'v2_training_logging_SUPPLEMENTARY_POSTHOC_v1':36,
        'v2_rl_baselines_SUPPLEMENTARY_POSTHOC_v1':36,'v2_sensitivity_SUPPLEMENTARY_POSTHOC_v1':36,
        'v3_scalability_SUPPLEMENTARY_v1':40,'v4_teacher_revision_v1/step_5_41':36,
        'v4_teacher_revision_v1/step_5_42':36,'v4_teacher_revision_v1/step_5_43':36,
    }
    rows = []
    for location, dims in directories.items():
        base = V4.parent/location
        for p in sorted(base.rglob('*')):
            if ('staging' in p.relative_to(base).parts or p.suffix not in ('.pt','.zip','.npz')
                or not (p.stem=='model' or p.stem.startswith('checkpoint_'))):
                continue
            rows.append({'collection':location,'observation_dimensions':dims,
                         'coordinates_zero_based':'18,19,21' if dims==36 else '22,23,25',
                         'path':core.rel(p),'sha256':sha(p),'status':'legacy_only'})
    core.csv_write(OUT/'affected_checkpoints.csv',rows)
    return len(rows)


def correct_538_labels():
    source = V4.parent/'formal_preflight/beta_temporal_replay_v1/pair_beta0.10_seed11'
    dest = OUT/'legacy_538_relabelled'
    dest.mkdir(exist_ok=True)
    repaired = []
    for path in sorted(source.rglob('*.csv')):
        relative = path.relative_to(source)
        target = dest/relative
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():
            rows = core.csv_read(path)
            core.csv_write(target,({k.replace('_pct','_fraction') if 'occupancy' in k else k:v
                                   for k,v in row.items()} for row in rows))
        repaired.append({'source':core.rel(path),'sha256':sha(path),'corrected':target.relative_to(OUT).as_posix()})
    return repaired


def paired(rows):
    groups = {}
    for r in rows:
        key = (r['method'],r['footprint'],r['demand'])
        groups.setdefault(key,{})[r['corrected']] = r
    return [{'method':method,'footprint':n,'demand':d,
             **{k+'_corrected_minus_legacy':float(pair['True'][k])-float(pair['False'][k])
                if pair['True'][k] else None for k in ('lower_bound_s','mean_normalized_queue','completion_pct','teleports',
                'observation_mean_occupancy','observation_max_occupancy','observed_blocked_fraction',
                'spillback_proxy_activation_rate','spillback_penalty_activation_rate')}}
            for (method,n,d),pair in groups.items()]


def verify_pilot(rows):
    import math

    planned = read(OUT/'pilot_plan.json')
    names = {core.key(c)+('_corrected' if c['corrected'] else '_legacy'):c for c in planned['cases']}
    need(len(names)==len(rows)==18, 'Pilot case count mismatch')
    for k,h in planned['input_hashes'].items():
        need(sha(core.ROOT/k)==h,f'Pilot source drift {k}')
    for name,c in names.items():
        path=OUT/'pilot_cases'/name
        data=read(path/'result.json')
        need(all(data[k]==v for k,v in c.items()),f'Pilot case drift {name}')
        raw=path/'raw_lane_occupancy.csv.gz'
        trip=path/'tripinfo.xml'
        need(sha(raw)==data['raw_trace_sha'] and sha(trip)==data['tripinfo_sha'],f'Pilot trace drift {name}')
        with gzip.open(raw,'rt',encoding='utf-8-sig',newline='') as stream:
            values=[float(r['raw_fraction']) for r in csv.DictReader(stream)]
        need(len(values)==data['raw_samples'] and max(values)==data['raw_max'] and
             math.isclose(math.fsum(values)/len(values),data['raw_mean'],abs_tol=1e-12) and
             math.isclose(sum(v>=.8 for v in values)/len(values),data['raw_lane_fraction_ge_0_8'],abs_tol=1e-12),
             f'Raw occupancy aggregate drift {name}')
        if c['horizon']==4200:
            route=core.route(str(core.ROOT/c['route']),c['scale'])
            recalc=core.legacy.metrics(core.common.external.parse_tripinfo(trip),route,data)
            need(math.isclose(recalc[core.LB],data['lower_bound_s'],abs_tol=1e-10)
                 and recalc['cohort_completion_pct']==data['completion_pct'],f'Pilot traffic metric drift {name}')
    return {'verified_cases':len(names),'tripinfo_and_raw_occupancy_recomputed':True,
            'raw_sampling':'36D every lane-agent substep, second field is enclosing decision start; 40D once per decision'}


def documents(rows, evidence):
    corrected = [r for r in rows if r['corrected']=='True' and r['footprint']=='3']
    spill = [r for r in corrected if float(r['spillback_weight'])>0]
    max_occ = max(float(r['raw_max']) for r in corrected)
    max_p99 = max(float(r['p99']) for r in corrected)
    lanes_ge = (min(float(r['raw_lane_fraction_ge_0_8']) for r in corrected),
                max(float(r['raw_lane_fraction_ge_0_8']) for r in corrected))
    activation = (min(float(r['spillback_penalty_activation_rate']) for r in spill),
                  max(float(r['spillback_penalty_activation_rate']) for r in spill))
    matches = ', '.join(f"{r['variant']} {r['exact_traffic_matches']}/{r['pairs']}"
                        for r in evidence['historical']['5.44_paired_comparisons'])
    old_rate = evidence['5.45_rebinned_trace']['fraction_lane_rows_ge_0_8']
    deltas = [r['lower_bound_s_corrected_minus_legacy'] for r in paired(rows) if r['footprint']=='3']
    changed = sum(abs(v)>1e-8 for v in deltas)
    columns = ('method','footprint','demand','corrected','lower_bound_s','mean_normalized_queue','completion_pct',
               'teleports','raw_mean','raw_max','observed_blocked_fraction','spillback_penalty_activation_rate')
    table = '| ' + ' | '.join(columns) + ' |\n|'+'---|'*len(columns)+'\n'
    for row in rows:
        values = [f'{float(row[k]):.6f}' if k not in ('method','footprint','demand','corrected','teleports') and row[k]
                  else row[k] or 'N/A' for k in columns]
        table += '| '+' | '.join(values)+' |\n'
    caveat_vi = 'Pilot dùng trọng số cũ với observation đã sửa để chẩn đoán độ nhạy. Hàm thưởng trong đánh giá không cập nhật policy. Hai replay 40D chỉ kiểm tra tích hợp trên tuyến lịch sử 84001 trong 600 giây, nên T_LB và tỷ lệ hoàn tất toàn cohort để N/A. Các tỷ lệ lane tính trên mẫu lane–agent, một lane chung có thể xuất hiện ở nhiều tác tử.'
    caveat_ru = 'Пилот использует прежние веса с исправленными наблюдениями для диагностики чувствительности. Награда в режиме оценки не обновляет политику. Два прогона 40D длительностью 600 с на архивном маршруте 84001 проверяют интеграцию, поэтому T_LB и полнота когорты отмечены N/A. Доли вычислены по наблюдениям полосы и агента, общая полоса может учитываться у нескольких агентов.'
    vn = f"""# 5.47 · Kiểm toán và sửa đơn vị occupancy

SUMO 1.28.0 trả occupancy là tỷ lệ. Trên làn 100 m, các xe dài 5, 50, 80 và 95 m cho raw lần lượt 0,05, 0,50, 0,80 và 0,95. Làn trống cho 0. Kiểm tra gọi trực tiếp TraCI Lane API. [Lane.cpp]({LANE}) · [MSLane.cpp]({NETTO})

Chia thêm 100 làm suy giảm ba đặc trưng occupancy trong 36D và 40D. Trường chuẩn hóa số xe dừng và thuật toán mặt nạ không đổi. Ở occupancy 0,95, proxy được sửa bằng 0,15. Với λ = 0,10, phần thưởng giảm 0,015 mỗi mẫu có một làn như vậy. Tại đúng 0,80, lane được đánh dấu blocked, còn penalty bằng 0.

5.42 có {evidence['historical']['5.42_proxy_zero_rows']}/{evidence['historical']['5.42_proxy_rows']} bản ghi proxy bằng 0. Các cặp 5.44 trùng toàn bộ chỉ số giao thông đã kiểm tra gồm {matches}. Đây là đối chiếu 16 chỉ số, không khẳng định tệp TripInfo giống nhau từng byte. Kết quả cũ được bảo lưu như bằng chứng của triển khai legacy. Các phép so sánh đó chưa kiểm chứng tác dụng của spillback penalty đúng đơn vị.

{caveat_vi}

T_LB thay đổi trong {changed}/8 cặp 36D. Hiệu corrected − legacy nằm trong [{min(deltas):+.3f}, {max(deltas):+.3f}] giây. Sự khác biệt đo độ nhạy của checkpoint cũ khi đầu vào thay đổi và không dự đoán kết quả sau huấn luyện lại.

Dữ liệu replay lưu trữ 5.45 cho phép khôi phục thang occupancy và tính lại nhóm bất đồng. Tỷ lệ làn ≥ 0,80 trên các quỹ đạo legacy ở scale 4–6 là {old_rate:.4%}. Raw tái dựng tối đa {evidence['5.45_rebinned_trace']['maximum_reconstructed_raw_occupancy']:.6f}; giá trị gốc được giữ và chỉ giới hạn về 1 khi tính feature hoặc penalty. Kết quả tái phân nhóm nằm trong legacy_545_rebinned_occupancy.csv. Tỷ lệ này phụ thuộc tải, vị trí và tập làn khác với pilot. Occupancy netto đếm phần chiều dài thân xe trên làn, nên khoảng cách giữa xe có thể làm occupancy thấp ngay cả khi dòng xe bị nghẽn.

Trên 8 lượt 36D corrected, raw lớn nhất {max_occ:.6f}, p99 cao nhất {max_p99:.6f}. Tỷ lệ làn ≥ 0,80 nằm trong [{lanes_ge[0]:.6%}, {lanes_ge[1]:.6%}]. Trong các nhánh corrected có λ > 0, tỷ lệ quyết định được áp penalty nằm trong [{activation[0]:.6%}, {activation[1]:.6%}]. So sánh p95, p99, p99.9 và cực đại trong pilot_results.csv để đánh giá đuôi phân phối. Ngưỡng 0,80 được giữ nguyên. Với tín hiệu hiếm, cần khóa trước các kịch bản dev có khả năng nghẽn và tiêu chí chọn ngưỡng rồi mới thử thêm. Không suy rộng mẫu này thành mức kích hoạt ở toàn bộ mạng hoặc các mức nhu cầu.

{table}

Xem AFFECTED_EXPERIMENTS.csv và REQUIRED_RERUN_PLAN.md. Công việc dừng sau pilot. Không mô hình nào được huấn luyện lại trong 5.47.
"""
    ru = f"""# 5.47 · Аудит и исправление единицы занятости

TraCI Lane API SUMO 1.28.0 возвращает долю. На полосе 100 м автомобили длиной 5, 50, 80 и 95 м дали 0,05, 0,50, 0,80 и 0,95. Пустая полоса дала 0. [Lane.cpp]({LANE}) · [MSLane.cpp]({NETTO})

Деление на 100 исказило три признака в 36D и 40D. Нормированное число стоящих автомобилей и маска действий сохранились. При 0,95 исправленная прокси равна 0,15 и даёт штраф 0,015 при λ = 0,10 для одной полосы. При 0,80 полоса считается насыщенной, величина штрафа равна нулю.

В 5.42 обнаружено {evidence['historical']['5.42_proxy_zero_rows']}/{evidence['historical']['5.42_proxy_rows']} нулевых записей. В 5.44 все 16 проверенных показателей движения совпали в парах {matches}. Сравнение не устанавливает побайтовое равенство файлов TripInfo. Эти результаты сохраняются как данные прежней реализации. Они не подтверждают эффект исправленного штрафа.

{caveat_ru}

T_LB изменилась в {changed}/8 пар 36D. Разность исправленного и прежнего вариантов лежит в [{min(deltas):+.3f}, {max(deltas):+.3f}] с. Это чувствительность прежних весов к изменению входа. Результат после повторного обучения неизвестен.

Архив 5.45 позволяет восстановить шкалу занятости и пересчитать группы несогласий. Доля полос с занятостью ≥ 0,80 на прежних траекториях при масштабах 4–6 равна {old_rate:.4%}. Максимум восстановленной сырой величины равен {evidence['5.45_rebinned_trace']['maximum_reconstructed_raw_occupancy']:.6f}. Исходное значение сохраняется, а ограничение сверху единицей применяется при вычислении признаков и штрафа. Результаты записаны в legacy_545_rebinned_occupancy.csv. Значение зависит от нагрузки и набора полос. Занятость нетто учитывает длину кузовов, поэтому интервалы между автомобилями снижают показатель даже при заторе.

На восьми исправленных запусках 36D максимум сырой занятости равен {max_occ:.6f}, наибольший p99 равен {max_p99:.6f}. Доля полос с занятостью ≥ 0,80 лежит в [{lanes_ge[0]:.6%}, {lanes_ge[1]:.6%}]. В вариантах с λ > 0 доля решений со штрафом лежит в [{activation[0]:.6%}, {activation[1]:.6%}]. Файл pilot_results.csv содержит p95, p99, p99.9 и максимум. Порог 0,80 сохранён. При редком сигнале проверка порога требует заранее зафиксированных сценариев разработки с повышенной загрузкой. Пилот не обобщается на всю сеть и все уровни спроса.

{table}

План повторов приведён в REQUIRED_RERUN_PLAN.md. Массовое переобучение не запускалось.
"""
    for lang,text in [('VI',vn),('RU',ru)]:
        with (OUT/f'OCCUPANCY_CORRECTION_REPORT_{lang}.md').open('x',encoding='utf-8') as file:
            file.write(text)
    with (OUT/'REQUIRED_RERUN_PLAN.md').open('x',encoding='utf-8') as f:
        f.write("""# Kế hoạch chạy lại sau 5.47

1. Khóa mã corrected và quy tắc occupancy theo Lane API. Kiểm tra observation 36D/40D, threshold 0,80, dấu pressure, mask và scale. Giữ seed, mạng, reward ngoài occupancy và ngân sách tương đương. Giữ archive và hash của series legacy.
2. Huấn luyện lại các nhánh V2 36D và V3 40D dùng cho kết luận về Neighbor/generalization, cả PPO lẫn Q-learning/DQN, bao gồm QP/QPN nếu dùng so sánh pressure. Ghi checkpoint giữa kỳ để làm lại 5.33 và 5.41. Đánh giá lại các nhánh RL của 5.34–5.40.
3. Chạy lại 5.42 với signed/QN/ABS/SP/ABS-SP đã sửa, khóa selection trên dev và kiểm tra penalty thực sự kích hoạt. Nếu cần đánh giá ngưỡng khác, đăng ký trước lưới và tiêu chí, chỉ dùng dev. Thực hiện lại 5.43 với bốn nhánh A/B/C/D corrected.
4. Khóa mô hình, dự đoán và phân tích rồi tạo tập xác nhận tổng hợp mới ngoài 950xx đã quan sát. Chạy lại 5.44 FULL với cả FT/MP trên tuyến mới để có cặp đúng. Lưu 950xx như archive nghiên cứu và đối chứng hồi cứu.
5. 5.38 dùng policy 32D độc lập occupancy. Giữ các quỹ đạo, TripInfo và chỉ số giao thông của 5.38. Dùng bảng đã sửa nhãn trong legacy_538_relabelled/. 5.45 đã được tái phân nhóm occupancy trên quỹ đạo cũ sau khi xác minh trường legacy chưa chạm trần clip. Chạy lại quỹ đạo PPO 36D/40D nếu muốn kết luận về corrected. Điểm pressure, hành động MP và các chỉ số giao thông của lần chạy MP có thể bảo lưu.
6. Giữ log thời gian 5.46 cho phần triển khai legacy. Lặp benchmark với corrected policy và pipeline lấy feature đã sửa trước khi so sánh latency corrected. Giữ các lượt FT/MP nếu protocol và mục tiêu so sánh khớp, đo lại đối chứng khi điều kiện chạy thay đổi.

Có thể bảo lưu tuyến, mạng, lịch seed, nguồn movement, giao thức thống kê, các chỉ số độc lập occupancy trong baseline native và mọi artifact lịch sử với đúng mô tả phạm vi. Không dùng checkpoint cũ trong đánh giá corrected confirmatory. Pilot 5.47 là chẩn đoán frozen-weight. Dừng tại đây trước khi huấn luyện lại hàng loạt.
""")


def main():
    rows = core.csv_read(OUT/'pilot_results.csv')
    need(len(rows)==18 and all(r['diagnostic']==TAG for r in rows),'Incomplete diagnostic pilot')
    evidence = {'status':'COMPLETE','unit':'net occupied vehicle length / lane length, dimensionless fraction',
                'api':'traci.lane.getLastStepOccupancy','sumo_version':'1.28.0',
                'scope':'Lane, neither LaneArea nor InductionLoop queried',
                'source_urls':[LANE,NETTO],
                'actual_calibration':core.csv_read(OUT/'raw_occupancy_validation.csv'),
                'source_inventory':inventory(),'historical':historical(),
                '5.45_rebinned_trace':corrected_replay_bins(),
                '5.38_relabelled_32d_replay':correct_538_labels(),
                'affected_checkpoint_files':affected_checkpoint_inventory(),
                'historical_hashes_verified':old_manifest(),'pilot_plan_sha':sha(OUT/'pilot_plan.json'),
                'pilot_cases':len(rows),'pilot_verification':verify_pilot(rows),'training_steps':0}
    write(OUT/'OCCUPANCY_UNIT_AUDIT.json',evidence)
    data = [dict(experiment=x,affected=y,action=z) for x,y,z in IMPACT]
    data[-1]['affected'] = (f"{evidence['historical']['5.46_rl_runs']} historical RL timings, "
                            f"{evidence['historical']['5.46_native_runs']} native FT/MP timings")
    core.csv_write(OUT/'AFFECTED_EXPERIMENTS.csv',data)
    core.csv_write(OUT/'pilot_paired_differences.csv',paired(rows))
    documents(rows,evidence)
    archive = OUT/ARCHIVE
    paths = [p for p in OUT.iterdir() if p.is_file() and p!=archive]
    paths += [p for p in (OUT/'calibration').iterdir() if p.is_file()]
    paths += [p for p in (OUT/'pilot_cases').rglob('*') if p.is_file()]
    paths += [p for p in (OUT/'legacy_538_relabelled').rglob('*.csv')]
    paths += [Path(__file__), core.ROOT/'tests/occupancy_corrected_v5.py',core.ROOT/'tests/step_5_47_occupancy_audit.py']
    with ZipFile(archive,'x',ZIP_DEFLATED) as z:
        for p in sorted(paths):
            name = p.relative_to(OUT).as_posix() if OUT in p.parents else core.rel(p)
            z.write(p,name)
    with ZipFile(archive) as z:
        need(z.testzip() is None,'Step 5.47 archive CRC')
    print(archive,flush=True)


if __name__=='__main__':
    main()
