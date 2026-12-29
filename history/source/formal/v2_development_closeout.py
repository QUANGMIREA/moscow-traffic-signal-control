r"""STEP 5.26 — READ-ONLY DEVELOPMENT CLOSEOUT of V2 frozen 40-case grid.

Place this NEW script beside tests/v2_formal_development_grid.py.

Windows CMD, project root:
  .\.venv\Scripts\python.exe tests\v2_development_closeout.py --self-test
  .\.venv\Scripts\python.exe tests\v2_development_closeout.py --audit
  .\.venv\Scripts\python.exe tests\v2_development_closeout.py --report

--audit reads the 40 existing development metadata/TripInfo, frozen plan,
checkpoints, and the saved development summary via step 5.25 verification.
--report writes NEW, non-overwriting audit JSON/CSV/Markdown ONLY under
v2_internal_development_v1/closeout_5_26_NOT_EXTERNAL_VALIDATION.
No SUMO, no training, no old validation 620xx, no held-out TEST 730xx.
No checkpoint, seed, policy or beta selection.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

import v2_formal_development_grid as development

ARMS = ('PPO-Q','PPO-QN','PPO-QP','PPO-QPN')
SEEDS = (11,22,33,44,55)
DEMANDS = (51007,51008)
REPORT_DIR = development.OUTPUT / 'closeout_5_26_NOT_EXTERNAL_VALIDATION'
SAVED_SUMMARY = development.OUTPUT / 'development_summary_NO_SELECTION_v1.json'

def need(test, message):
    if not test:
        raise RuntimeError(message)

def compare_json_structure(a, b, path='$'):
    """Strictly compare round-tripped numbers, metadata and nested summaries."""
    if isinstance(a, dict):
        need(isinstance(b, dict) and set(a) == set(b), f'{path}: keys mismatch')
        for key, value in a.items():
            compare_json_structure(value,b[key],path+'.'+str(key))
    elif isinstance(a, list):
        need(isinstance(b,list) and len(a)==len(b),f'{path}: array size mismatch')
        for i, value in enumerate(a):
            compare_json_structure(value,b[i],path+f'[{i}]')
    elif isinstance(a,bool) or a is None or isinstance(a,str):
        need(type(a) is type(b) and a==b,f'{path}: value mismatch')
    elif isinstance(a,(float,int)):
        need(type(b) in (float,int) and math.isfinite(a) and math.isfinite(b) and
             math.isclose(a,b,rel_tol=0,abs_tol=1e-8),f'{path}: number mismatch')
    else:
        raise TypeError(f'Unexpected JSON type: {type(a)} at {path}')

def summarize_development(rows):
    need(len(rows)==40,'Expected 40 source cases')
    indexed={}
    for r in rows:
        key=(r['variant'],int(r['training_seed']),int(r['development_demand_seed']))
        need(key not in indexed,'Duplicate case in development grid')
        indexed[key]=r
    need(set(indexed)=={(a,s,d) for a in ARMS for s in SEEDS for d in DEMANDS},
         'Case grid does not exactly match frozen 4x5x2')
    variant_table=[]
    for arm in ARMS:
        cases=[indexed[(arm,s,d)] for s in SEEDS for d in DEMANDS]
        valid=[r for r in cases if r['waiting_ranking_eligible']]
        # The eligible-only waiting mean is deliberately suppressed if ANY case fails.
        waiting=mean(float(r['cohort_waiting_s_IF_ELIGIBLE']) for r in valid) if len(valid)==10 else None
        variant_table.append({
            'variant':arm,
            'runs':len(cases),
            'eligible':len(valid),
            'ineligible':len(cases)-len(valid),
            'teleports':sum(int(r['teleports']) for r in cases),
            'unfinished_total':sum(int(r['all_demand_unfinished']) for r in cases),
            'cohort_unfinished_total':sum(int(r['cohort_unfinished']) for r in cases),
            'mean_cohort_completion_fraction':mean(float(r['cohort_completed'])/1200 for r in cases),
            'cohort_waiting_mean_s_ONLY_IF_ALL_10_ELIGIBLE':waiting,
        })
    block_rows=[]
    for s in SEEDS:
        for d in DEMANDS:
            rec={a:indexed[(a,s,d)] for a in ARMS}
            eligible=all(r['waiting_ranking_eligible'] for r in rec.values())
            interaction=(
                float(rec['PPO-QPN']['cohort_waiting_s_IF_ELIGIBLE'])-
                float(rec['PPO-QP']['cohort_waiting_s_IF_ELIGIBLE'])-
                float(rec['PPO-QN']['cohort_waiting_s_IF_ELIGIBLE'])+
                float(rec['PPO-Q']['cohort_waiting_s_IF_ELIGIBLE'])
            ) if eligible else None
            block_rows.append({
                'training_seed':s,
                'development_demand_seed':d,
                'all_four_eligible':eligible,
                'PPO_Q_waiting_s_if_eligible':rec['PPO-Q']['cohort_waiting_s_IF_ELIGIBLE'],
                'PPO_QN_waiting_s_if_eligible':rec['PPO-QN']['cohort_waiting_s_IF_ELIGIBLE'],
                'PPO_QP_waiting_s_if_eligible':rec['PPO-QP']['cohort_waiting_s_IF_ELIGIBLE'],
                'PPO_QPN_waiting_s_if_eligible':rec['PPO-QPN']['cohort_waiting_s_IF_ELIGIBLE'],
                'waiting_2x2_interaction_s_CONDITIONAL':interaction,
                'PPO_QPN_teleports':int(rec['PPO-QPN']['teleports']),
                'PPO_QPN_unfinished':int(rec['PPO-QPN']['all_demand_unfinished']),
                'PPO_QPN_cohort_unfinished':int(rec['PPO-QPN']['cohort_unfinished']),
            })
    failures=[]
    for arm in ARMS:
        for s in SEEDS:
            for d in DEMANDS:
                r=indexed[(arm,s,d)]
                if not r['waiting_ranking_eligible']:
                    failures.append({
                        'variant':arm,'training_seed':s,'development_demand_seed':d,
                        'arrived':int(r['arrived']),'expected_fleet':1312,
                        'teleports':int(r['teleports']),
                        'all_demand_unfinished':int(r['all_demand_unfinished']),
                        'cohort_completed':int(r['cohort_completed']),
                        'cohort_size':1200,
                        'cohort_unfinished':int(r['cohort_unfinished']),
                    })
    return {
        'scope':'POST_HOC_INTERNAL_DEVELOPMENT_READ_ONLY_NO_SELECTION',
        'runs':len(rows),
        'eligible_runs':sum(int(r['waiting_ranking_eligible']) for r in rows),
        'all_four_eligible_blocks':sum(int(r['all_four_eligible']) for r in block_rows),
        'variant_summary':variant_table,
        'paired_blocks':block_rows,
        'ineligible_runs':failures,
        'no_selection':'NO POLICY, BETA OR SEED SELECTED',
        'non_independence':'V2 development demand 51007/51008 previously used in V1 training history',
        'do_not_access_test':'73001–73005 HELD OUT AND NOT OPENED',
        'interpretation':'Conditional 2x2 interaction is DESCRIPTIVE ONLY on complete cases, not a full-grid causal effect',
    }

def audit_real():
    plan, plan_sha, routes, specs, checks, completed, missing = development.audit(verbose=False)
    need(not missing and len(completed)==40,'Development grid must pass existing full audit 40/40')
    need(SAVED_SUMMARY.is_file(),f'Missing saved step 5.25 summary: {SAVED_SUMMARY}')
    saved=json.loads(SAVED_SUMMARY.read_text(encoding='utf-8'))
    recomputed=development.summarize(completed,plan_sha)
    compare_json_structure(recomputed,saved)
    report=summarize_development(completed)
    need(report['eligible_runs']==sum(a['eligible_runs'] for a in recomputed['arms']),
         'Eligibility count does not match original summary')
    need(report['all_four_eligible_blocks']==recomputed['all_four_eligible_blocks'],
         'All-four paired blocks mismatch with original summary')
    arm_by_name={a['variant']:a for a in recomputed['arms']}
    for r in report['variant_summary']:
        prior=arm_by_name[r['variant']]
        need(r['eligible']==prior['eligible_runs'] and
             r['teleports']==prior['sum_teleports'] and
             r['unfinished_total']==prior['sum_unfinished_all_demand'],
             'Variant aggregate inconsistent with step 5.25 source')
        compare_json_structure(prior['mean_waiting_s_IF_ALL_TEN_ELIGIBLE'],
                               r['cohort_waiting_mean_s_ONLY_IF_ALL_10_ELIGIBLE'])
    original_blocks={(b['training_seed'],b['development_demand_seed']):b for b in recomputed['paired_seed_demand_blocks']}
    for r in report['paired_blocks']:
        b=original_blocks[(r['training_seed'],r['development_demand_seed'])]
        need(r['all_four_eligible']==b['all_four_eligible'],'Paired eligibility drift')
        compare_json_structure(b['waiting_2x2_interaction_s_IF_ALL_ELIGIBLE'],
                               r['waiting_2x2_interaction_s_CONDITIONAL'])
    return report, plan_sha, development.digest(SAVED_SUMMARY)

def markdown(report,plan_sha,summary_sha):
    text=[
        '# BƯỚC 5.26 — ĐÓNG ĐÁNH GIÁ DEVELOPMENT V2 (KHÔNG PHẢI TEST)',
        '',
        '**Trạng thái:** READ-ONLY AUDITED; không chọn checkpoint, training seed, chính sách hoặc β.',
        '',
        f'- Mã băm SHA-256 kế hoạch huấn luyện: `{plan_sha}`.',
        f'- Mã băm SHA-256 summary 5.25: `{summary_sha}`.',
        f'- Đã kiểm toán: **{report["runs"]}/40** lượt; đủ điều kiện **{report["eligible_runs"]}/40**.',
        f'- Các khối 2×2 với đủ bốn lượt hợp lệ: **{report["all_four_eligible_blocks"]}/10**.',
        '',
        '## Kết quả theo biến thể',
        '',
        '| Biến thể | Hợp lệ | Teleport | Chưa hoàn thành (toàn fleet) | Waiting (giây/xe, chỉ nếu đủ 10/10) |',
        '|---|---:|---:|---:|---:|',
    ]
    for v in report['variant_summary']:
        w=v['cohort_waiting_mean_s_ONLY_IF_ALL_10_ELIGIBLE']
        text.append(f'| {v["variant"]} | {v["eligible"]}/10 | {v["teleports"]} | {v["unfinished_total"]} | {w:.5f} |' if w is not None else
                    f'| {v["variant"]} | {v["eligible"]}/10 | {v["teleports"]} | {v["unfinished_total"]} | N/A — có lượt thất bại |')
    text.extend(['','## Những trường hợp không hợp lệ','','| Biến thể | Training seed | Demand | Xe đến đích | Teleport | Chưa hoàn thành | Cohort hoàn thành |','|---|---:|---:|---:|---:|---:|---:|'])
    for f in report['ineligible_runs']:
        text.append(f'| {f["variant"]} | {f["training_seed"]} | {f["development_demand_seed"]} | {f["arrived"]}/1312 | {f["teleports"]} | {f["all_demand_unfinished"]} | {f["cohort_completed"]}/1200 |')
    text.extend(['','## Giới hạn của phép phân tích','',
      '1. Development demand `51007–51008` từng xuất hiện trong quá trình huấn luyện V1; **không độc lập với toàn bộ lịch sử nghiên cứu**.',
      '2. Các trị số waiting time được tính từ **cohort 1.200 xe** theo TripInfo, trung bình mỗi lượt rồi trung bình theo các training seed và demand; tuyệt đối không dùng completed-only waiting của lượt thất bại để xếp hạng.',
      '3. Dùng 8/10 khối đủ điều kiện chỉ cho tương tác ablation **mang tính mô tả có điều kiện**; không đại diện đủ 10 khối vì thiếu hai lượt QPN không ngẫu nhiên.',
      '4. β = 0,10 là quyết định thiết kế hậu nghiệm, không phải β được chọn thành công ở protocol V1.',
      '5. Các lần teleport ghi trong training không thay thế kết quả đánh giá development. Phạm vi điều khiển là ba TLS tại hai giao lộ vật lý.',
      '6. Chưa kiểm định thống kê, chưa tuyên bố V2 cải thiện V1 và chưa đọc validation cũ `620xx` hay tập test `730xx`.',
      '',
      '**Quyết định lưu hồ sơ:** Khép lại development V2 với 38/40 lượt đạt điều kiện; không hiệu chỉnh β, chọn seed, hoặc loại bỏ hai thất bại. Cần tách rõ câu hỏi “đánh giá external test theo protocol đã khóa” và “thử nghiệm cải tiến tiếp theo” trước bất kỳ lần chạy mới nào.',
      ''])
    return '\n'.join(text)

def write_new(path, content):
    with path.open('x',encoding='utf-8',newline='') as f:
        f.write(content)

def self_test():
    test=[]
    for a in ARMS:
        for s in SEEDS:
            for d in DEMANDS:
                wait={'PPO-Q':27,'PPO-QN':28,'PPO-QP':29,'PPO-QPN':30}[a]
                valid=not (a=='PPO-QPN' and d==51008 and s in (33,44))
                unfinish=361 if s==33 else 446
                tele=73 if s==33 else 91
                test.append({'variant':a,'training_seed':s,'development_demand_seed':d,
                             'waiting_ranking_eligible':valid,
                             'cohort_waiting_s_IF_ELIGIBLE':wait if valid else None,
                             'teleports':0 if valid else tele,
                             'all_demand_unfinished':0 if valid else unfinish,
                             'cohort_unfinished':0 if valid else unfinish,
                             'cohort_completed':1200 if valid else 1200-unfinish,
                             'arrived':1312 if valid else 1312-unfinish})
    report=summarize_development(test)
    need(report['runs']==40 and report['eligible_runs']==38 and report['all_four_eligible_blocks']==8,
         'Synthetic grid completion mismatch')
    need([x['eligible'] for x in report['variant_summary']]==[10,10,10,8],
         'Synthetic arm failure counts mismatch')
    need(report['variant_summary'][-1]['cohort_waiting_mean_s_ONLY_IF_ALL_10_ELIGIBLE'] is None,
         'Failed cases must not produce main waiting rank')
    need(len(report['ineligible_runs'])==2 and sum(x['teleports'] for x in report['ineligible_runs'])==164 and
         sum(x['all_demand_unfinished'] for x in report['ineligible_runs'])==807,
         'Failure accounting wrong')
    need([x['waiting_2x2_interaction_s_CONDITIONAL'] for x in report['paired_blocks']].count(None)==2,
         'Paired-block exclusion mismatch')
    md=markdown(report,'a'*64,'b'*64)
    need('38/40' in md and 'N/A' in md and '807' in md,'Markdown should include loss cases')
    compare_json_structure({'x':12.0,'nested':[True,None]},{'x':12,'nested':[True,None]})
    try:
        compare_json_structure({'x':[1]},{'x':[2]})
    except RuntimeError:
        pass
    else:
        raise RuntimeError('Mismatch detector failed')
    print('PASS: 4x5x2 complete synthetic source; 38/40 eligible; 8/10 paired blocks')
    print('PASS: two QPN failures preserved, 164 teleports, 807 fleet unfinished')
    print('PASS: no invalid-run waiting aggregation; mismatch detection rejects drift')
    print('PASS: self-test reads NO project files; writes NO files')
    print('STEP 5.26 SELF-TEST COMPLETED')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    for action in ('self-test','audit','report'):
        g.add_argument('--'+action,action='store_true')
    args=p.parse_args()
    print('='*90)
    print('STEP 5.26 — DEVELOPMENT V2 CLOSEOUT (NO SELECTION, NO EXTERNAL TEST)')
    print('='*90)
    if args.self_test:
        return self_test()
    report, plan_sha, summary_sha=audit_real()
    print('PASS: recomputed 40 original run records and TripInfo against metadata/checkpoint/route SHA256')
    print('PASS: original saved summary equals recomputed 5.25 source summary')
    print(f'PASS: runs={report["runs"]}/40 eligible={report["eligible_runs"]}/40 paired_2x2={report["all_four_eligible_blocks"]}/10')
    for v in report['variant_summary']:
        print(f'  {v["variant"]}: eligible={v["eligible"]}/10 teleports={v["teleports"]} '
              f'unfinished={v["unfinished_total"]} waiting_all10={v["cohort_waiting_mean_s_ONLY_IF_ALL_10_ELIGIBLE"]}')
    for x in report['ineligible_runs']:
        print(f'  INELIGIBLE: {x["variant"]} train={x["training_seed"]} demand={x["development_demand_seed"]} '
              f'arrived={x["arrived"]}/1312 teleports={x["teleports"]} unfinished={x["all_demand_unfinished"]}')
    print('Old V1 validation 620xx and held-out TEST 730xx: NOT ACCESSED')
    if args.audit:
        print('READ-ONLY AUDIT COMPLETED — no file written');return
    need(not REPORT_DIR.exists(),f'Refusing to overwrite existing report dir: {REPORT_DIR}')
    REPORT_DIR.mkdir(parents=True,exist_ok=False)
    with (REPORT_DIR/'paired_blocks_CONDITIONAL.csv').open('x',encoding='utf-8',newline='') as f:
        dw=csv.DictWriter(f,fieldnames=list(report['paired_blocks'][0]));dw.writeheader();dw.writerows(report['paired_blocks'])
    with (REPORT_DIR/'variant_summary.csv').open('x',encoding='utf-8',newline='') as f:
        dw=csv.DictWriter(f,fieldnames=list(report['variant_summary'][0]));dw.writeheader();dw.writerows(report['variant_summary'])
    write_new(REPORT_DIR/'v2_development_closeout_NO_SELECTION.json',
              json.dumps({**report,'frozen_plan_sha256':plan_sha,'saved_summary_sha256':summary_sha},ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    write_new(REPORT_DIR/'Bao_cao_5_26_dong_development_V2.md',markdown(report,plan_sha,summary_sha))
    print(f'SAVED: {REPORT_DIR}')
    print('STEP 5.26 READ-ONLY-SOURCE REPORT COMPLETED — NO MODEL/BETA/SEED SELECTION')

if __name__=='__main__':
    main()
