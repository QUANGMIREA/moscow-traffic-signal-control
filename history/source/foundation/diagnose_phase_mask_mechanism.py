"""STEP 5.20p — READ-ONLY paired action-mask, switch-counter and queue audit.

Post-hoc, validation 62002, beta=0.03 train seed=11. Reads the frozen,
exactly-reproduced 5.20n replay traces, uses 5.20o's existing integrity
checker, and NEVER runs SUMO, loads a checkpoint, accesses test, or chooses beta.

Copy this file into tests beside diagnose_temporal_onset.py. Commands:
 .\\.venv\\Scripts\\python.exe tests\\diagnose_phase_mask_mechanism.py --self-test
 .\\.venv\\Scripts\\python.exe tests\\diagnose_phase_mask_mechanism.py --dry-run
 .\\.venv\\Scripts\\python.exe tests\\diagnose_phase_mask_mechanism.py --run
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from diagnose_temporal_onset import (
    AGENTS, BINS, OUTPUT as ONSET_OUTPUT, PAIR, TIMES, VARIANTS,
    audit_inputs, first_sustained, read_csv, require, sha, write_csv,
)

BASE = PAIR.parents[1]
OUTPUT = BASE / 'beta_phase_mask_mechanism_v1' / 'pair_beta0.03_seed11'
FOCUS_LANE = '201451452#0_2'
SECOND_EDGE = '1052523128#0'
KEYS = ('accepted_switches_cumulative', 'forced_switches_cumulative',
        'rejected_switches_cumulative')


def safe_int(v, label):
    try:
        n=int(v)
        require(str(n)==str(v).strip(), f'Non-integer {label}: {v}')
        return n
    except (ValueError, TypeError):
        raise RuntimeError(f'Non-integer {label}: {v}')


def parse_trace(rows, variant):
    """Validate 840 x 3 rows and return (agent,time) -> row, ordered."""
    seen={}
    for r in rows:
        a=r['agent']; t=safe_int(r['time_s'],'time_s')
        require(r['variant']==variant and a in AGENTS and t in TIMES,
                f'Unexpected TLS row: {variant} {a} {t}')
        k=(a,t)
        require(k not in seen, f'Duplicate TLS record: {variant} {k}')
        for c in ('mask_switch','mask_keep','requested_action'):
            require(safe_int(r[c],c) in (0,1),f'Not binary: {variant} {k} {c}')
        keep=int(r['mask_keep']);switch=int(r['mask_switch']); act=int(r['requested_action'])
        require(keep or switch,f'No valid action: {variant} {k}')
        require(bool((keep,switch)[act]),f'Illegal masked action: {variant} {k}')
        for c in KEYS:
            require(safe_int(r[c],c)>=0,'Negative switch counter')
        for c in ('incoming_halting_vehicles','incoming_vehicles','qnorm'):
            n=float(r[c]);require(math.isfinite(n) and n>=0,f'Bad {c} at {variant} {k}')
        require(safe_int(r['phase_index'],'phase_index') in (0,1,2,3),
                f'Unexpected phase index at {variant} {k}')
        seen[k]=r
    require(len(seen)==len(AGENTS)*840 and
            all((a,t) in seen for a in AGENTS for t in TIMES),
            f'Incorrect {variant} TLS trace coverage: {len(seen)}')
    for a in AGENTS:
        prev={c:0 for c in KEYS}
        for t in TIMES:
            r=seen[a,t]
            for c in KEYS:
                v=int(r[c]);require(v>=prev[c],f'Counter regression {variant} {a} {c} t={t}')
                prev[c]=v
        require(int(seen[a,4200]['rejected_switches_cumulative'])==0,
                f'Unexpected invalid action under masking: {variant} {a}')
    return seen


def class_mask(r):
    keep=int(r['mask_keep']);switch=int(r['mask_switch'])
    return 'both' if (keep and switch) else ('only_switch' if switch else 'only_keep')


def compute(trace_qp,trace_qpn):
    paired=[]; by_window=[]; queue_windows=[]
    first_all_different={}; first_optional_different={}
    for a in AGENTS:
        earliest_phase=None; earliest_action=None; earliest_optional=None
        for start in BINS:
            ticks=[t for t in TIMES if ((t-1)//300)*300==start]
            require(len(ticks)==60,f'Bad window {start}')
            counters={}
            for var,trace in [('PPO-QP',trace_qp),('PPO-QPN',trace_qpn)]:
                metrics=Counter()
                for t in ticks:
                    r=trace[a,t]; mask_type=class_mask(r);act=int(r['requested_action'])
                    metrics[f'mask_{mask_type}']+=1
                    metrics['requested_switch']+=act
                    metrics['voluntary_switch_requests']+=int(act==1 and mask_type=='both')
                    metrics['forced_only_switch_requests']+=int(act==1 and mask_type=='only_switch')
                    metrics['incoming_halting_total']+=float(r['incoming_halting_vehicles'])
                    metrics['incoming_vehicle_total']+=float(r['incoming_vehicles'])
                    metrics['qnorm_total']+=float(r['qnorm'])
                    metrics[f'phase_{int(r["phase_index"])}']+=1
                prior=(trace[a,start][KEYS[0]] if start else None)
                prev= {c: int(trace[a,start][c]) if start else 0 for c in KEYS}
                last=trace[a,start+300]
                for c in KEYS:
                    metrics[c+'_window']=int(last[c])-prev[c]
                    require(metrics[c+'_window']>=0,f'Negative counter delta {var} {a} {start} {c}')
                require(sum(metrics[f'mask_{x}'] for x in ('both','only_switch','only_keep'))==60,
                        'Mask group count incorrect')
                counters[var]=metrics
                by_window.append({
                    'variant':var, 'agent':a,'window_start_s':start,'window_end_s':start+300,
                    'mask_both_ticks':metrics['mask_both'],
                    'mask_only_switch_ticks':metrics['mask_only_switch'],
                    'mask_only_keep_ticks':metrics['mask_only_keep'],
                    'requested_switch_ticks':metrics['requested_switch'],
                    'voluntary_switch_requests_when_both_allowed':metrics['voluntary_switch_requests'],
                    'forced_only_switch_requests':metrics['forced_only_switch_requests'],
                    'voluntary_request_rate_among_both_allowed':round(
                        metrics['voluntary_switch_requests']/metrics['mask_both'],6)
                        if metrics['mask_both'] else None,
                    'accepted_switch_counter_delta':metrics[KEYS[0]+'_window'],
                    'forced_max_green_counter_delta':metrics[KEYS[1]+'_window'],
                    'rejected_switch_counter_delta':metrics[KEYS[2]+'_window'],
                    'observed_phase0_fraction':round(metrics['phase_0']/60,6),
                    'observed_phase1_fraction':round(metrics['phase_1']/60,6),
                    'observed_phase2_fraction':round(metrics['phase_2']/60,6),
                    'observed_phase3_fraction':round(metrics['phase_3']/60,6),
                    'mean_incoming_halting':round(metrics['incoming_halting_total']/60,6),
                    'mean_incoming_vehicles':round(metrics['incoming_vehicle_total']/60,6),
                    'mean_qnorm':round(metrics['qnorm_total']/60,8),
                })
            m=counters
            queue_windows.append({
                'agent':a,'window_start_s':start,'window_end_s':start+300,
                'QP_mean_incoming_halting':round(m['PPO-QP']['incoming_halting_total']/60,6),
                'QPN_mean_incoming_halting':round(m['PPO-QPN']['incoming_halting_total']/60,6),
                'QPN_minus_QP_incoming_halting':round((m['PPO-QPN']['incoming_halting_total']-
                                                     m['PPO-QP']['incoming_halting_total'])/60,6),
                'QP_accepted_counter_delta':m['PPO-QP'][KEYS[0]+'_window'],
                'QPN_accepted_counter_delta':m['PPO-QPN'][KEYS[0]+'_window'],
                'QP_forced_counter_delta':m['PPO-QP'][KEYS[1]+'_window'],
                'QPN_forced_counter_delta':m['PPO-QPN'][KEYS[1]+'_window'],
            })
            for t in ticks:
                qp=trace_qp[a,t]; qpn=trace_qpn[a,t]
                masks_match=(qp['mask_keep']==qpn['mask_keep'] and qp['mask_switch']==qpn['mask_switch'])
                actions_differ=(qp['requested_action']!=qpn['requested_action'])
                phases_differ=(qp['phase_index']!=qpn['phase_index'])
                both_optional=masks_match and class_mask(qp)=='both'
                if phases_differ and earliest_phase is None: earliest_phase=t
                if actions_differ and earliest_action is None: earliest_action=t
                if actions_differ and both_optional and earliest_optional is None: earliest_optional=t
                paired.append({
                    'agent':a,'time_s':t,'window_start_s':start,
                    'QP_phase_index':int(qp['phase_index']), 'QPN_phase_index':int(qpn['phase_index']),
                    'QP_phase_state':qp['phase_state'], 'QPN_phase_state':qpn['phase_state'],
                    'phase_index_differs':int(phases_differ),
                    'QP_mask':class_mask(qp), 'QPN_mask':class_mask(qpn),
                    'masks_identical':int(masks_match),
                    'QP_action':int(qp['requested_action']), 'QPN_action':int(qpn['requested_action']),
                    'actions_differ':int(actions_differ),
                    'both_had_two_choices':int(both_optional),
                    'different_action_when_both_had_two_choices':int(actions_differ and both_optional),
                    'QP_incoming_halting':float(qp['incoming_halting_vehicles']),
                    'QPN_incoming_halting':float(qpn['incoming_halting_vehicles']),
                    'QPN_minus_QP_incoming_halting':float(qpn['incoming_halting_vehicles'])-float(qp['incoming_halting_vehicles']),
                })
        first_all_different[a]={
            'first_observed_phase_difference_s':earliest_phase,
            'first_requested_action_difference_s':earliest_action,
            'first_different_action_when_both_masks_allow_both_s':earliest_optional,
        }
    require(len(paired)==2520 and len(by_window)==84 and len(queue_windows)==42,'Bad output coverage')
    return paired,by_window,queue_windows,first_all_different


def focus_lane_summary():
    collected={}
    for var in VARIANTS:
        path=PAIR/var/'lanes_5sec.csv'
        rows=read_csv(path,{'variant','time_s','lane_id','edge_id',
                            'halting_vehicles','lane_occupancy_pct','mean_speed_mps',
                            'incoming_for_agents'})
        sub={}
        for r in rows:
            if r['lane_id']==FOCUS_LANE:
                t=safe_int(r['time_s'],'lane time')
                require(t in TIMES and t not in sub and r['variant']==var,'Bad focus lane sample')
                sub[t]=r
        require(len(sub)==840,f'Missing focus lane samples {var}: {len(sub)}')
        collected[var]=sub
    out=[]
    for start in BINS:
        selected=[t for t in TIMES if (t-1)//300*300==start]
        def avg(var,col): return sum(float(collected[var][t][col]) for t in selected)/60
        qp=avg('PPO-QP','halting_vehicles'); qpn=avg('PPO-QPN','halting_vehicles')
        out.append({'lane_id':FOCUS_LANE,'window_start_s':start,
                    'QP_mean_halting':round(qp,5),'QPN_mean_halting':round(qpn,5),
                    'QPN_minus_QP_halting':round(qpn-qp,5),
                    'QP_mean_occupancy_pct':round(avg('PPO-QP','lane_occupancy_pct'),5),
                    'QPN_mean_occupancy_pct':round(avg('PPO-QPN','lane_occupancy_pct'),5),
                    'QP_mean_speed_mps':round(avg('PPO-QP','mean_speed_mps'),5),
                    'QPN_mean_speed_mps':round(avg('PPO-QPN','mean_speed_mps'),5)})
    return out


def source_integrity():
    # Explicitly reuses all integrity and cross-reconciliation checks from 5.20o.
    meta,edges,lanes,lane_ids,tls,files=audit_inputs()
    prior=ONSET_OUTPUT/'temporal_onset_summary.json'
    require(prior.is_file(),'5.20o output summary missing. Do not rerun or overwrite old diagnosis.')
    obj=json.loads(prior.read_text(encoding='utf-8'))
    require(obj['status']=='POSTHOC_TEMPORAL_ONSET_DESCRIPTIVE' and
            obj['frozen_selection_status']=='NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT' and
            obj['held_out_test_accessed'] is False,
            '5.20o summary status mismatch')
    rel_hashes={str(p.relative_to(PAIR)):sha(p) for p in files}
    require(obj['source_files_sha256']==rel_hashes,
            'Frozen 5.20n files changed since 5.20o!')
    # We now demand a stronger raw TLS schema than 5.20o needed.
    needed={'variant','time_s','agent','phase_index','phase_state',
            'mask_keep','mask_switch','requested_action',
            'incoming_halting_vehicles','incoming_vehicles','qnorm',*KEYS}
    traces={}
    for var in VARIANTS:
        traces[var]=parse_trace(read_csv(PAIR/var/'tls_5sec.csv',needed),var)
    return traces, {'5.20o_summary_sha256':sha(prior),
                    '5.20n_input_file_sha256':rel_hashes}


def self_test():
    # Synthetic action classification, demand for two-choice vs forced.
    test={'mask_keep':'1','mask_switch':'1','requested_action':'1'}
    require(class_mask(test)=='both','Both-mask classification failed')
    require(class_mask(dict(test,mask_keep='0'))=='only_switch','Force-mask classification failed')
    require(class_mask(dict(test,mask_switch='0'))=='only_keep','Keep-mask classification failed')
    require(first_sustained([(0,4),(300,7),(600,9),(900,2)],5)==300,
            'Two-adjacent-window onset incorrect')
    # Full trace on both policies; numerically differentiated expected aggregates.
    traces={}
    for var in VARIANTS:
        mock=[]
        for a in AGENTS:
            for t in TIMES:
                k=t//5
                mask=(0,1) if k%3==0 else ((1,1) if k%3==1 else (1,0))
                act=1 if mask[0]==0 else (0 if mask[1]==0 else (0 if var=='PPO-QP' else 1))
                mock.append({'variant':var,'agent':a,'time_s':str(t),
                             'phase_index':str((k//4)%4),'phase_state':'GGGrrrr',
                             'mask_keep':str(mask[0]),'mask_switch':str(mask[1]),
                             'requested_action':str(act),
                             'incoming_halting_vehicles':str(1 if var=='PPO-QP' else 5),
                             'incoming_vehicles':'8','qnorm':'.1',
                             'accepted_switches_cumulative':str(k//4),
                             'forced_switches_cumulative':str(k//6),
                             'rejected_switches_cumulative':'0'})
        traces[var]=parse_trace(mock,var)
    paired, switches, queues, first=compute(traces['PPO-QP'],traces['PPO-QPN'])
    require(len(paired)==2520 and len(switches)==84 and len(queues)==42,
            'Synthetic output coverage mismatch')
    require(queues[0]['QPN_minus_QP_incoming_halting']==4.0,'Synthetic queue gap incorrect')
    require(all(first[a]['first_different_action_when_both_masks_allow_both_s']==5 for a in AGENTS),
            'Synthetic first optional divergent action incorrect')
    require(all(r['rejected_switch_counter_delta']==0 for r in switches),
            'Synthetic rejected action mismatch')
    print('PASS: mask-only / optional two-choice actions, monotone counters and paired 5s differences')
    print('PASS: 2520 paired ticks, 84 window summaries, 42 queue gaps on synthetic traces')
    print('PASS: self-test accesses NO project files, creates NO output')
    print('STEP 5.20p SELF-TEST COMPLETED')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--self-test',action='store_true')
    g.add_argument('--dry-run',action='store_true')
    g.add_argument('--run',action='store_true')
    args=p.parse_args()
    print('='*94)
    print('STEP 5.20p — PAIRED TLS MASK/PHASE/SWITCH MECHANISM (READ-ONLY VALIDATION DIAGNOSTIC)')
    print('='*94)
    if args.self_test:
        self_test();return
    traces,hashes=source_integrity()
    paired,switches,queues,first=compute(traces['PPO-QP'],traces['PPO-QPN'])
    focus=focus_lane_summary()
    print('PASS: original 5.20n trace hashes match saved 5.20o audit; phase masks and counters validated')
    print('PASS: 2520 matched 5-second TLS pairs; all masked policy requests legal; no rejected switches')
    print('FIRST OBSERVED POLICY DIFFERENCES (not causal onset):')
    for a in AGENTS:
        s=first[a]
        print(f'  {a}: phase={s["first_observed_phase_difference_s"]}s | '
              f'action={s["first_requested_action_difference_s"]}s | '
              f'different action with both masks allowing both='
              f'{s["first_different_action_when_both_masks_allow_both_s"]}s')
    print('CONTROLLED TLS SWITCH COUNTS AND INPUT QUEUE (selected windows):')
    for a in AGENTS:
        for start in (900,1200,1500,2100,2400):
            x=next(r for r in queues if r['agent']==a and r['window_start_s']==start)
            qp=next(r for r in switches if r['agent']==a and r['variant']=='PPO-QP' and r['window_start_s']==start)
            qpn=next(r for r in switches if r['agent']==a and r['variant']=='PPO-QPN' and r['window_start_s']==start)
            print(f'  {a} t={start:4d} | input_QPN-QP={x["QPN_minus_QP_incoming_halting"]:+7.2f} | '
                  f'QP requests optional={qp["voluntary_switch_requests_when_both_allowed"]:2d} '
                  f'forced-max={qp["forced_max_green_counter_delta"]:2d} | '
                  f'QPN optional={qpn["voluntary_switch_requests_when_both_allowed"]:2d} '
                  f'forced-max={qpn["forced_max_green_counter_delta"]:2d}')
    print('MONITORED LANE 201451452#0_2 (actual measurements, NOT an A2-A4 direct incoming lane):')
    for x in focus:
        if 900<=x['window_start_s']<=2700:
            print(f'  t={x["window_start_s"]:4d} gap_halt={x["QPN_minus_QP_halting"]:+7.2f} '
                  f'QP_occ={x["QP_mean_occupancy_pct"]:5.1f}% '
                  f'QPN_occ={x["QPN_mean_occupancy_pct"]:5.1f}% '
                  f'QP_speed={x["QP_mean_speed_mps"]:5.2f} '
                  f'QPN_speed={x["QPN_mean_speed_mps"]:5.2f} m/s')
    print('Common beta: None (UNCHANGED); no SUMO, training or held-out test accessed')
    if args.dry_run:
        print('DRY RUN: no files written')
        print('STEP 5.20p DRY RUN COMPLETED');return
    require(not OUTPUT.exists(),f'Refusing to overwrite existing/partial output: {OUTPUT}')
    OUTPUT.mkdir(parents=True,exist_ok=False)
    write_csv(OUTPUT/'paired_tls_decisions_5sec.csv',paired)
    write_csv(OUTPUT/'tls_switch_mechanism_300s.csv',switches)
    write_csv(OUTPUT/'paired_tls_queues_300s.csv',queues)
    write_csv(OUTPUT/'paired_focus_lane_300s.csv',focus)
    summary={
        'status':'POSTHOC_VALIDATION_62002_PHASE_MASK_MECHANISM_DESCRIPTIVE',
        'beta':0.03,'train_seed':11,'validation_seed':62002,'sumo_seed':2028,
        'inputs_verified':hashes,
        'first_observed_differences':first,
        'frozen_beta_selection':'NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT',
        'held_out_test_accessed':False,
        'data_scope':'Only 840 end-of-5s snapshots x 3 controlled TLS, 26 monitored lanes and 8 selected edges.',
        'interpretation_notes':[
            'Requested action/mask applies to START of preceding 5s step, whereas phase and queue are sampled at END of step.',
            'Accepted and forced counters are separate cumulative PhaseManager events, summarized by end-window differences.',
            'A phase change in two consecutive 5s snapshots cannot resolve all intermediate transitions.',
            'A policy divergence or queue increase is an association, not a causal explanation.',
            'The selected 0.03/seed11 pair is retrospective and cannot be used to reselect beta.',
        ],
    }
    (OUTPUT/'phase_mask_mechanism_summary.json').write_text(
        json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Saved:',OUTPUT)
    print('STEP 5.20p PHASE/MASK MECHANISM DIAGNOSTIC COMPLETED')

if __name__=='__main__':main()
