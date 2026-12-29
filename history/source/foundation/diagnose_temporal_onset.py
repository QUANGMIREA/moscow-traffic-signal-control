r"""STEP 5.20o: READ-ONLY post-hoc temporal onset and lane/TLS audit.

Uses 5.20n frozen, reproducible two-policy replay CSV files. No SUMO, torch,
NumPy, CV2, validation re-ranking or access to held-out test.

Windows CMD from project root:
 .\.venv\Scripts\python.exe tests\diagnose_temporal_onset.py --self-test
 .\.venv\Scripts\python.exe tests\diagnose_temporal_onset.py --dry-run
 .\.venv\Scripts\python.exe tests\diagnose_temporal_onset.py --run

This is an EXPLORATORY descriptive diagnostic. Thresholds 5,10,20 halted
vehicles for 2 consecutive 300s windows are heuristic, not causal tests.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / '04_Experiments' / 'multi_agent_design' / 'formal_preflight'
PAIR = BASE / 'beta_temporal_replay_v1' / 'pair_beta0.03_seed11'
OUTPUT = BASE / 'beta_temporal_onset_v1' / 'pair_beta0.03_seed11'
VARIANTS = ('PPO-QP','PPO-QPN')
AGENTS = ('A2','A3','A4')
TIMES = range(5,4201,5)
EDGES = ('426769023','426769025','1052523128#0','201451452#0',
         '101925153','1409118624#0','1409118626#0','1409118685')
BINS = range(0,4200,300)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def num(v, label):
    x=float(v)
    require(math.isfinite(x),f'Non-finite value at {label}')
    return x


def read_csv(path, required):
    require(path.is_file(),f'Missing source: {path}')
    with path.open('r',encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f)
        require(required<=set(rd.fieldnames or []),f'Incorrect CSV schema: {path}; expected {required}')
        data=list(rd)
    require(data,f'No rows: {path}')
    return data


def compute_edges(rows):
    groups=defaultdict(list)
    unique=set()
    for r in rows:
        var=r['variant']; t=int(r['time_s']); edge=r['edge_id']
        require(var in VARIANTS and t in TIMES and edge in EDGES,
                f'Invalid edge trace row: {var}, {t}, {edge}')
        k=(var,t,edge)
        require(k not in unique,f'Duplicate edge sample {k}')
        unique.add(k)
        groups[(var,((t-1)//300)*300,edge)].append(r)
    require(len(rows)==len(VARIANTS)*840*len(EDGES),
            f'Expected {len(VARIANTS)*840*len(EDGES)} edge rows, got {len(rows)}')
    out={}
    for var in VARIANTS:
        for start in BINS:
            for edge in EDGES:
                r=groups[(var,start,edge)]
                require(len(r)==60,f'Missing edge 5s sample: {(var,start,edge)} {len(r)}')
                out[(var,start,edge)]={
                    'mean_halting':sum(num(x['halting_vehicles'],'halt') for x in r)/60,
                    'mean_occupancy_pct':sum(num(x['lane_occupancy_mean_pct'],'occupancy') for x in r)/60,
                    'mean_vehicles':sum(num(x['vehicles'],'vehicles') for x in r)/60,
                }
    return out


def first_sustained(windows, threshold, consecutive=2):
    """First start of >=consecutive adjacent windows above threshold."""
    require(consecutive>=1 and threshold>=0,'Bad threshold or window count')
    streak=0
    for i,(start,value) in enumerate(windows):
        streak = streak+1 if value>=threshold else 0
        if streak>=consecutive:
            return windows[i-consecutive+1][0]
    return None


def compute_lanes(rows):
    groups=defaultdict(list)
    ids=defaultdict(set)
    unique=set()
    for r in rows:
        var=r['variant']; t=int(r['time_s']); lane=r['lane_id']
        require(var in VARIANTS and t in TIMES,'Invalid lane time or variant')
        k=(var,t,lane)
        require(k not in unique,f'Duplicate lane trace {k}')
        unique.add(k)
        ids[var].add(lane)
        groups[(var,((t-1)//300)*300,lane)].append(r)
    require(len(ids['PPO-QP'])==len(ids['PPO-QPN'])==26 and
            ids['PPO-QP']==ids['PPO-QPN'],
            'Expected the same 26 monitored lanes in both policies')
    require(len(rows)==2*840*26,'Wrong 5-second lane coverage')
    out={}
    for var in VARIANTS:
        for start in BINS:
            for lane in sorted(ids[var]):
                sub=groups[(var,start,lane)]
                require(len(sub)==60,f'Missing lane samples: {var} {start} {lane}')
                out[(var,start,lane)]={
                    'mean_halting':sum(num(x['halting_vehicles'],'halt') for x in sub)/60,
                    'mean_occupancy_pct':sum(num(x['lane_occupancy_pct'],'occupancy') for x in sub)/60,
                    'mean_speed_mps':sum(num(x['mean_speed_mps'],'speed') for x in sub)/60,
                    'edge_id':sub[0]['edge_id'],
                    'incoming_for_agents':sub[0]['incoming_for_agents'],
                }
    return out,sorted(ids['PPO-QP'])


def compute_tls(rows):
    groups=defaultdict(list)
    unique=set()
    for r in rows:
        var=r['variant']; t=int(r['time_s']); agent=r['agent']
        require(var in VARIANTS and t in TIMES and agent in AGENTS,
                f'Invalid TLS time, policy or agent: {var} {t} {agent}')
        k=(var,t,agent)
        require(k not in unique,f'Duplicate TLS trace {k}')
        unique.add(k)
        groups[(var,((t-1)//300)*300,agent)].append(r)
    require(len(rows)==2*840*3,'Wrong 5-second TLS coverage')
    out=[]
    for var in VARIANTS:
        for a in AGENTS:
            prev=None
            for start in BINS:
                sub=sorted(groups[(var,start,a)],key=lambda r:int(r['time_s']))
                require(len(sub)==60, f'Missing TLS samples: {var} {a} {start}')
                changed=sum(1 for x,y in zip(sub,sub[1:])
                            if x['phase_index']!=y['phase_index'])
                if prev is not None and sub[0]['phase_index'] != prev['phase_index']:
                    changed+=1
                out.append({
                    'variant':var,'agent':a,'window_start_s':start,'window_end_s':start+300,
                    'mean_incoming_halting':round(sum(num(r['incoming_halting_vehicles'],'TLS halted') for r in sub)/60,5),
                    'fraction_mask_switch_allowed':round(sum(int(r['mask_switch']) for r in sub)/60,5),
                    'fraction_requested_switch':round(sum(int(r['requested_action']) for r in sub)/60,5),
                    'phase_index_changes_OBSERVED_5S':changed,
                    'accepted_switches_end':int(sub[-1]['accepted_switches_cumulative']),
                    'forced_switches_end':int(sub[-1]['forced_switches_cumulative']),
                    'rejected_switches_end':int(sub[-1]['rejected_switches_cumulative']),
                })
                prev=sub[-1]
    return out


def audit_inputs():
    require(PAIR.is_dir(),'5.20n replay directory missing; do NOT rerun 5.20n if already saved elsewhere')
    meta_path=PAIR/'temporal_pair_summary.json'
    require(meta_path.is_file(),'Missing 5.20n replay summary')
    meta=json.loads(meta_path.read_text(encoding='utf-8'))
    require(meta['status']=='COMPLETE_VERIFIED_POSTHOC_TEMPORAL_PAIR' and
            meta['beta']==0.03 and meta['training_seed']==11 and
            meta['demand_seed']==62002 and meta['sumo_seed']==2028 and
            meta['frozen_beta_selection']=='NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT' and
            meta['held_out_test_accessed'] is False,
            'Replay metadata mismatches expected frozen pair')
    require(set(meta['monitored_edges'])==set(EDGES),'Changed focused edge set')
    ver={v['variant']:v for v in meta['replay_verifications']}
    require(set(ver)==set(VARIANTS),'Both replay integrity records missing')
    require(ver['PPO-QP']['replay_arrived']==1312 and
            ver['PPO-QP']['replay_teleports']==0 and
            ver['PPO-QPN']['replay_arrived']==993 and
            ver['PPO-QPN']['replay_teleports']==90,
            'Replay did not match frozen outcome')
    require(all(v['max_tripinfo_numeric_delta_s']<=0.035 for v in ver.values()),
            'Replay trip info differences exceed frozen check')
    files=[meta_path]
    all_edges=[];all_lanes=[];all_tls=[]
    for v in VARIANTS:
        folder=PAIR/v
        for name,needed,sink in (
           ('focus_edges_5sec.csv',{'variant','time_s','edge_id','halting_vehicles',
                                    'lane_occupancy_mean_pct','vehicles'},all_edges),
           ('lanes_5sec.csv',{'variant','time_s','lane_id','edge_id','incoming_for_agents',
                             'halting_vehicles','lane_occupancy_pct','mean_speed_mps'},all_lanes),
           ('tls_5sec.csv',{'variant','time_s','agent','phase_index','mask_switch',
                           'requested_action','incoming_halting_vehicles',
                           'accepted_switches_cumulative','forced_switches_cumulative',
                           'rejected_switches_cumulative'},all_tls),
        ):
            path=folder/name
            rows=read_csv(path,needed)
            require(all(r['variant']==v for r in rows),'Wrong variant in trace')
            files.append(path)
            sink.extend(rows)
    edges=compute_edges(all_edges)
    lanes,lane_ids=compute_lanes(all_lanes)
    tls=compute_tls(all_tls)
    # Guard against drift in previously saved 300-second aggregate as well.
    deltas=read_csv(PAIR/'paired_focus_edges_300s_differences.csv',
       {'window_start_s','edge_id','QP_mean_halting','QPN_mean_halting',
        'QPN_minus_QP_mean_halting'})
    require(len(deltas)==14*len(EDGES),'Unexpected frozen aggregate length')
    for d in deltas:
        start=int(d['window_start_s']);edge=d['edge_id']
        require(start in BINS and edge in EDGES,'Bad frozen edge aggregate key')
        for var,col in [('PPO-QP','QP_mean_halting'),('PPO-QPN','QPN_mean_halting')]:
            expected=edges[(var,start,edge)]['mean_halting']
            require(abs(expected-float(d[col]))<=0.000011,
                    f'5s/300s halting mismatch: {var} {start} {edge}')
    files.append(PAIR/'paired_focus_edges_300s_differences.csv')
    return meta,edges,lanes,lane_ids,tls,files


def calculate_outputs(edges,lanes,lane_ids,tls):
    edgerows=[];onsets=[]
    for edge in EDGES:
        series=[]
        for start in BINS:
            qp=edges['PPO-QP',start,edge];qpn=edges['PPO-QPN',start,edge]
            delta=qpn['mean_halting']-qp['mean_halting']
            series.append((start,delta))
            edgerows.append({
                'edge_id':edge,'window_start_s':start,'window_end_s':start+300,
                'QP_mean_halting':round(qp['mean_halting'],5),
                'QPN_mean_halting':round(qpn['mean_halting'],5),
                'QPN_minus_QP_halting':round(delta,5),
                'QP_mean_occupancy_pct':round(qp['mean_occupancy_pct'],5),
                'QPN_mean_occupancy_pct':round(qpn['mean_occupancy_pct'],5),
                'QPN_minus_QP_occupancy_pct':round(qpn['mean_occupancy_pct']-qp['mean_occupancy_pct'],5),
            })
        onsets.append({'edge_id':edge,
                       'first_two_windows_delta_ge5_s':first_sustained(series,5),
                       'first_two_windows_delta_ge10_s':first_sustained(series,10),
                       'first_two_windows_delta_ge20_s':first_sustained(series,20),
                       'largest_delta':round(max(d for _,d in series),5),
                       'largest_delta_window_s':max(series,key=lambda x:x[1])[0]})
    laneout=[]
    for lane in lane_ids:
        for start in BINS:
            qp=lanes['PPO-QP',start,lane];qpn=lanes['PPO-QPN',start,lane]
            laneout.append({
                'lane_id':lane,'edge_id':qp['edge_id'],
                'incoming_for_agents':qp['incoming_for_agents'],
                'window_start_s':start,'window_end_s':start+300,
                'QP_mean_halting':round(qp['mean_halting'],5),
                'QPN_mean_halting':round(qpn['mean_halting'],5),
                'QPN_minus_QP_halting':round(qpn['mean_halting']-qp['mean_halting'],5),
                'QP_mean_occupancy_pct':round(qp['mean_occupancy_pct'],5),
                'QPN_mean_occupancy_pct':round(qpn['mean_occupancy_pct'],5),
                'QP_mean_speed_mps':round(qp['mean_speed_mps'],5),
                'QPN_mean_speed_mps':round(qpn['mean_speed_mps'],5),
            })
    return edgerows,onsets,laneout,tls


def write_csv(path,rows):
    require(rows and not path.exists(),f'Refusing empty/overwrite {path}')
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def self_test():
    require(first_sustained([(0,0),(300,10),(600,11),(900,0)],10)==300,
            'Wrong onset')
    require(first_sustained([(0,10),(300,9),(600,10)],10) is None,
            'Spurious onset')
    mock=[]
    for v,h in [('PPO-QP',0),('PPO-QPN',12)]:
        for t in TIMES:
            for e in EDGES:
                mock.append({'variant':v,'time_s':str(t),'edge_id':e,
                             'halting_vehicles':str(h),'lane_occupancy_mean_pct':'50',
                             'vehicles':'20'})
    rows=compute_edges(mock)
    require(abs(rows['PPO-QPN',0,'201451452#0']['mean_halting']-12)<1e-9,
            'Synthetic aggregation mismatch')
    print('PASS: 5-second -> 300-second aggregation; exact coverage and onset rules')
    print('PASS: threshold two-consecutive-window onset and negative-case tests')
    print('PASS: self-test reads NO project files; writes NO files')
    print('STEP 5.20o SELF-TEST COMPLETED')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--self-test',action='store_true')
    g.add_argument('--dry-run',action='store_true')
    g.add_argument('--run',action='store_true')
    args=p.parse_args()
    print('='*94)
    print('STEP 5.20o — TEMPORAL ONSET / CONTROLLED TLS AUDIT (POST-HOC, READ SOURCE ONLY)')
    print('='*94)
    if args.self_test:
        self_test();return
    meta,edges,lanes,lane_ids,tls,files=audit_inputs()
    er,ons,lr,tr=calculate_outputs(edges,lanes,lane_ids,tls)
    require(len(er)==112 and len(ons)==8 and len(lr)==364 and len(tr)==84,
            'Wrong number of 300s descriptive rows')
    print('PASS: original 5.20n QP/QPN replay verified; 840 timepoints, 8 edges, 26 lanes, 3 TLS per policy')
    print('PASS: 5-second edge data reconciled to existing 300-second aggregates')
    print('TRACKED EDGE PERSISTENT GAPS (QPN minus QP, two adjacent 300s windows):')
    for o in sorted(ons,key=lambda x:-x['largest_delta']):
        print(f'  edge={o["edge_id"]:18s} max_delta={o["largest_delta"]:+7.2f} '
              f'first >=5: {o["first_two_windows_delta_ge5_s"]} '
              f'>=10: {o["first_two_windows_delta_ge10_s"]} '
              f'>=20: {o["first_two_windows_delta_ge20_s"]}')
    print('TOP OBSERVED LANES BY 300s HALTING GAP (NOT CAUSAL):')
    for r in sorted(lr,key=lambda x:-x['QPN_minus_QP_halting'])[:8]:
        print(f'  t={r["window_start_s"]:4d}-{r["window_end_s"]:4d} '
              f'lane={r["lane_id"]:23s} +{r["QPN_minus_QP_halting"]:.2f} '
              f'incoming={r["incoming_for_agents"] or "no"}')
    print('CONTROLLED TLS (A2/A3/A4) PHASE/MASK/REQUEST OBSERVATION:')
    for a in AGENTS:
        v=[r for r in tr if r['agent']==a and r['window_start_s'] in (900,1200,1500,2100,2400)]
        for r in v:
            print(f'  {a} {r["variant"]:7s} t={r["window_start_s"]:4d} '
                  f'input_halt={r["mean_incoming_halting"]:.2f} '
                  f'mask_switch={r["fraction_mask_switch_allowed"]:.2f} '
                  f'request_switch={r["fraction_requested_switch"]:.2f} '
                  f'phase_changes_5s={r["phase_index_changes_OBSERVED_5S"]}')
    if args.dry_run:
        print('DRY RUN: no files written; no SUMO; no beta reselection; held-out test untouched')
        print('STEP 5.20o DRY RUN COMPLETED');return
    require(not OUTPUT.exists(),f'Refusing to overwrite existing/partial output: {OUTPUT}')
    OUTPUT.mkdir(parents=True,exist_ok=False)
    write_csv(OUTPUT/'paired_edges_300s_onset.csv',er)
    write_csv(OUTPUT/'edge_persistence_thresholds_EXPLORATORY.csv',ons)
    write_csv(OUTPUT/'paired_lanes_300s.csv',lr)
    write_csv(OUTPUT/'tls_300s_descriptive.csv',tr)
    summary={
        'status':'POSTHOC_TEMPORAL_ONSET_DESCRIPTIVE',
        'source_pair':'beta0.03_seed11 validation62002 PPO-QP vs PPO-QPN',
        'source_files_sha256':{str(x.relative_to(PAIR)):sha(x) for x in files},
        'frozen_selection_status':'NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT',
        'first_two_consecutive_window_thresholds_HALTING_GAP_EXPLORATORY':[5,10,20],
        'focus_edge_onsets':ons,
        'not_causal':'Only 26 lanes, 8 edges and A2-A4 observed; no causal attribution from correlations. '
                     'Thresholds are arbitrary diagnostic descriptors, not statistical tests.',
        'five_second_tls_phase_warning':'Phase changes are between snapshots, not all internal phase transitions.',
        'held_out_test_accessed':False,
    }
    (OUTPUT/'temporal_onset_summary.json').write_text(
        json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('Saved:',OUTPUT)
    print('FROZEN beta selection remains None; held-out test untouched')
    print('STEP 5.20o TEMPORAL ONSET DIAGNOSTIC COMPLETED')


if __name__=='__main__':main()
