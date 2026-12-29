r"""STEP 5.28 — SEALED V2 HELD-OUT TEST GRID; source pre-frozen by STEP 5.27.

Do NOT run --audit/--next/--all/--summary until STEP 5.27 --freeze and
--audit have passed. ANY non-self-test command reads TEST routes 73001..73005.
No model/beta/seed/metric tuning after first test access. 100 runs: 4x5x5.

Windows CMD:
  .\.venv\Scripts\python.exe tests\v2_external_test_grid.py --self-test
  .\.venv\Scripts\python.exe tests\v2_external_test_grid.py --next
  .\.venv\Scripts\python.exe tests\v2_external_test_grid.py --all
  .\.venv\Scripts\python.exe tests\v2_external_test_grid.py --audit
  .\.venv\Scripts\python.exe tests\v2_external_test_grid.py --summary

Unlike --self-test, ALL other modes OPEN held-out TEST route XMLs.
Interrupted output refuses overwrite. Keep/inspect any partial output.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from statistics import mean

import v2_external_test_freeze as locked
import v2_formal_train_grid as trained

ROOT=locked.ROOT
OUTPUT=ROOT/'04_Experiments'/'multi_agent_design'/'v2_external_test_v1'
RUNS=OUTPUT/'runs'
TRIPS=OUTPUT/'tripinfo'
LOGS=OUTPUT/'runner_logs'
REPORT=OUTPUT/'external_test_summary_ALL_CASES_v1.json'
HORIZON=4200
STEP=5
FLEET=1312
COHORT=1200
AGENTS=('A2','A3','A4')
SUMO_SEED=2028


def need(x,reason):
    if not x:
        raise RuntimeError(reason)


def parse_tripinfo(path):
    need(path.is_file(),f'Missing tripinfo: {path}')
    rows={}
    for _,e in ET.iterparse(path,events=('end',)):
        if e.tag!='tripinfo':
            continue
        vid=e.get('id')
        need(bool(vid) and vid not in rows,'Duplicate/empty TripInfo ID')
        fields=('arrival','depart','departDelay','duration','waitingTime','timeLoss')
        r={k:float(e.attrib[k]) for k in fields}
        need(all(math.isfinite(x) for x in r.values()),f'Invalid TripInfo numbers: {vid}')
        need(0<=r['arrival']<=HORIZON+0.01 and
             r['duration']>=0 and r['waitingTime']>=0 and r['departDelay']>=0,
             f'Invalid TripInfo times: {vid}')
        rows[vid]=r
        e.clear()
    return rows


def verified_test_routes(plan):
    """READS reserved TEST XMLs; NEVER call before formal 5.27 freeze."""
    from build_policy_independent_cohorts import expand_route
    declared={int(r['demand_seed']):r for r in plan['provenance']['test_routes_DECLARED_IN_MANIFEST_NOT_OPENED']}
    need(set(declared)==set(locked.TEST_DEMANDS),'Unexpected TEST route declarations')
    out={}
    for seed in locked.TEST_DEMANDS:
        path=locked.SPLITS/'test'/f'moscow_test_demand_seed{seed}.rou.xml'
        need(path.is_file(),f'Missing held-out route: {path}')
        sha=locked.digest(path)
        need(sha==declared[seed]['declared_route_sha256'],
             f'Frozen declared TEST route SHA mismatch {seed}; STOP')
        expanded,info=expand_route(path,'test',seed)
        need(info['expanded_count']==FLEET and info['cohort_count']==COHORT,
             f'TEST route size/cohort mismatch {seed}')
        scheduled={r['vehicle_id']:float(r['scheduled_depart_s']) for r in expanded}
        cohort={r['vehicle_id']:float(r['scheduled_depart_s']) for r in expanded if r['in_cohort']}
        need(len(scheduled)==FLEET and len(cohort)==COHORT,
             'Duplicate vehicles or wrong cohort in TEST')
        need(all(300<=v<3600 for v in cohort.values()),'TEST cohort departure window drift')
        out[seed]={'path':path,'sha256':sha,'scheduled':scheduled,'cohort':cohort}
    return out


def metrics(records,route,counts):
    scheduled,cohort=route['scheduled'],route['cohort']
    need(set(records).issubset(scheduled),'Unrecognized TEST vehicle TripInfo ID')
    need(counts['arrived']==len(records),'SUMO arrived differs from TripInfo')
    need(0<=counts['arrived']<=counts['departed']<=FLEET and
         counts['remaining']>=0 and counts['teleports']>=0,
         'Invalid TEST traffic counters')
    for vid,row in records.items():
        need(abs(scheduled[vid]-(row['depart']-row['departDelay']))<=0.035,
             f'TEST planned depart mismatch {vid}')
    completed=[records[vid] for vid in cohort if vid in records]
    eligible=(len(completed)==COHORT and counts['departed']==FLEET and
              counts['arrived']==FLEET and counts['remaining']==0 and counts['teleports']==0)
    restricted=mean(((records[vid]['arrival'] if vid in records else HORIZON)-depart)
                    for vid,depart in cohort.items())
    return {
      'cohort_size':COHORT,
      'cohort_completed':len(completed),
      'cohort_unfinished':COHORT-len(completed),
      'all_demand_unfinished':FLEET-counts['arrived'],
      'all_demand_uninserted':FLEET-counts['departed'],
      'waiting_ranking_eligible':eligible,
      'cohort_waiting_completed_s_DESCRIPTIVE':mean(x['waitingTime'] for x in completed) if completed else None,
      'cohort_travel_completed_s_DESCRIPTIVE':mean(x['duration'] for x in completed) if completed else None,
      'cohort_timeloss_completed_s_DESCRIPTIVE':mean(x['timeLoss'] for x in completed) if completed else None,
      'cohort_waiting_s_IF_ELIGIBLE':mean(x['waitingTime'] for x in completed) if eligible else None,
      'cohort_travel_s_IF_ELIGIBLE':mean(x['duration'] for x in completed) if eligible else None,
      'cohort_timeloss_s_IF_ELIGIBLE':mean(x['timeLoss'] for x in completed) if eligible else None,
      'cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s':restricted,
    }


def locations(case):
    return TRIPS/(case['run_id']+'.xml'),RUNS/(case['run_id']+'.json')


def inspect(case,route,model_sha,plan_sha):
    trip,meta=locations(case)
    if not trip.exists() and not meta.exists():
        return None
    need(trip.is_file() and meta.is_file(),
         f'Partial held-out TEST output, REFUSE OVERWRITE: {case["run_id"]}')
    row=json.loads(meta.read_text(encoding='utf-8'))
    for k,v in case.items():
        need(row.get(k)==v,f'{case["run_id"]}: {k} mismatch')
    for key,val in [('frozen_evaluation_plan_sha256',plan_sha),
                    ('route_sha256',route['sha256']),
                    ('checkpoint_sha256',model_sha),
                    ('tripinfo_sha256',locked.digest(trip))]:
        need(row.get(key)==val,f'{case["run_id"]}: {key} drift')
    need(row.get('status')=='V2_FROZEN_HELDOUT_TEST_NO_SELECTION' and
         row.get('sumo_seed')==SUMO_SEED and row.get('episode_seconds')==HORIZON and
         row.get('decision_ticks')==HORIZON//STEP and row.get('mask_checks')==2520 and
         row.get('rejected_switches')==0 and row.get('forced_mid_interval_switches')==0 and
         row.get('deterministic_policy_inference') is True and
         row.get('cohort_size')==COHORT,
         f'{case["run_id"]}: runtime provenance drift')
    values=metrics(parse_tripinfo(trip),route,
                   {k:int(row[k]) for k in ('departed','arrived','teleports','remaining')})
    for k,want in values.items():
        actual=row.get(k)
        if isinstance(want,float):
            need(actual is not None and math.isclose(float(actual),want,rel_tol=0,abs_tol=1e-7),
                 f'{case["run_id"]}: metric {k} mismatch')
        else:
            need(actual==want,f'{case["run_id"]}: metric {k} mismatch')
    return row


def context():
    # Verifies sources, 20 training checkpoints, all 40 development cases,
    # frozen TEST code and TEST manifest before FIRST opening TEST XMLs.
    plan,plan_sha=locked.verify()
    routes=verified_test_routes(plan)
    jobs={j['job_id']:j for j in plan['expected_runs']}
    checks=plan['provenance']['model_checkpoint_sha256']
    need(set(c['job_id'] for c in plan['expected_runs'])==set(checks),
         'Incorrect frozen checkpoint coverage')
    return plan,plan_sha,routes,checks


def audit(*,verbose=True):
    plan,plan_sha,routes,checks=context()
    complete,missing=[],[]
    for case in plan['expected_runs']:
        obj=inspect(case,routes[case['test_demand_seed']],checks[case['job_id']],plan_sha)
        (missing if obj is None else complete).append(case if obj is None else obj)
        if verbose:
            if obj is None:
                print('MISSING',case['run_id'])
            else:
                print('PASS   ',case['run_id'],
                      f'| arrived={obj["arrived"]}/{FLEET} teleports={obj["teleports"]} '
                      f'eligible={obj["waiting_ranking_eligible"]}')
    print(f'V2 FROZEN TEST STATUS: complete={len(complete)}/100 missing={len(missing)}/100')
    return plan,plan_sha,routes,checks,complete,missing


def run_one(case,route,model_sha,plan_sha):
    import numpy as np
    import torch
    import traci
    from sb3_contrib import MaskablePPO
    from v2_downstream_env import MoscowTLSDownstreamV2Env

    torch.set_num_threads(1)
    need(case['test_demand_seed'] in locked.TEST_DEMANDS,'Unauthorized test demand seed')
    job=next(j for j in locked.f24.jobs() if j['job_id']==case['job_id'])
    _,model_path,_=trained.job_paths(job)
    need(locked.digest(model_path)==model_sha,'Checkpoint changed before TEST')
    model=MaskablePPO.load(str(model_path),device='cpu')
    need(model.observation_space.shape==(36,) and model.action_space.n==2 and
         sum(int(p.numel()) for p in model.policy.parameters())==13251,
         'TEST model architecture mismatch')
    trip,meta=locations(case)
    need(not trip.exists() and not meta.exists(),f'REFUSE to overwrite TEST {case["run_id"]}')
    trip.parent.mkdir(parents=True,exist_ok=True)
    meta.parent.mkdir(parents=True,exist_ok=True)
    env=MoscowTLSDownstreamV2Env(
       route_file=route['path'],tripinfo_output=trip,
       episode_seconds=HORIZON,decision_interval=STEP,demand_scale=4.0,
       min_green=10,max_green=30,pressure_beta=case['pressure_beta'],
       include_neighbor_obs=case['variant'] in ('PPO-QN','PPO-QPN'),
       enforce_action_masks=True)
    counts=Counter()
    ticks=0
    mask_checks=0
    single=0
    rejected=0
    forced_mid=0
    final_remaining=None
    arrived_3600=None
    try:
        obs,_=env.reset(seed=SUMO_SEED)
        need(tuple(env.agents)==AGENTS,'Agent mapping changed')
        for tick in range(HORIZON//STEP):
            masks=np.stack([env.action_masks(a) for a in AGENTS]).astype(bool)
            batch=np.stack([obs[a] for a in AGENTS]).astype(np.float32)
            need(masks.shape==(3,2) and batch.shape==(3,36) and
                 bool(np.all(np.isfinite(batch))) and bool(np.all(masks.any(axis=1))),
                 'TEST invalid observation/action mask')
            actions,_=model.predict(batch,action_masks=masks,deterministic=True)
            actions=np.asarray(actions,dtype=int).reshape(-1)
            need(actions.shape==(3,) and bool(np.all((actions==0)|(actions==1))) and
                 bool(np.all(masks[np.arange(3),actions])),
                 'TEST invalid/masked action')
            obs,rewards,term,trunc,info=env.step({a:int(actions[i]) for i,a in enumerate(AGENTS)})
            ticks+=1;mask_checks+=3
            single+=int(np.sum(np.sum(masks,axis=1)==1))
            traffic=info[AGENTS[0]]['traffic_counts']
            for key in ('departed','arrived','teleports'):
                counts[key]+=int(traffic[key])
            for a in AGENTS:
                need(math.isfinite(float(rewards[a])),'Nonfinite TEST reward')
                rejected=max(rejected,int(info[a]['rejected_switches']))
                forced_mid+=sum(x=='forced_max_green' for x in info[a]['outcomes'][1:])
            need(not any(term.values()),'Unexpected early TEST termination')
            if int(info[AGENTS[0]]['sim_time'])==3600:
                arrived_3600=counts['arrived']
            if tick==HORIZON//STEP-1:
                need(all(trunc.values()),'Missing TEST horizon truncation')
                final_remaining=int(traci.simulation.getMinExpectedNumber())
            else:
                need(not any(trunc.values()),'Early TEST truncation')
    finally:
        env.close()
    need(ticks==840 and mask_checks==2520 and arrived_3600 is not None and
         final_remaining is not None and rejected==0 and forced_mid==0,
         'Test runtime invariants not satisfied')
    records=parse_tripinfo(trip)
    counts={k:int(counts[k]) for k in ('departed','arrived','teleports')}|{'remaining':final_remaining}
    computed=metrics(records,route,counts)
    record={
       **case,'status':'V2_FROZEN_HELDOUT_TEST_NO_SELECTION',
       'frozen_evaluation_plan_sha256':plan_sha,
       'sumo_seed':SUMO_SEED,'episode_seconds':HORIZON,
       'decision_ticks':ticks,'deterministic_policy_inference':True,
       'mask_checks':mask_checks,'single_choice_masks':single,
       'rejected_switches':rejected,'forced_mid_interval_switches':forced_mid,
       **counts,'arrived_3600':arrived_3600,**computed,
       'route_sha256':route['sha256'],'checkpoint_sha256':model_sha,
       'tripinfo_sha256':locked.digest(trip),
    }
    with meta.open('x',encoding='utf-8') as f:
        f.write(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    need(inspect(case,route,model_sha,plan_sha) is not None,
         'Newly written TEST metadata did not pass verification')
    print(f'PASS: {case["run_id"]} | arrived={counts["arrived"]}/{FLEET} '
          f'teleports={counts["teleports"]} cohort={computed["cohort_completed"]}/{COHORT} '
          f'eligible={computed["waiting_ranking_eligible"]}',flush=True)


def child(case):
    LOGS.mkdir(parents=True,exist_ok=True)
    log=LOGS/(case['run_id']+'.console.log')
    need(not log.exists(),f'TEST log exists, refusing overwrite: {log}')
    command=[sys.executable,str(Path(__file__).resolve()),'--worker','--run-id',case['run_id']]
    print('RUNNING',case['run_id'],'| log:',log,flush=True)
    warnings=0
    with log.open('x',encoding='utf-8') as f:
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 encoding='utf-8',errors='replace',text=True,bufsize=1)
        try:
            for line in process.stdout:
                f.write(line)
                if line.startswith('PASS:'):
                    print(line.rstrip(),flush=True)
                elif 'Warning: Teleporting vehicle' in line:
                    warnings+=1
                    if warnings<=3:
                        print('TEST WARNING:',line.rstrip(),flush=True)
            exitcode=process.wait()
        finally:
            if process.poll() is None:
                process.terminate();process.wait()
    print(f'{case["run_id"]}: teleport warnings={warnings} exit_code={exitcode} log={log}',flush=True)
    need(exitcode==0,f'TEST worker failed; inspect logs/partial outputs: {log}')


def summarize(rows,plan_sha):
    need(len(rows)==100,'All 100 test runs must be present before summary')
    by={(r['variant'],int(r['training_seed']),int(r['test_demand_seed'])):r for r in rows}
    keys={(a,s,d) for a in locked.f24.VARIANTS for s in locked.f24.SEEDS for d in locked.TEST_DEMANDS}
    need(set(by)==keys,'Missing/duplicate TEST factorial run')
    arms=[]
    for variant in locked.f24.VARIANTS:
        items=[by[(variant,s,d)] for s in locked.f24.SEEDS for d in locked.TEST_DEMANDS]
        eligible=[r for r in items if r['waiting_ranking_eligible']]
        arms.append({
          'variant':variant,'runs':25,'eligible':len(eligible),
          'teleports':sum(int(x['teleports']) for x in items),
          'all_demand_unfinished':sum(int(x['all_demand_unfinished']) for x in items),
          'cohort_unfinished':sum(int(x['cohort_unfinished']) for x in items),
          'mean_cohort_completion_fraction_ALL_RUNS':mean(x['cohort_completed']/COHORT for x in items),
          'mean_fleet_completion_fraction_ALL_RUNS':mean(x['arrived']/FLEET for x in items),
          'mean_restricted_scheduled_to_arrival_LOWER_BOUND_s_ALL_RUNS':mean(
              x['cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s'] for x in items),
          'mean_cohort_waiting_s_ONLY_IF_ALL_25_ELIGIBLE':(
              mean(float(x['cohort_waiting_s_IF_ELIGIBLE']) for x in eligible)
              if len(eligible)==25 else None),
        })
    blocks=[]
    for seed in locked.f24.SEEDS:
        for demand in locked.TEST_DEMANDS:
            r={a:by[(a,seed,demand)] for a in locked.f24.VARIANTS}
            okay=all(x['waiting_ranking_eligible'] for x in r.values())
            blocks.append({
               'training_seed':seed,'test_demand_seed':demand,'all_four_eligible':okay,
               'interaction_waiting_s_IF_ALL_FOUR_ELIGIBLE_DESCRIPTIVE':(
                   r['PPO-QPN']['cohort_waiting_s_IF_ELIGIBLE']-
                   r['PPO-QP']['cohort_waiting_s_IF_ELIGIBLE']-
                   r['PPO-QN']['cohort_waiting_s_IF_ELIGIBLE']+
                   r['PPO-Q']['cohort_waiting_s_IF_ELIGIBLE'] if okay else None),
            })
    failures=[{'run_id':r['run_id'],'variant':r['variant'],
               'training_seed':r['training_seed'],'test_demand_seed':r['test_demand_seed'],
               'arrived':r['arrived'],'teleports':r['teleports'],
               'fleet_unfinished':r['all_demand_unfinished'],
               'cohort_completed':r['cohort_completed']}
              for r in rows if not r['waiting_ranking_eligible']]
    return {
      'status':'HELDOUT_TEST_ALL_CASES_NO_POST_HOC_SELECTION',
      'frozen_evaluation_plan_sha256':plan_sha,'runs':100,
      'eligible_all_arms_blocks':sum(r['all_four_eligible'] for r in blocks),
      'arms':arms,'paired_blocks':blocks,'failures':failures,
      'decision':'NO MODEL, SEED, BETA, OR METRIC SELECTION',
      'limitations':['V2 design informed by inspected V1 validation',
                     'beta=0.10 is post hoc fixed, not V1 optimal',
                     '5 demand routes; 25 cells/arm are not 25 independent demand replicates',
                     'All-run metrics primary; waiting only when all runs eligible',
                     '3 TLS at 2 physical junctions'],
    }


def self_test():
    fake=[]
    for v in locked.f24.VARIANTS:
        for s in locked.f24.SEEDS:
            for d in locked.TEST_DEMANDS:
                valid=not (v=='PPO-QPN' and s in (33,44) and d==73005)
                fake.append({'run_id':f'{v}_{s}_{d}','variant':v,'training_seed':s,
                             'test_demand_seed':d,'waiting_ranking_eligible':valid,
                             'arrived':FLEET if valid else 1000,
                             'teleports':0 if valid else 4,
                             'all_demand_unfinished':0 if valid else 312,
                             'cohort_completed':COHORT if valid else 888,
                             'cohort_unfinished':0 if valid else 312,
                             'cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s':123.0,
                             'cohort_waiting_s_IF_ELIGIBLE':31.0 if valid else None})
    result=summarize(fake,'f'*64)
    need(result['runs']==100 and len(result['failures'])==2 and
         result['arms'][-1]['mean_cohort_waiting_s_ONLY_IF_ALL_25_ELIGIBLE'] is None and
         result['eligible_all_arms_blocks']==23,
         'Synthetic all-run failure gate not enforced')
    route={'scheduled':{'a':300,'b':350},'cohort':{'a':300,'b':350}}
    rows={'a':{'arrival':360,'depart':300,'departDelay':0,'waitingTime':5,'duration':60,'timeLoss':4}}
    metrics_result=metrics(rows,route,{'departed':2,'arrived':1,'teleports':0,'remaining':1})
    need(metrics_result['cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s']==
         ((360-300)+(4200-350))/2 and
         metrics_result['cohort_waiting_s_IF_ELIGIBLE'] is None,
         'Censored lower-bound / ineligible waiting test failed')
    print('PASS: 100 factorial jobs; all-run reporting and 23/25 paired complete-case labeling')
    print('PASS: waiting gate suppresses failed arms; censored scheduled-to-arrival distinct')
    print('PASS: no project/test routes or outcome files opened in self-test')
    print('STEP 5.28 SEALED RUNNER SELF-TEST COMPLETED')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    for mode in ('self-test','next','all','audit','summary','worker'):
        group.add_argument('--'+mode,action='store_true')
    ap.add_argument('--run-id')
    a=ap.parse_args()
    print('='*90)
    print('STEP 5.28 — V2 SEALED EXTERNAL HELD-OUT TEST (73001..73005)')
    print('='*90)
    if a.self_test:
        return self_test()
    # Strict pre-test freeze AND immutable code checks before any test route XML.
    plan,plan_sha,routes,checks,complete,missing=audit(verbose=a.audit)
    if a.worker:
        need(a.run_id and a.run_id in {c['run_id'] for c in plan['expected_runs']},
             'Worker run-id not in frozen evaluation plan')
        case=next(x for x in plan['expected_runs'] if x['run_id']==a.run_id)
        need(inspect(case,routes[case['test_demand_seed']],checks[case['job_id']],plan_sha) is None,
             'TEST result already exists; refusing overwrite')
        return run_one(case,routes[case['test_demand_seed']],checks[case['job_id']],plan_sha)
    if a.audit:
        print('TEST AUDIT: no model/seed/beta selection, read-only')
        return
    if a.summary:
        need(not missing,'Cannot report incomplete held-out test grid')
        report=summarize(complete,plan_sha)
        print('ALL 100/100 frozen test cases verified')
        for arm in report['arms']:
            print(f'  {arm["variant"]}: eligible={arm["eligible"]}/25 '
                  f'teleports={arm["teleports"]} unfinished={arm["all_demand_unfinished"]} '
                  f'waiting_all25={arm["mean_cohort_waiting_s_ONLY_IF_ALL_25_ELIGIBLE"]}')
        print(f'All-four-eligible paired blocks: {report["eligible_all_arms_blocks"]}/25')
        need(not REPORT.exists(),'Refusing to overwrite existing TEST summary')
        REPORT.parent.mkdir(parents=True,exist_ok=True)
        with REPORT.open('x',encoding='utf-8') as f:
            f.write(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        print('SAVED:',REPORT)
        print('NO POST-HOC SELECTION PERFORMED')
        return
    if not missing:
        print('All 100 frozen test runs already verified; no new execution')
        return
    todo=missing[:1] if a.next else missing
    print(f'TEST execution: {len(todo)} of {len(missing)} missing cases; '
          'FULL HELD-OUT DATA NOW ACCESSED')
    for i,case in enumerate(todo,1):
        print(f'CASE {i}/{len(todo)}',flush=True)
        child(case)
        need(inspect(case,routes[case['test_demand_seed']],checks[case['job_id']],plan_sha)
             is not None,'Newly executed TEST result failed check')
    print('STEP 5.28 TEST EXECUTION COMPLETED')


if __name__=='__main__':
    main()
