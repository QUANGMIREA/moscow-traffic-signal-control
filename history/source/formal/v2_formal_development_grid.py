r"""STEP 5.25 — V2 frozen-source checkpoint INTERNAL DEVELOPMENT evaluation.

Purpose: diagnostics only. 20 V2 formal checkpoints x reserved train-manifest demand
51007/51008 = 40 deterministic 4200s SUMO runs, with policy-independent 1200-vehicle
cohorts. These demand routes were used in V1 training and are NOT fresh holdouts.
No V1 validation 620xx or held-out TEST 730xx route/XML/outcome is opened.
Never select a policy, training seed or beta from these outcomes.

Place this NEW FILE beside the frozen tests/ scripts; DO NOT change any files
whose SHA256 was frozen by step 5.24. From project root, Windows CMD:
  .\\.venv\\Scripts\\python.exe tests\\v2_formal_train_grid.py --audit
  .\\.venv\\Scripts\\python.exe tests\\v2_formal_development_grid.py --self-test
  .\\.venv\\Scripts\\python.exe tests\\v2_formal_development_grid.py --audit
  .\\.venv\\Scripts\\python.exe tests\\v2_formal_development_grid.py --next
  .\\.venv\\Scripts\\python.exe tests\\v2_formal_development_grid.py --all
  .\\.venv\\Scripts\\python.exe tests\\v2_formal_development_grid.py --audit
  .\\.venv\\Scripts\\python.exe tests\\v2_formal_development_grid.py --summary

Read-only --audit; safe-resume --next/--all; --summary requires 40/40.
If output is interrupted/partial, fail closed: do not silently overwrite.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
import xml.etree.ElementTree as ET

import v2_formal_freeze as freeze
import v2_formal_train_grid as trained

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / '03_SUMO_Network' / 'demand_splits_v1'
MANIFEST = SPLITS / 'demand_manifest.csv'
OUTPUT = ROOT / '04_Experiments' / 'multi_agent_design' / 'v2_internal_development_v1'
RUNS = OUTPUT / 'runs'
TRIPS = OUTPUT / 'tripinfo'
LOGS = OUTPUT / 'runner_logs'
DEV_SEEDS = (51007, 51008)
AGENTS = ('A2','A3','A4')
HORIZON = 4200
DECISION = 5
SUMO_SEED = 2028
FLEET = 1312
COHORT_SIZE = 1200
EXPECTED_CASES = 40


def require(ok: bool, msg: str):
    if not ok:
        raise RuntimeError(msg)


def digest(path: Path):
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            sha.update(block)
    return sha.hexdigest()


def close(a, b, tol=0.035):
    return abs(float(a)-float(b)) <= tol


def specs_from_jobs(jobs):
    specs = []
    for job in jobs:
        for demand in DEV_SEEDS:
            specs.append({
                'run_id': f'{job["job_id"]}_development{demand}',
                'job_id': job['job_id'], 'variant': job['variant'],
                'training_seed': int(job['training_seed']),
                'pressure_beta': float(job['pressure_beta']),
                'development_demand_seed': demand,
            })
    require(len(specs)==EXPECTED_CASES and len({s['run_id'] for s in specs})==EXPECTED_CASES,
            'Exactly 40 unique cases are required')
    return specs


def verify_frozen_training():
    plan, plan_sha = freeze.verify_plan()
    assert isinstance(plan_sha, str)
    require(plan['evaluation_precommitment']['internal_dev_demand_seeds']==list(DEV_SEEDS),
            'Development demand seeds changed from frozen plan')
    require(plan['evaluation_precommitment']['eval_sumo_seed_fixed']==SUMO_SEED and
            plan['evaluation_precommitment']['eval_horizon_seconds']==HORIZON,
            'Frozen development SUMO seed/horizon changed')
    require(plan['evaluation_precommitment']['expected_vehicles']==FLEET and
            plan['evaluation_precommitment']['expected_cohort_vehicles']==COHORT_SIZE and
            plan['evaluation_precommitment']['cohort_depart_window']=='[300,3600)',
            'Frozen development cohort or size changed')
    require(plan['evaluation_precommitment']['policy_inference'] ==
            'deterministic with pre-step action masks',
            'Frozen policy inference rule changed')
    require(plan['evaluation_precommitment']['model_selection_after_freeze'].startswith('NO model'),
            'Model selection prohibition missing')
    require(plan['design']['obs_dim']==36 and plan['design']['parameter_count']==13251 and
            plan['design']['max_green_seconds']==30 and plan['design']['min_green_seconds']==10,
            'Frozen V2 obs/policy/signal-manager design drift')
    for job in plan['jobs']:
        require(trained.verify_trained_one(job, plan_sha) is not None,
                f'Missing/invalid formal V2 checkpoint: {job["job_id"]}')
    return plan, plan_sha


def verify_routes(plan):
    """Reads ONLY authorized 51007 and 51008 route XMLs; never 620xx/730xx."""
    with MANIFEST.open(encoding='utf-8-sig',newline='') as f:
        manifest = list(csv.DictReader(f))
    source = plan['inputs_integrity']['train_and_internal_dev_demands_sha256']
    routes = {}
    from build_policy_independent_cohorts import expand_route
    for demand in DEV_SEEDS:
        rows = [r for r in manifest if r['split']=='train' and int(r['demand_seed'])==demand]
        require(len(rows)==1, f'Missing/duplicate DEV manifest row: {demand}')
        r = rows[0]
        path = (SPLITS/'train'/f'moscow_train_demand_seed{demand}.rou.xml').resolve()
        require(path == (ROOT/r['route_file']).resolve() and path.is_file(),
                f'Development route pathname mismatch {demand}')
        digest_value = digest(path)
        require(digest_value == r['sha256'] == source[str(demand)]['sha256'],
                f'Development route checksum mismatch {demand}')
        require(source[str(demand)]['role']=='reserved_dev' and
                int(r['expected_vehicles_at_scale4'])==FLEET,
                f'Development route provenance mismatch {demand}')
        expanded, info = expand_route(path, 'train', demand)
        require(info['expanded_count']==FLEET and info['cohort_count']==COHORT_SIZE,
                'Route-defined cohort size mismatch')
        scheduled = {row['vehicle_id']: float(row['scheduled_depart_s']) for row in expanded}
        cohort = {row['vehicle_id']:float(row['scheduled_depart_s'])
                  for row in expanded if row['in_cohort']}
        require(len(scheduled)==FLEET and len(cohort)==COHORT_SIZE,
                'Duplicate route IDs or wrong cohort')
        routes[demand]={'path':path,'sha256':digest_value,'scheduled':scheduled,'cohort':cohort}
    return routes


def parse_tripinfo(path):
    require(path.is_file(), f'Missing TripInfo: {path}')
    completed = {}
    for _, element in ET.iterparse(path,events=('end',)):
        if element.tag != 'tripinfo':
            continue
        vid = element.attrib.get('id')
        require(bool(vid) and vid not in completed, 'Duplicate/blank TripInfo vehicle ID')
        keys = ('arrival','depart','departDelay','duration','waitingTime','timeLoss')
        row = {name: float(element.attrib[name]) for name in keys}
        require(all(math.isfinite(v) for v in row.values()),f'Nonfinite TripInfo: {vid}')
        require(0 <= row['arrival'] <= HORIZON+0.01 and
                row['duration']>=0 and row['waitingTime']>=0 and row['departDelay']>=0,
                f'Invalid TripInfo time: {vid}')
        completed[vid]=row
        element.clear()
    return completed


def metrics(completed, route, counts):
    scheduled, cohort = route['scheduled'],route['cohort']
    require(set(completed).issubset(scheduled),'TripInfo contains ID outside frozen demand')
    require(counts['arrived']==len(completed),'SUMO arrived != TripInfo count')
    require(0<=counts['arrived']<=counts['departed']<=FLEET and
            counts['teleports']>=0 and counts['remaining']>=0,
            'Invalid traffic counters')
    for vid, info in completed.items():
        require(close(scheduled[vid],info['depart']-info['departDelay']),
                f'TripInfo scheduled departure drift at {vid}')
    members = [completed[vid] for vid in cohort if vid in completed]
    restricted=mean(
        (completed[vid]['arrival'] if vid in completed else HORIZON)-scheduled_time
        for vid, scheduled_time in cohort.items()
    )
    eligible=(len(cohort)==COHORT_SIZE and len(members)==COHORT_SIZE and counts['departed']==FLEET and
              counts['arrived']==FLEET and counts['remaining']==0 and counts['teleports']==0)
    return {
        'cohort_size':len(cohort), 'cohort_completed':len(members),
        'cohort_unfinished':len(cohort)-len(members),
        'all_demand_unfinished':FLEET-counts['arrived'],
        'all_demand_uninserted':FLEET-counts['departed'],
        'waiting_ranking_eligible':eligible,
        'cohort_waiting_completed_s_DESCRIPTIVE':mean(x['waitingTime'] for x in members) if members else None,
        'cohort_travel_completed_s_DESCRIPTIVE':mean(x['duration'] for x in members) if members else None,
        'cohort_timeloss_completed_s_DESCRIPTIVE':mean(x['timeLoss'] for x in members) if members else None,
        'cohort_waiting_s_IF_ELIGIBLE':mean(x['waitingTime'] for x in members) if eligible else None,
        'cohort_travel_s_IF_ELIGIBLE':mean(x['duration'] for x in members) if eligible else None,
        # This restricted elapsed from SCHEDULED departure is a LOWER BOUND on
        # actual scheduled-to-arrival exposure, NOT waiting or travel duration.
        'cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s':restricted,
    }


def result_paths(spec):
    name=spec['run_id']
    return TRIPS/(name+'.xml'),RUNS/(name+'.json')


def inspect_existing(spec, route, ckpt_sha, plan_sha):
    trip, json_path = result_paths(spec)
    if not trip.exists() and not json_path.exists():
        return None
    require(trip.is_file() and json_path.is_file(),
            f'Partial output for {spec["run_id"]}; stop and inspect; never overwrite')
    row=json.loads(json_path.read_text(encoding='utf-8'))
    for key,value in spec.items():
        require(row.get(key)==value,f'{spec["run_id"]}: {key} mismatch')
    for key,value in (('frozen_training_plan_sha256',plan_sha),
                      ('route_sha256',route['sha256']),
                      ('checkpoint_sha256',ckpt_sha),
                      ('tripinfo_sha256',digest(trip))):
        require(row.get(key)==value,f'{spec["run_id"]}: {key} SHA drift')
    require(row.get('status')=='V2_INTERNAL_DEVELOPMENT_POST_HOC_NOT_EXTERNAL_VALIDATION' and
            row.get('sumo_seed')==SUMO_SEED and row.get('episode_seconds')==HORIZON and
            row.get('decision_ticks')==HORIZON//DECISION and
            row.get('mask_checks')==3*(HORIZON//DECISION) and
            row.get('rejected_switches')==0 and row.get('forced_mid_interval_switches')==0 and
            row.get('deterministic_policy_inference') is True and
            row.get('cohort_size')==COHORT_SIZE and
            row.get('held_out_test_accessed') is False,
            f'{spec["run_id"]}: metadata/count invariants mismatch')
    records=parse_tripinfo(trip)
    counts={name:int(row[name]) for name in ('departed','arrived','teleports','remaining')}
    recalculated=metrics(records,route,counts)
    for key,value in recalculated.items():
        saved = row.get(key)
        if isinstance(value, float):
            require(saved is not None and math.isclose(float(saved),value,abs_tol=1e-7),
                    f'{spec["run_id"]}: {key} value drift')
        else:
            require(saved==value, f'{spec["run_id"]}: {key} value drift')
    return row


def context():
    plan, plan_sha=verify_frozen_training()
    routes=verify_routes(plan)
    specs=specs_from_jobs(plan['jobs'])
    checks={j['job_id']:digest(trained.job_paths(j)[1]) for j in plan['jobs']}
    return plan,plan_sha,routes,specs,checks


def audit(*,verbose=True):
    plan,plan_sha,routes,specs,checks=context()
    complete, missing = [],[]
    for spec in specs:
        prior=inspect_existing(spec,routes[spec['development_demand_seed']],
                               checks[spec['job_id']],plan_sha)
        (missing if prior is None else complete).append(spec if prior is None else prior)
        if verbose:
            if prior is None:
                print('MISSING',spec['run_id'])
            else:
                print('PASS   ',spec['run_id'],f'| arrived={prior["arrived"]}/{FLEET}',
                      f'teleports={prior["teleports"]}',
                      f'cohort={prior["cohort_completed"]}/{COHORT_SIZE}',
                      f'eligible={prior["waiting_ranking_eligible"]}')
    print(f'V2 DEVELOPMENT STATUS: complete={len(complete)}/{EXPECTED_CASES} '
          f'missing={len(missing)}/{EXPECTED_CASES}')
    print('Development 51007/51008: NON-INDEPENDENT of V1 training history')
    print('V1 validation 620xx / TEST 730xx route XMLs/outcomes opened: NO')
    return plan,plan_sha,routes,specs,checks,complete,missing


def run_one(spec,route,ckpt_sha,plan_sha):
    """Worker: one deterministic real SUMO replay. No training, no selection."""
    import numpy as np
    import torch
    import traci
    from sb3_contrib import MaskablePPO
    from v2_downstream_env import MoscowTLSDownstreamV2Env

    torch.set_num_threads(1)
    require(spec['development_demand_seed'] in DEV_SEEDS,'Unauthorized evaluation demand')
    job_id=spec['job_id']
    job=next(j for j in freeze.jobs() if j['job_id']==job_id)
    model_path=trained.job_paths(job)[1]
    require(digest(model_path)==ckpt_sha,'Checkpoint bytes changed prior to inference')
    model=MaskablePPO.load(str(model_path),device='cpu')
    require(model.observation_space.shape==(36,) and model.action_space.n==2 and
            sum(int(p.numel()) for p in model.policy.parameters())==13251,
            'V2 checkpoint observation/action/capacity changed')
    trip,result_path=result_paths(spec)
    require(not trip.exists() and not result_path.exists(),
            f'Refusing to overwrite existing development result: {spec["run_id"]}')
    trip.parent.mkdir(parents=True,exist_ok=True)
    result_path.parent.mkdir(parents=True,exist_ok=True)
    env = MoscowTLSDownstreamV2Env(
        route_file=route['path'], tripinfo_output=trip,
        episode_seconds=HORIZON, decision_interval=DECISION,
        demand_scale=4.0, min_green=10, max_green=30,
        pressure_beta=spec['pressure_beta'],
        include_neighbor_obs=spec['variant'] in ('PPO-QN','PPO-QPN'),
        enforce_action_masks=True,
    )
    counters=Counter()
    one_choice=0
    mask_checks=0
    forced_mid_interval_switches=0
    rejected_switches=0
    final_remaining=None
    arrived_3600=None
    ticks=0
    try:
        obs,_=env.reset(seed=SUMO_SEED)
        require(tuple(env.agents)==AGENTS,'Different agent order at reset')
        for tick in range(HORIZON//DECISION):
            masks=np.stack([env.action_masks(a) for a in AGENTS]).astype(bool)
            batch=np.stack([obs[a] for a in AGENTS]).astype(np.float32)
            require(masks.shape==(3,2) and batch.shape==(3,36) and
                    bool(np.all(masks.any(axis=1))) and bool(np.isfinite(batch).all()),
                    'Invalid V2 policy input/action masks')
            actions,_=model.predict(batch,action_masks=masks,deterministic=True)
            actions=np.asarray(actions,dtype=int).reshape(-1)
            require(actions.shape==(3,) and bool(np.all(masks[np.arange(3),actions])) and
                    bool(np.all((actions==0)|(actions==1))),
                    'Model proposed masked/invalid action')
            obs, rewards, term, trunc, info=env.step({agent:int(actions[i]) for i,agent in enumerate(AGENTS)})
            ticks+=1
            mask_checks+=3
            one_choice+=int(np.sum(np.sum(masks,axis=1)==1))
            traffic=info[AGENTS[0]]['traffic_counts']
            for key in ('departed','arrived','teleports'):
                counters[key]+=int(traffic[key])
            for agent in AGENTS:
                require(math.isfinite(float(rewards[agent])),'Nonfinite reward')
                rejected_switches=max(rejected_switches,int(info[agent]['rejected_switches']))
                forced_mid_interval_switches+=sum(x=='forced_max_green' for x in info[agent]['outcomes'][1:])
            require(not any(term.values()), 'Unexpected early agent termination')
            if int(info[AGENTS[0]]['sim_time'])==3600:
                arrived_3600=counters['arrived']
            if tick==HORIZON//DECISION-1:
                require(all(trunc.values()),'Expected final truncation')
                final_remaining=int(traci.simulation.getMinExpectedNumber())
            else:
                require(not any(trunc.values()),'Unexpected early truncation')
    finally:
        env.close()
    require(ticks==840 and mask_checks==2520 and arrived_3600 is not None and
            final_remaining is not None and rejected_switches==0 and
            forced_mid_interval_switches==0,'V2 runtime QA not satisfied')
    records=parse_tripinfo(trip)
    counts={name:int(counters[name]) for name in ('departed','arrived','teleports')}
    counts['remaining']=final_remaining
    computed=metrics(records,route,counts)
    result={
        **spec,
        'status':'V2_INTERNAL_DEVELOPMENT_POST_HOC_NOT_EXTERNAL_VALIDATION',
        'frozen_training_plan_sha256':plan_sha,
        'sumo_seed':SUMO_SEED,
        'episode_seconds':HORIZON,
        'decision_ticks':ticks,
        'deterministic_policy_inference':True,
        'mask_checks':mask_checks,
        'single_choice_masks':one_choice,
        'rejected_switches':rejected_switches,
        'forced_mid_interval_switches':forced_mid_interval_switches,
        **counts,
        'arrived_3600':arrived_3600,
        **computed,
        'route_sha256':route['sha256'],
        'checkpoint_sha256':ckpt_sha,
        'tripinfo_sha256':digest(trip),
        'held_out_test_accessed':False,
    }
    with result_path.open('x',encoding='utf-8') as f:
        f.write(json.dumps(result,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    require(inspect_existing(spec,route,ckpt_sha,plan_sha) is not None,
            'Newly written V2 development result failed self-audit')
    print(f'PASS: {spec["run_id"]} | arrived={counts["arrived"]}/{FLEET} '
          f'| teleports={counts["teleports"]} '
          f'| cohort={computed["cohort_completed"]}/{COHORT_SIZE} '
          f'| eligible={computed["waiting_ranking_eligible"]}',flush=True)
    print('V1 620xx / TEST 730xx accessed: NO',flush=True)


def run_child(spec):
    LOGS.mkdir(parents=True,exist_ok=True)
    logfile=LOGS/(spec['run_id']+'.console.log')
    require(not logfile.exists(), f'Refusing to overwrite log: {logfile}')
    command=[sys.executable,str(Path(__file__).resolve()),'--worker','--run-id',spec['run_id']]
    print('RUNNING',spec['run_id'],'| log:',logfile,flush=True)
    warnings=0
    with logfile.open('x',encoding='utf-8',errors='replace') as out:
        proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              encoding='utf-8',errors='replace',text=True,bufsize=1)
        try:
            for line in proc.stdout:
                out.write(line)
                if line.startswith('PASS:') or line.startswith('V1 620xx'):
                    print(line.rstrip(),flush=True)
                elif 'Warning: Teleporting vehicle' in line:
                    warnings+=1
                    if warnings<=3:
                        print('DEV WARNING:',line.rstrip(),flush=True)
            code=proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate();proc.wait()
    print(f'{spec["run_id"]}: SUMO teleport warnings={warnings}, exit_code={code}; '
          f'full log={logfile}',flush=True)
    require(code==0, f'Development job failed; inspect {logfile} and partial outputs')


def summarize(rows, plan_sha):
    require(len(rows)==EXPECTED_CASES,'Cannot summarize incomplete 40-run development grid')
    by_id={(x['variant'],x['training_seed'],x['development_demand_seed']):x for x in rows}
    require(len(by_id)==EXPECTED_CASES,'Duplicate development case IDs')
    arm_summary=[]
    for variant in freeze.VARIANTS:
        subset=[x for x in rows if x['variant']==variant]
        require(len(subset)==10,'Missing variant runs')
        eligible=[x for x in subset if x['waiting_ranking_eligible']]
        arm_summary.append({
            'variant':variant,
            'runs':10,
            'eligible_runs':len(eligible),
            'sum_teleports':sum(x['teleports'] for x in subset),
            'sum_unfinished_all_demand':sum(x['all_demand_unfinished'] for x in subset),
            'mean_completion_fraction_all_runs':mean(x['cohort_completed']/COHORT_SIZE for x in subset),
            'mean_restricted_scheduled_to_arrival_LOWER_BOUND_s':mean(
                x['cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s'] for x in subset),
            'mean_waiting_s_IF_ALL_TEN_ELIGIBLE': mean(
                x['cohort_waiting_s_IF_ELIGIBLE'] for x in eligible) if len(eligible)==10 else None,
        })
    blocks=[]
    for seed in freeze.SEEDS:
        for demand in DEV_SEEDS:
            records={v:by_id[(v,seed,demand)] for v in freeze.VARIANTS}
            complete=all(x['waiting_ranking_eligible'] for x in records.values())
            blocks.append({
                'training_seed':seed,'development_demand_seed':demand,
                'all_four_eligible':complete,
                'waiting_2x2_interaction_s_IF_ALL_ELIGIBLE': (
                    records['PPO-QPN']['cohort_waiting_s_IF_ELIGIBLE'] -
                    records['PPO-QP']['cohort_waiting_s_IF_ELIGIBLE'] -
                    records['PPO-QN']['cohort_waiting_s_IF_ELIGIBLE'] +
                    records['PPO-Q']['cohort_waiting_s_IF_ELIGIBLE']) if complete else None,
            })
    return {
        'status':'V2_POST_HOC_INTERNAL_DEV_DIAGNOSTIC_NO_MODEL_SELECTION',
        'frozen_training_plan_sha256':plan_sha,
        'total_runs':EXPECTED_CASES,
        'all_four_eligible_blocks':sum(b['all_four_eligible'] for b in blocks),
        'arms':arm_summary,
        'paired_seed_demand_blocks':blocks,
        'decision':'NO POLICY, TRAINING SEED, OR BETA SELECTED',
        'external_independence':'NOT INDEPENDENT OF V1 RESEARCH/TRAINING HISTORY',
        'held_out_test_accessed':False,
    }


def self_test():
    # Self-test only pure code with synthetic data: does NOT touch project files.
    jobs=[{'job_id':freeze.job_label(v,s),'variant':v,'training_seed':s,
           'pressure_beta':freeze.BETAS[v]} for v in freeze.VARIANTS for s in freeze.SEEDS]
    specs=specs_from_jobs(jobs)
    require(specs[0]['run_id']=='ppo_q_v2_seed11_development51007' and
            specs[-1]['run_id']=='ppo_qpn_v2_seed55_development51008',
            'Unexpected frozen V2 grid order')
    co={'scheduled':{'x':320.0,'y':500.0,'z':700.0},
        'cohort':{'x':320.0,'y':500.0,'z':700.0}}
    trips={'x':{'arrival':800.0,'depart':330.0,'departDelay':10.0,'waitingTime':12.0,
                'duration':470.0,'timeLoss':20.0},
           'y':{'arrival':810.0,'depart':505.0,'departDelay':5.0,'waitingTime':20.0,
                'duration':305.0,'timeLoss':25.0}}
    m=metrics(trips,co,{'departed':2,'arrived':2,'remaining':1,'teleports':0})
    require(m['cohort_unfinished']==1 and m['cohort_waiting_s_IF_ELIGIBLE'] is None and
            m['cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s']>0,
            'Unfinished must never be ranked by completed-only waiting')
    m2=metrics({**trips,'z':{'arrival':810.0,'depart':705.0,'departDelay':5.0,
                             'waitingTime':0.0,'duration':105.0,'timeLoss':0.0}},
               co,{'departed':3,'arrived':3,'remaining':0,'teleports':1})
    require(m2['waiting_ranking_eligible'] is False,
            'Teleport must make a run ineligible despite all cars arriving')
    fake=[]
    for spec in specs:
        fake.append({**spec,'waiting_ranking_eligible':False,'teleports':0,
                     'all_demand_unfinished':1,'cohort_completed':1199,
                     'cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s':300,
                     'cohort_waiting_s_IF_ELIGIBLE':None})
    summary=summarize(fake,'a'*64)
    require(all(a['mean_waiting_s_IF_ALL_TEN_ELIGIBLE'] is None for a in summary['arms']) and
            summary['all_four_eligible_blocks']==0,
            'Ineligible runs must not produce a pooled ordinary-waiting ranking')
    valid=[]
    wait={'PPO-Q':10.0,'PPO-QN':8.0,'PPO-QP':9.0,'PPO-QPN':8.0}
    for spec in specs:
        valid.append({**spec,'waiting_ranking_eligible':True,'teleports':0,
                      'all_demand_unfinished':0,'cohort_completed':1200,
                      'cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s':200,
                      'cohort_waiting_s_IF_ELIGIBLE':wait[spec['variant']]})
    valid_summary=summarize(valid,'b'*64)
    require(valid_summary['all_four_eligible_blocks']==10 and
            all(abs(x['waiting_2x2_interaction_s_IF_ALL_ELIGIBLE']-1.0)<1e-10
                for x in valid_summary['paired_seed_demand_blocks']),
            '2x2 factorial interaction algebra or matching broken')
    valid[0]['waiting_ranking_eligible']=False
    valid[0]['cohort_waiting_s_IF_ELIGIBLE']=None
    excluded=summarize(valid,'c'*64)
    require(excluded['all_four_eligible_blocks']==9 and
            excluded['arms'][0]['mean_waiting_s_IF_ALL_TEN_ELIGIBLE'] is None,
            'Ineligible paired block leaked into waiting comparison')
    print('PASS: synthetic eligible 2x2 interactions; one ineligible block excluded consistently')
    print('PASS: 40 unique development jobs, frozen V2 2x2 / 5 training seeds x 2 demands')
    print('PASS: incomplete/teleport cases reject ordinary waiting ranking, retain restricted lower bound')
    print('PASS: all-ineligible 2x2 factorial blocks cannot create waiting interaction')
    print('PASS: self-test uses synthetic data only; NO project files read, NO output written')
    print('STEP 5.25 V2 DEVELOPMENT GRID SELF-TEST COMPLETED')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    for name in ('self-test','audit','next','all','summary','worker'):
        group.add_argument('--'+name,action='store_true')
    parser.add_argument('--run-id',default=None)
    args=parser.parse_args()
    print('='*96)
    print('STEP 5.25 — FORMAL V2 CHECKPOINTS / INTERNAL DEVELOPMENT (NOT EXTERNAL TEST)',flush=True)
    print('='*96)
    if args.self_test:
        self_test();return
    plan,sha,routes,specs,checks,complete,missing=audit(verbose=args.audit)
    if args.audit:
        print('STEP 5.25 DEVELOPMENT READ-ONLY AUDIT COMPLETED');return
    if args.worker:
        require(args.run_id is not None,'--worker needs --run-id')
        spec=next((s for s in specs if s['run_id']==args.run_id),None)
        require(spec is not None,'Worker run ID not in frozen 40-run grid')
        require(spec in missing,'Worker may run ONLY a not-yet-executed case')
        run_one(spec,routes[spec['development_demand_seed']],checks[spec['job_id']],sha)
        return
    require(args.run_id is None,'--run-id is worker-only')
    if args.next or args.all:
        batch=missing[:1] if args.next else missing
        for i,spec in enumerate(batch,1):
            print(f'CASE {i}/{len(batch)}',flush=True)
            run_child(spec)
        _,_,_,_,_,complete_now,missing_now=audit(verbose=False)
        print(f'STEP 5.25 DEVELOPMENT EXECUTION COMPLETED: '
              f'complete={len(complete_now)}/40 missing={len(missing_now)}/40')
        print('No model selection; previous 620xx validation/test untouched',flush=True)
        return
    require(not missing,'Refuse summary until all 40 development runs complete')
    summary=summarize(complete,sha)
    report=OUTPUT/'development_summary_NO_SELECTION_v1.json'
    require(not report.exists(),f'Refusing to overwrite summary: {report}')
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with report.open('x',encoding='utf-8') as f:
        f.write(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print('V2 INTERNAL DEVELOPMENT SUMMARY (descriptive only):')
    for arm in summary['arms']:
        print(f'  {arm["variant"]:7} eligible={arm["eligible_runs"]}/10 '
              f'teleports={arm["sum_teleports"]} '
              f'unfinished={arm["sum_unfinished_all_demand"]} '
              f'waiting_IF_ALL_10_ELIGIBLE={arm["mean_waiting_s_IF_ALL_TEN_ELIGIBLE"]}')
    print('All-four-eligible paired blocks:',summary['all_four_eligible_blocks'],'/10')
    print('POLICY/BETA/SEED SELECTED: NONE')
    print('Held-out TEST 730xx and old V1 validation 620xx opened: NO')
    print('Saved:',report)
    print('STEP 5.25 V2 DEVELOPMENT SUMMARY COMPLETED')

if __name__=='__main__':
    main()
