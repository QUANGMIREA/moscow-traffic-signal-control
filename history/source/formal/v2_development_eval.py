r"""Step 5.22 V2 exploratory, deterministic development evaluation.

Use ONLY train-demand seeds 51007/51008 RESERVED from V2 training,
which were used in V1 experiments and are NOT a fresh external test.
V1 validation 620xx and held-out test 730xx are NEVER opened.

From project root:
  .\.venv\Scripts\python.exe tests\v2_development_eval.py --self-test
  .\.venv\Scripts\python.exe tests\v2_development_eval.py --variant PPO-Q --seed 11 --demand 51007

This is exploratory diagnosis. Waiting times are rankable ONLY if 1312/1312
arrive, no vehicles remain and zero teleports. No beta selection.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
import xml.etree.ElementTree as ET

import numpy as np

from v2_maskable_experiment import (
    ROOT, SPLITS, MANIFEST, EXPLORATORY_OUTPUT,
    VARIANTS, SEEDS, RESERVED_V2_DEV_SEEDS, AGENTS,
    checksum, variant_config, EXPECTED_POLICY_PARAMETERS,
)

RESULTS = ROOT / '04_Experiments' / 'multi_agent_design' / 'v2_exploratory_development_v1'
HORIZON, WARMUP, COHORT_END = 4200, 300.0, 3600.0
EXPECTED_FLEET, EXPECTED_COHORT = 1312, 1200
SUMO_SEED = 2028


def require(condition: bool, message: str):
    if not condition:
        raise RuntimeError(message)


def dev_route(demand: int):
    require(demand in RESERVED_V2_DEV_SEEDS, 'Only reserved V2 internal development demand allowed')
    with MANIFEST.open(encoding='utf-8-sig', newline='') as f:
        matches = [r for r in csv.DictReader(f)
                   if r['split']=='train' and int(r['demand_seed'])==demand]
    require(len(matches)==1, 'Missing/duplicate reserved seed in demand manifest')
    item=matches[0]
    route=(SPLITS/'train'/f'moscow_train_demand_seed{demand}.rou.xml').resolve()
    require(route==(ROOT/item['route_file']).resolve() and route.is_file(), 'Reserved V2 route path mismatch')
    require(checksum(route)==item['sha256'], 'Reserved V2 route SHA256 mismatch')
    require(int(item['expected_vehicles_at_scale4'])==EXPECTED_FLEET,'Unexpected V2 development fleet')
    return route


def route_derived_cohort(route: Path, demand: int):
    # Reuse policy-independent Step 5.20d route expander; do not infer from rounded tripinfo.
    from build_policy_independent_cohorts import expand_route
    expanded, summary = expand_route(route, 'train', demand)
    require(summary['expanded_count']==EXPECTED_FLEET and summary['cohort_count']==EXPECTED_COHORT,
            'Wrong policy-independent route cohort')
    return {row['vehicle_id']: float(row['scheduled_depart_s']) for row in expanded}, {
        row['vehicle_id']: float(row['scheduled_depart_s'])
        for row in expanded if row['in_cohort']
    }


def parse_tripinfo(path: Path):
    completed={}
    for _evt, el in ET.iterparse(path, events=('end',)):
        if el.tag != 'tripinfo':
            continue
        vid=el.attrib['id']
        require(vid not in completed, f'Duplicate completed ID {vid}')
        completed[vid]={
            'arrival':float(el.attrib['arrival']),
            'waiting':float(el.attrib['waitingTime']),
            'duration':float(el.attrib['duration']),
            'depart':float(el.attrib['depart']),
            'depart_delay':float(el.attrib['departDelay']),
        }
        require(all(math.isfinite(v) for v in completed[vid].values()), 'Nonfinite trip')
        el.clear()
    return completed


def self_test():
    assert RESERVED_V2_DEV_SEEDS==(51007,51008)
    assert all(seed not in range(62001,62004) and seed not in range(73001,73006)
               for seed in RESERVED_V2_DEV_SEEDS)
    assert HORIZON==4200 and WARMUP==300 and COHORT_END==3600
    assert (HORIZON//5)*3==2520
    print('PASS: V2 development evaluator limited to 51007/51008, 4200s / 1200 vehicle cohort')
    print('PASS: no project inputs accessed; no V1 validation/test outcomes opened')
    print('STEP 5.22 V2 DEVELOPMENT-EVAL SELF-TEST COMPLETED')


def evaluate(variant: str, seed: int, demand: int):
    if variant not in VARIANTS or seed not in SEEDS or demand not in RESERVED_V2_DEV_SEEDS:
        raise ValueError('Unauthorized variant/training seed/development route')
    route = dev_route(demand)
    all_scheduled, cohort = route_derived_cohort(route, demand)
    runname=f'{variant.lower().replace("-","_")}_v2_36d_exploratory_seed{seed}'
    source=EXPLORATORY_OUTPUT / runname
    model_path, metadata_path = source/'model.zip', source/'metadata.json'
    require(model_path.is_file() and metadata_path.is_file(),'Missing V2 exploratory checkpoint/metadata')
    meta=json.loads(metadata_path.read_text(encoding='utf-8'))
    require(meta['status']=='EXPLORATORY_NOT_V2_PROTOCOL_FROZEN_NOT_VALIDATED',
            'Unexpected V2 checkpoint provenance')
    require(meta['variant']==variant and meta['training_seed']==seed
            and meta['obs_dim']==36 and meta['parameters']==EXPECTED_POLICY_PARAMETERS,
            'V2 checkpoint metadata mismatch')
    require(meta['sha256_model']==checksum(model_path), 'V2 checkpoint SHA256 changed')
    require(meta['sha256_v2_environment_source']==checksum(Path(__file__).with_name('v2_downstream_env.py')),
            'V2 source modified since checkpoint')
    require(meta['sha256_downstream_core']==checksum(Path(__file__).with_name('v2_downstream_core.py')),
            'V2 core modified since checkpoint')
    require(meta['sha256_runner']==checksum(Path(__file__).with_name('v2_maskable_experiment.py')),
            'V2 runner modified since checkpoint')
    assert meta['pressure_beta']==variant_config(variant)['pressure_beta']

    from sb3_contrib import MaskablePPO
    import traci
    from v2_downstream_env import MoscowTLSDownstreamV2Env
    model=MaskablePPO.load(str(model_path), device='cpu')
    require(model.observation_space.shape==(36,) and model.action_space.n==2,
            'Wrong V2 checkpoint spaces')
    require(sum(int(p.numel()) for p in model.policy.parameters())==EXPECTED_POLICY_PARAMETERS,
            'Wrong V2 checkpoint capacity')

    run_id=f'{runname}_dev{demand}'
    trip = RESULTS/'tripinfo'/f'{run_id}.xml'
    output=RESULTS/'runs'/f'{run_id}.json'
    require(not trip.exists() and not output.exists(), 'V2 development results exist; refusing overwrite')
    trip.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    env=MoscowTLSDownstreamV2Env(
        route_file=route, episode_seconds=HORIZON, decision_interval=5,
        demand_scale=4.0, min_green=10, max_green=30,
        tripinfo_output=trip, enforce_action_masks=True, **variant_config(variant),
    )
    counts=Counter()
    one_choice=0
    last_remaining=None
    try:
        obs,_=env.reset(seed=SUMO_SEED)
        for tick in range(HORIZON//5):
            masks=np.stack([env.action_masks(a) for a in AGENTS]).astype(bool)
            batch=np.stack([obs[a] for a in AGENTS]).astype(np.float32)
            require(masks.shape==(3,2) and batch.shape==(3,36), 'Bad development obs/mask')
            actions,_=model.predict(batch, action_masks=masks, deterministic=True)
            actions=np.asarray(actions).reshape(-1).astype(int)
            require(np.all(masks[np.arange(3),actions]),'Invalid V2 development action')
            obs,rewards,terms,trunc,infos=env.step({a:int(actions[i]) for i,a in enumerate(AGENTS)})
            for key in ('departed','arrived','teleports'):
                counts[key]+=int(infos[AGENTS[0]]['traffic_counts'][key])
            one_choice+=int(np.sum(np.sum(masks,axis=1)==1))
            require(all(info['rejected_switches']==0 for info in infos.values()),
                    'Rejected masked action in V2 development replay')
            if tick==HORIZON//5-1:
                require(all(trunc.values()),'Missing final terminal flags')
                last_remaining=int(traci.simulation.getMinExpectedNumber())
            else:
                require(not any(trunc.values()),'Unexpected early truncation')
    finally:
        env.close()

    trips=parse_tripinfo(trip)
    require(set(trips).issubset(all_scheduled),'TripInfo contains vehicle not in exact route')
    require(counts['arrived']==len(trips),'SUMO departed/arrival count inconsistent with TripInfo')
    for vid, data in trips.items():
        require(abs(all_scheduled[vid]-(data['depart']-data['depart_delay']))<=0.035,
                f'Unexpected scheduled departure mismatch: {vid}')
    completed=[trips[vid] for vid in cohort if vid in trips]
    elapsed_lower_bound=mean(
        (trips[vid]['arrival'] if vid in trips else HORIZON)-scheduled
        for vid, scheduled in cohort.items()
    )
    eligible=(len(completed)==EXPECTED_COHORT and counts['departed']==EXPECTED_FLEET
              and counts['arrived']==EXPECTED_FLEET and counts['teleports']==0
              and last_remaining==0)
    result={
        'status':'V2_INTERNAL_DEVELOPMENT_EXPLORATORY_NOT_FORMAL',
        'run_id':run_id,'variant':variant,'train_seed':seed,'dev_demand_seed':demand,
        'sumo_seed':SUMO_SEED,'episode_seconds':HORIZON,
        'route_sha256':checksum(route),'checkpoint_sha256':checksum(model_path),
        'tripinfo_sha256':checksum(trip),'cohort_size':EXPECTED_COHORT,
        'cohort_completed':len(completed),'departed':counts['departed'],
        'arrived':counts['arrived'],'remaining':last_remaining,
        'teleports':counts['teleports'],'single_choice_masks':one_choice,
        'waiting_rankable':eligible,
        'mean_waiting_completed_DESCRIPTIVE':mean(x['waiting'] for x in completed) if completed else None,
        'mean_travel_completed_DESCRIPTIVE':mean(x['duration'] for x in completed) if completed else None,
        'restricted_scheduled_to_arrival_LOWER_BOUND_s':elapsed_lower_bound,
        'heldout_test_accessed':False,
    }
    output.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'PASS: {run_id} arrived={counts["arrived"]}/{EXPECTED_FLEET} '
          f'cohort={len(completed)}/{EXPECTED_COHORT} teleports={counts["teleports"]} '
          f'eligible={eligible}')
    print('Saved:',output)
    print('V1 validation/test accessed: NO; beta selected: NO')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--variant',choices=VARIANTS,default='PPO-Q')
    parser.add_argument('--seed',type=int,choices=SEEDS,default=11)
    parser.add_argument('--demand',type=int,choices=RESERVED_V2_DEV_SEEDS,default=51007)
    args=parser.parse_args()
    if args.self_test: self_test()
    else: evaluate(args.variant,args.seed,args.demand)

if __name__=='__main__': main()
