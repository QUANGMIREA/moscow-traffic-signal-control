r"""STEP 5.27 — SHA256 PRE-TEST FREEZE for V2 factorial evaluation.

Place BOTH 5.27 files into existing project tests/ folder.
From .:
  .\\.venv\\Scripts\\python.exe tests\\v2_external_test_freeze.py --self-test
  .\\.venv\\Scripts\\python.exe tests\\v2_external_test_freeze.py --dry-run
  .\\.venv\\Scripts\\python.exe tests\\v2_external_test_freeze.py --freeze
  .\\.venv\\Scripts\\python.exe tests\\v2_external_test_freeze.py --audit

This script never opens held-out TEST route XML or results. It verifies only
frozen V2 training/development provenance, and TEST rows in the existing
manifest (filenames and SHA256 *declared* by the manifest, not file contents).
It does not run SUMO and cannot select models/beta/seeds.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import v2_formal_freeze as f24
import v2_formal_train_grid as train
import v2_formal_development_grid as dev
import v2_development_closeout as closeout

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests'
SPLITS = ROOT / '03_SUMO_Network' / 'demand_splits_v1'
PREF = ROOT / '04_Experiments' / 'multi_agent_design' / 'formal_preflight'
FROZEN = PREF / 'v2_external_test_plan_FROZEN_v1.json'
HASH = PREF / 'v2_external_test_plan_FROZEN_v1.sha256'
JOBS = PREF / 'v2_external_test_jobs_FROZEN_v1.csv'
RUNNER = 'v2_external_test_grid.py'
THIS = 'v2_external_test_freeze.py'
TEST_DEMANDS = (73001,73002,73003,73004,73005)
EXPECTED = 100
SOURCE_FILES = (THIS,RUNNER,'v2_formal_freeze.py','v2_formal_train_grid.py',
                'v2_formal_development_grid.py','v2_development_closeout.py',
                'v2_downstream_env.py','v2_maskable_experiment.py',
                'shared_masked_vec_env.py','multi_tls_parallel_env.py',
                'build_policy_independent_cohorts.py')


def need(value, reason):
    if not value:
        raise RuntimeError(reason)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1<<20), b''):
            h.update(chunk)
    return h.hexdigest()


def encoded(item):
    return (json.dumps(item,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8')


def declared_test_routes(plan):
    """Inspect ONLY manifest metadata; do not resolve/open/inspect TEST route XMLs."""
    manifest = SPLITS/'demand_manifest.csv'
    need(manifest.is_file(), 'Missing demand manifest')
    need(digest(manifest) == plan['inputs_integrity']['demand_manifest_sha256'],
         'Manifest drift since 5.24 training freeze')
    with manifest.open('r',encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    results=[]
    for seed in TEST_DEMANDS:
        matches=[r for r in rows if r['split']=='test' and int(r['demand_seed'])==seed]
        need(len(matches)==1,f'Test seed {seed} absent/duplicated in manifest')
        r=matches[0]
        expected=f'moscow_test_demand_seed{seed}.rou.xml'
        route_name=Path(r['route_file'].replace('\\','/')).name
        need(route_name==expected, f'Test manifest route filename unexpected: {seed}')
        need(re.fullmatch(r'[0-9a-f]{64}',r['sha256'].lower()) is not None,
             'Test manifest checksum malformed')
        need(int(r['expected_vehicles_at_scale4'])==1312,
             'Test manifest expected fleet differs')
        results.append({'demand_seed':seed,'declared_route_sha256':r['sha256'].lower(),
                        'declared_expected_vehicles':1312,'manifest_basename':route_name})
    return results


def source_shas():
    out={}
    for name in SOURCE_FILES:
        p=TESTS/name
        need(p.is_file(),f'Missing required tests\\{name}')
        out[name]=digest(p)
    return out


def prior_audit():
    plan,plan_sha=f24.verify_plan()
    need(plan.get('evaluation_precommitment',{}).get('heldout_test_demand_seeds')==list(TEST_DEMANDS),
         'Frozen training protocol TEST seed list differs')
    need(plan['evaluation_precommitment']['test_runs_planned']==EXPECTED,
         'Frozen planned TEST run count differs')
    need(plan['evaluation_precommitment']['formal_test_execution_script']==
         'TO_BE_IMPLEMENTED_AND_HASH_FROZEN_BEFORE_TEST',
         'Expected formal pre-TEST code freeze has not been documented')
    status=train.audit_grid(verbose=False)
    need(len(status)==20 and all(result is not None for _,result in status),
         'Must have 20/20 verified formal checkpoints')
    closeout_data, closeout_plan, _=closeout.audit_real()
    need(closeout_plan==plan_sha,'Development closeout/train-plan mismatch')
    need(closeout_data['runs']==40 and closeout_data['eligible_runs']==38 and
         closeout_data['all_four_eligible_blocks']==8 and
         len(closeout_data['ineligible_runs'])==2,
         'Development results differ from completed 5.26 closeout')
    saved = closeout.REPORT_DIR/'v2_development_closeout_NO_SELECTION.json'
    need(saved.is_file(), '5.26 report JSON missing; run --report and preserve output')
    record=json.loads(saved.read_text(encoding='utf-8'))
    need(record['frozen_plan_sha256']==plan_sha and
         record['runs']==40 and record['eligible_runs']==38 and
         record['no_selection']=='NO POLICY, BETA OR SEED SELECTED',
         '5.26 report does not match no-selection closeout')
    test_metadata=declared_test_routes(plan)
    checks={j['job_id']:digest(train.job_paths(j)[1]) for j in plan['jobs']}
    # 5.25 does NOT expose SAVED_SUMMARY. 5.26 defines this audited path.
    need(closeout.SAVED_SUMMARY.is_file(),
         'Missing audited 5.25 development summary; run 5.25 --summary')
    return plan,plan_sha, test_metadata,checks,digest(saved),digest(closeout.SAVED_SUMMARY)


def cases(plan):
    return [
        {'run_id':f'{j["job_id"]}_test{seed}',
         'job_id':j['job_id'],
         'variant':j['variant'],
         'training_seed':j['training_seed'],
         'pressure_beta':j['pressure_beta'],
         'test_demand_seed':seed}
        for j in plan['jobs'] for seed in TEST_DEMANDS
    ]


def construct(*, timestamp):
    plan,sha,metadata,models,closeout_sha,summary_sha=prior_audit()
    specs=cases(plan)
    need(len(specs)==EXPECTED and len(set(s['run_id'] for s in specs))==EXPECTED,
         'Must include exactly 100 unique frozen test runs')
    return {
      'protocol':'V2_FULL_FACTORIAL_EXTERNAL_TEST_POST_HOC_DESIGN',
      'revision':1,
      'status':'FROZEN_EVALUATION_CODE_AND_METRICS_BEFORE_FIRST_730XX_ROUTE_READ',
      'frozen_utc':timestamp,
      'scientific_limits':{
        'post_hoc_v2_design':'Inspected V1 validation 620xx inspired V2; disclose this in all reporting',
        'not_a_v1_selected_beta':'beta 0.10 fixed post hoc; V1 no common beta eligible',
        'historical_development':'V2 development 51007/51008 not independent of V1 training',
        'do_not_reselect':'No checkpoint, seed, policy, beta or evaluation metric may be selected after test',
        'spatial_scope':'three TLS A2/A3/A4 at two physical intersections',
      },
      'provenance':{
        'frozen_training_plan_sha256':sha,
        'v2_development_closeout_sha256':closeout_sha,
        'v2_development_summary_sha256':summary_sha,
        'dependency_source_sha256':source_shas(),
        'model_checkpoint_sha256':models,
        'frozen_manifest_sha256':plan['inputs_integrity']['demand_manifest_sha256'],
        'test_routes_DECLARED_IN_MANIFEST_NOT_OPENED':metadata,
      },
      'evaluation':{
        'arms':list(f24.VARIANTS),
        'training_seeds':list(f24.SEEDS),
        'test_demand_seeds':list(TEST_DEMANDS),
        'all_cases':EXPECTED,
        'simulator_seed':2028,
        'deterministic_masked_inference':True,
        'horizon_seconds':4200,
        'action_interval_seconds':5,
        'total_fleet':1312,
        'route_defined_cohort_size':1200,
        'cohort_scheduled_departure_window':'[300,3600)',
        'primary_outcomes_all_runs':['fleet_completion_fraction','cohort_completion_fraction',
                                     'teleport_count','not_arrived_at_horizon',
                                     'cohort_restricted_scheduled_to_arrival_LOWER_BOUND_s'],
        'waiting_travel_timeloss_s_IF_ELIGIBLE':('Only if arrived 1312/1312, '
             'remaining 0, departed 1312/1312, 0 teleports, cohort arrived 1200/1200'),
        'arm_waiting_summary_gate':'Report arm-level mean waiting ONLY if all 25 runs of that arm eligible',
        'no_completed_only_ranking':True,
        'paired_2x2_waiting_interaction':'descriptive only in complete blocks; never replace full-grid failures',
        'analysis_unit':'5 heldout route seeds; training seeds are repeated models on each route; avoid pseudo-replication',
        'confidence_claims':'No unqualified statistical significance from 25 dependent cells or censored waiting',
        'failure_handling':'Do not delete, rerun with different settings, drop, or replace failed outcomes',
      },
      'expected_runs':specs,
      'test_route_xml_read_during_freeze':False,
      'external_test_outcomes_read_during_freeze':False,
    }


def verify():
    need(FROZEN.is_file() and HASH.is_file() and JOBS.is_file(),
         'Pre-test evaluation plan NOT FROZEN. First run --freeze after --dry-run')
    raw=FROZEN.read_bytes()
    recorded=HASH.read_text(encoding='utf-8').strip()
    need(re.fullmatch(r'[0-9a-f]{64}',recorded) is not None and
         hashlib.sha256(raw).hexdigest()==recorded,
         'Frozen evaluation plan SHA256 mismatch')
    plan=json.loads(raw)
    need(plan['status']=='FROZEN_EVALUATION_CODE_AND_METRICS_BEFORE_FIRST_730XX_ROUTE_READ',
         'Unexpected test status')
    fresh=construct(timestamp=plan['frozen_utc'])
    need(encoded(plan)==encoded(fresh),
         'Test freeze drift: source, model, closeout, manifest or protocol changed')
    with JOBS.open('r',encoding='utf-8',newline='') as f:
        recorded_cases=list(csv.DictReader(f))
    expected=[{k:str(v) for k,v in case.items()} for case in plan['expected_runs']]
    need(recorded_cases==expected, 'Frozen test jobs CSV does not match frozen plan')
    return plan,recorded


def self_test():
    j=[{'job_id':f'ppo_q_v2_seed{s}','variant':'PPO-Q','training_seed':s,'pressure_beta':0.0}
       for s in (11,22,33,44,55)]
    specs=cases({'jobs':j})
    need(len(specs)==25 and len(set(x['run_id'] for x in specs))==25,
         'Synthetic case generation mismatch')
    need(all(x['test_demand_seed'] in TEST_DEMANDS and
             x['training_seed'] in f24.SEEDS for x in specs),
         'Synthetic test seed misassigned')
    payload={'key':[1,2,3],'value':0.1}
    need(json.loads(encoded(payload))==payload,'Freeze serialization test failed')
    need(digest(Path(__file__))==hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'SHA256 function failed')
    # Prevent regression: the summary path belongs to the 5.26 closeout module,
    # not the 5.25 development runner.  Constants may be checked without IO.
    need(isinstance(closeout.SAVED_SUMMARY, Path) and
         closeout.SAVED_SUMMARY == dev.OUTPUT / 'development_summary_NO_SELECTION_v1.json',
         'Development summary path contract differs from 5.26')
    print('PASS: 5.25/5.26 development-summary import contract')
    print('PASS: frozen grid design 4x5x5 = 100, 5 test demands, SHA256 serialization')
    print('PASS: no source route XML, outcome, or SUMO access in --self-test')
    print('STEP 5.27 PRE-TEST FREEZE SELF-TEST COMPLETED')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    for option in ('self-test','dry-run','freeze','audit'):
        group.add_argument('--'+option,action='store_true')
    a=ap.parse_args()
    print('='*90)
    print('STEP 5.27 — V2 EXTERNAL TEST EVALUATION PRE-FREEZE (NO TEST RUNS)')
    print('='*90)
    if a.self_test:
        return self_test()
    if a.audit:
        _,sha=verify()
        print('PASS: test evaluation plan + 100 jobs + all 20 checkpoints + prior 5.26 closeout')
        print('PASS: all frozen source hashes and TEST manifest declarations unchanged')
        print('SHA256:',sha)
        print('READ-ONLY TEST FREEZE AUDIT COMPLETED; TEST XML/RESULTS NOT OPENED')
        return
    plan=construct(timestamp=datetime.now(timezone.utc).isoformat())
    print('PASS: 20 formal checkpoints, 40 development runs and 5.26 closeout')
    print('PASS: 100 unique 4x5x5 test cases, baseline/full-cohort gate precommitted')
    print('PASS: source/manifest/checkpoint SHA256 recorded; no test route XML opened')
    print('TEST 730xx ROUTES AND TEST OUTCOMES: UNOPENED')
    if a.dry_run:
        print('DRY RUN ONLY: NO FILES WRITTEN; TEST NOT FROZEN')
        return
    need(not any(p.exists() for p in (FROZEN,HASH,JOBS)),
         'One or more freeze artifacts exist; refusing overwrite')
    need(not (ROOT/'04_Experiments'/'multi_agent_design'/'v2_external_test_v1').exists(),
         'Potential external TEST output directory already exists BEFORE freeze; STOP and inspect')
    FROZEN.parent.mkdir(parents=True,exist_ok=True)
    FROZEN.write_bytes(encoded(plan))
    with HASH.open('x',encoding='utf-8') as f:
        f.write(digest(FROZEN)+'\n')
    with JOBS.open('x',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(plan['expected_runs'][0]));wr.writeheader()
        wr.writerows(plan['expected_runs'])
    verify()
    print('FROZEN: ',FROZEN)
    print('SHA256: ',digest(FROZEN))
    print('PLAN LOCKED BEFORE TEST — NO TEST SIMULATIONS STARTED')


if __name__=='__main__':
    main()
