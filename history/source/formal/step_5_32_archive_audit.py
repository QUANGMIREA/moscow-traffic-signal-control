"""Read-only offline audit of frozen V2 artifacts. No simulator or model loading.
Run from project root: python tests/step_5_32_archive_audit.py --out 06_Reproducibility/audit_local
Requires original frozen scripts in tests/. Refuses to overwrite report directory.
"""
import argparse, csv, hashlib, json, sys, zipfile
from pathlib import Path
from collections import Counter
from statistics import mean
import v2_external_test_grid as ext
import v2_formal_train_grid as train
import v2_formal_development_grid as dev
import v2_development_closeout as closeout
import step_5_31_baselines as base
from build_policy_independent_cohorts import load_demand_manifest, expand_route
ROOT=Path(__file__).resolve().parents[1]
PREF=base.PREF

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def check(p,expected):
    need(p.is_file() and sha(p)==expected, f'SHA mismatch: {p}')
def plan(name):
    p=PREF/(name+'.json'); h=(PREF/(name+'.sha256')).read_text().strip();check(p,h);return read(p),h
def coverage(path, ids, suffix):
    need({p.stem for p in path.glob('*'+suffix)}==set(ids),f'Unexpected/missing files in {path}')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True); a=ap.parse_args();out=Path(a.out).resolve();need(not out.exists(),'Output already exists; choose a new folder')
    tp,th=plan('v2_formal_training_plan_FROZEN_v1'); ep,eh=plan('v2_external_test_plan_FROZEN_v1'); bp,bh=plan('baseline_supplementary_POSTTEST_PRECOMMIT_v1')
    ti=tp['inputs_integrity']; e=ep['provenance']; b=bp['provenance'];
    need(e['frozen_training_plan_sha256']==th,'Training plan linkage')
    source={}
    for group in (ti['source_sha256'],e['dependency_source_sha256'],b['source_sha256']):
        for name,h in group.items(): check(ROOT/'tests'/name,h);source[name]=h
    check(PREF/'v2_integrity_preflight_NOT_FROZEN_v1.json',ti['pre_freeze_snapshot_sha256'])
    for h in (ti['demand_manifest_sha256'],e['frozen_manifest_sha256'],b['demand_manifest_sha256']):check(base.MANIFEST,h)
    for h in (ti['movement_topology']['sha256'],b['movement_topology_sha256']):check(base.MOVEMENTS,h)
    check(base.SELECTED,b['historical_selection_sha256'])
    check(closeout.SAVED_SUMMARY,e['v2_development_summary_sha256']);check(closeout.REPORT_DIR/'v2_development_closeout_NO_SELECTION.json',e['v2_development_closeout_sha256'])
    manifests=load_demand_manifest(base.MANIFEST); route_hash={}
    for (split,seed),r in manifests.items():
        p=ROOT/r['route_file'];check(p,r['sha256']);route_hash[seed]=r['sha256'];_,info=expand_route(p,split,seed);need(info['cohort_count']==1200,'Cohort size')
    need(len(set(route_hash.values()))==16,'Duplicate route content')
    for seed,r in ti['train_and_internal_dev_demands_sha256'].items(): need(route_hash[int(seed)]==r['sha256'],'Frozen train/development route drift')
    for r in b['declared_test_routes_NOT_OPENED']:need(route_hash[r['seed']]==r['manifest_sha256'],'Baseline route drift')
    jobs=tp['jobs']; models=e['model_checkpoint_sha256'];need(len(jobs)==20 and len(models)==20 and set(models)=={j['job_id'] for j in jobs},'Model grid')
    model_rows=[]
    for j in jobs:
        m=train.verify_trained_one(j,th);need(m is not None,'Missing model');need(m['checkpoint_sha256']==models[j['job_id']],'Heldout model linkage')
        for r in m['route_events']:need(route_hash[r['demand_seed']]==r['route_sha256'],'Training event hash')
        model_rows.append({'job_id':j['job_id'],'checkpoint_sha256':m['checkpoint_sha256'],'agent_timesteps':m['agent_timesteps'],'route_events':len(m['route_events']),'status':'PASS'})
    print('PASS: 20 models; 16 routes; frozen source hashes',flush=True)
    dr=dev.verify_routes(tp); specs=dev.specs_from_jobs(jobs); coverage(dev.RUNS,[s['run_id'] for s in specs],'.json');coverage(dev.TRIPS,[s['run_id'] for s in specs],'.xml')
    drows=[dev.inspect_existing(s,dr[s['development_demand_seed']],models[s['job_id']],th) for s in specs];need(all(drows),'Missing dev runs'); closeout.compare_json_structure(dev.summarize(drows,th),read(closeout.SAVED_SUMMARY))
    print('PASS: 40 development tripinfo/JSON pairs and summary',flush=True)
    er=ext.verified_test_routes(ep); cases=ep['expected_runs'];need(len(cases)==100,'Heldout count');coverage(ext.RUNS,[s['run_id'] for s in cases],'.json');coverage(ext.TRIPS,[s['run_id'] for s in cases],'.xml')
    rows=[ext.inspect(s,er[s['test_demand_seed']],models[s['job_id']],eh) for s in cases];need(all(rows),'Missing external runs'); es=ext.summarize(rows,eh);closeout.compare_json_structure(es,read(ext.REPORT))
    print('PASS: 100 held-out tripinfo/JSON pairs and summary',flush=True)
    cases=bp['jobs'];need(len(cases)==10,'Baseline count');coverage(base.RUNS,[s['run_id'] for s in cases],'.json');coverage(base.TRIPS,[s['run_id'] for s in cases],'.xml')
    br=[base.inspect(s,er[s['test_demand_seed']],bh,ext) for s in cases];need(all(br),'Missing baselines'); bs=base.aggregate(br,{(r['variant'],r['training_seed'],r['test_demand_seed']):r for r in rows},eh);closeout.compare_json_structure(bs,read(base.SUMMARY))
    print('PASS: 10 baseline tripinfo/JSON pairs and summary',flush=True)
    out.mkdir(parents=True,exist_ok=False)
    def writecsv(name,rr):
        with (out/name).open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    writecsv('checkpoint_audit.csv',model_rows)
    writecsv('run_audit.csv',[{'group':g,'run_id':r['run_id'],'eligible':r['waiting_ranking_eligible'],'teleports':r['teleports'],'arrived':r['arrived'],'unfinished':r['all_demand_unfinished'],'route_sha256':r['route_sha256'],'tripinfo_sha256':r['tripinfo_sha256'],'status':'PASS'} for g,rs in [('development',drows),('heldout',rows),('baseline',br)] for r in rs])
    # Snapshot of project files, not a historical precommit. No environments or caches.
    files=[]
    for folder in ('03_SUMO_Network','04_Experiments','05_Research_Figures','tests'):
        for p in sorted((ROOT/folder).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':files.append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
    writecsv('project_manifest_sha256.csv',files)
    report={'status':'PASS_OFFLINE_ONLY','models':len(model_rows),'demand_routes':len(manifests),'frozen_unique_source_files':len(source),'development_runs':len(drows),'development_eligible':sum(r['waiting_ranking_eligible'] for r in drows),'heldout_runs':len(rows),'heldout_eligible':sum(r['waiting_ranking_eligible'] for r in rows),'heldout_all_four_eligible_blocks':es['eligible_all_arms_blocks'],'baseline_runs':len(br),'baseline_eligible':sum(r['waiting_ranking_eligible'] for r in br),'manifest_files':len(files),'frozen_training_plan_sha256':th,'frozen_external_plan_sha256':eh,'baseline_precommit_sha256':bh,'historical_runtime':ti['runtime_original_preflight'],'limitations':['Offline: no model deserialization, inference, training or SUMO rerun.','Runtime counters (including teleports) are checked for consistency, not independently regenerated from simulation.','Manifest is current snapshot, not historical proof of all inputs.','Literature/indexing not audited.']}
    (out/'audit_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
