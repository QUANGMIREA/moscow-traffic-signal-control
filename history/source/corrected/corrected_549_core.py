"""Frozen corrected research infrastructure for stages 5.49–5.52."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import teacher_revision_later as core
import corrected_research_env_v6 as envs
import step_5_48_corrected_pilot as pilot
import v2_maskable_experiment as orig
import generate_demand_splits as gen

ROOT = core.ROOT
BASE = pilot.OUT.parent
SEEDS = (11,22,33,44,55)
DEV = tuple(range(86001,86011))
FINAL = tuple(range(96001,96021))
SCALES = (2,3,4,5,6)
need,sha,read,write,csv_write,csv_read = core.need,core.sha,core.read,core.write,core.csv_write,core.csv_read


class Blocked(RuntimeError):
    pass


def step(n):
    return BASE/f'step_5_{n}'


def put(path,data):
    if not path.exists():
        p=core.common.stage(path.parent,path.stem)/path.name
        write(p,data)
        p.rename(path)
    need(read(path)==data,f'Frozen output differs {path}')


def state(data):
    BASE.mkdir(parents=True,exist_ok=True)
    file=BASE/'pipeline_status.json'
    p=core.common.stage(BASE,'status')/'status.json'
    write(p,data)
    p.replace(file)


def log(n,m):
    text=f'{time.strftime("%Y-%m-%dT%H:%M:%S%z")} 5.{n} {m}'
    print(text,flush=True)
    with (BASE/'progress.log').open('a',encoding='utf-8') as f:
        print(text,file=f)


def require(n):
    path=step(n)/'FINAL_AUDIT.json'
    if not path.exists():
        raise Blocked(f'5.{n} has no FINAL_AUDIT.json')
    data=read(path)
    if data['status'] not in ('COMPLETE','PASS','PASS_WITH_LIMITATIONS'):
        raise Blocked(f'5.{n} audit status is {data["status"]}')
    return data


def verify48():
    audit=require(48)
    names=('FINAL_AUDIT.json','pilot_plan.json','pilot_summary.csv','all_runs.csv','threshold_calibration.csv',
           'threshold_selection.json','training_manifest.csv','training_reward_components.csv',
           'corrected_environment_audit.json','corrected_training_smoke.json','STEP_5_48_REPORT_RU.md',
           'STEP_5_48_REPORT_VI.md','STEP_5_49_PROPOSED_PLAN.json','manifest.sha256')
    parent=step(48)
    archive=parent/'Step_5_48_Corrected_Reward_Pilot.zip'
    if not archive.is_file():
        raise Blocked('5.48 archive publication pending')
    need(audit['models']==12 and audit['checkpoints']==72 and audit['evaluations']==360
         and audit['trained_corrected'] and not audit['final_test_accessed'],'Invalid 5.48 final audit')
    with ZipFile(archive) as z:
        need(z.testzip() is None,'5.48 ZIP CRC failed')
        for n in names:
            need(z.read(n)==(parent/n).read_bytes(),f'5.48 published file mismatch {n}')
    for line in (parent/'manifest.sha256').read_text(encoding='utf-8').splitlines():
        digest,name=line.split('  ',1)
        p=parent/name if (parent/name).is_file() else ROOT/name
        # A resume log can still be closing while the 5.48 archive publishes.
        if not name.startswith('resume_'):
            need(sha(p)==digest,f'5.48 manifest drift {name}')
    frozen=read(parent/'calibration_plan.json')
    for name,digest in frozen['input_hashes'].items():
        need(sha(ROOT/name)==digest,f'5.48 dependency drift {name}')
    rows=csv_read(parent/'all_runs.csv')
    need(len({(r['arm'],r['seed'],r['demand'],r['scale']) for r in rows})==360,'5.48 grid mismatch')
    return read(parent/'pilot_plan.json'),{str(n):sha(parent/n) for n in names}


def source_lock(n,source,*refs):
    duplicate=[Path(__file__),Path(source),Path(envs.__file__),Path(orig.__file__),Path(gen.__file__),
               Path(pilot.__file__),gen.SOURCE,*(r.path for r in orig.train_routes()),*refs]
    return core.hashes(core.source_inputs(source,*duplicate))


def validate_sources(data):
    for name,digest in data['source_hashes'].items():
        need(sha(ROOT/name)==digest,f'Source drift {name}')


def split_routes(folder,seeds,role):
    """Use one generated XML per seed, expanded by SUMO with a frozen scale."""
    manifest=folder/'route_manifest.json'
    if not folder.exists():
        occupied=[p for p in ROOT.glob('**/*.rou.xml')]
        for d in seeds:
            need(not any(str(d) in p.name for p in occupied),f'Seed already has route {d}')
        scratch=core.common.stage(folder.parent,role+'_routes')
        attrs,definitions,strata,n,_=gen.load_templates()
        need(n==328,'Template vehicle count changed')
        hashes={}
        for d in seeds:
            xml,_=gen.create_one(role,d,attrs,definitions,strata)
            name=f'{role}_{d}.rou.xml'
            path=scratch/name
            ET.ElementTree(xml).write(path,encoding='utf-8',xml_declaration=True)
            hashes[str(d)]={'file':name,'sha256':sha(path),'expansions':{str(x):328*x for x in SCALES}}
        put(scratch/'route_manifest.json',hashes)
        scratch.rename(folder)
    data=read(manifest)
    need(set(data)==set(map(str,seeds)),'Route seed grid drift')
    for r in data.values():
        for x in SCALES:
            route=core.route(str(folder/r['file']),x)
            need(route['sha256']==r['sha256'] and len(route['scheduled'])==328*x
                 and len(route['cohort'])==300*x,'Demand input drift')
    return {int(d):folder/v['file'] for d,v in data.items()}


def model_key(config,seed):
    digest=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:14]
    return f'{config["algorithm"]}_{config["footprint"]}TLS_{digest}_s{seed}'


def config(algorithm='PPO',reward=None,neighbor=True,footprint=3,distribution='nominal'):
    return {'algorithm':algorithm,'footprint':footprint,'neighbor':neighbor,'reward':reward or {},
            'distribution':distribution,'training_transitions':19200*footprint,'environment':'corrected_v6_step48'}


def attempt(n,name,data,target):
    stage=step(n)
    if target.exists():
        return target
    for _ in range(2):
        need(shutil.disk_usage(BASE).free>10*1024**3,'Insufficient disk space')
        p=core.common.stage(stage,name)
        write(p/'config.json',data)
        command=[sys.executable,'-u',str(ROOT/'tests/corrected_549_engine.py'),'--child',str(p)]
        begin=time.perf_counter()
        with (p/'stdout.log').open('wb') as stdout,(p/'stderr.log').open('wb') as stderr:
            rc=subprocess.call(command,cwd=ROOT,stdout=stdout,stderr=stderr)
        write(p/'attempt.json',{'exit_code':rc,'wall_seconds':time.perf_counter()-begin})
        if rc==0:
            target.parent.mkdir(exist_ok=True,parents=True)
            p.rename(target)
            return target
        need('FatalTraCIError' in (p/'stderr.log').read_text(encoding='utf-8',errors='replace'),
             f'Technical failure. See {p}')
    raise RuntimeError(f'Repeated TraCI failure {name}')


def artifact(path):
    if not path.is_file():
        raise Blocked(f'Missing expected artifact {path}')
    return {'path':core.rel(path),'sha256':sha(path)}


def checked_path(item):
    path=ROOT/item['path']
    need(sha(path)==item['sha256'],f'Artifact drift {path}')
    return path


def verify_model(m,expected=None):
    if expected is not None:
        need(m['configuration']==expected,'Canonical configuration mismatch')
    for v in m['checkpoints']:
        checked_path(v)
    checked_path(m['training_log'])
    checked_path(m['metadata'])
    need(m['checkpoints'][-1]['transition']==m['configuration']['training_transitions'],'Training budget drift')
    return m


def train_models(n,configurations,digest,reused=None):
    reused=reused or {}
    models={}
    todo={(a,s):model_key(c,s) for a,c in configurations.items() for s in SEEDS}
    total=len(set(todo.values()))
    for (a,s),ident in todo.items():
        if ident not in models:
            cfg=configurations[a]
            if ident in reused:
                models[ident]=verify_model(reused[ident],cfg)
                log(n,f'REUSE {a} seed={s} canonical={ident}')
            else:
                d=step(n)/'models'/ident
                if not d.exists():
                    log(n,f'TRAIN {a} seed={s} canonical={ident}')
                    progress(n,'RUNNING','training',a,s,None,None,len(models),total)
                cfg_row={'action':'train','configuration':cfg,'seed':s,'plan_sha':digest}
                attempt(n,ident,cfg_row,d)
                metadata=read(d/'model.json')
                need(all(metadata[k]==v for k,v in cfg_row.items()),'Training metadata drift')
                models[ident]=verify_model({
                    'configuration':cfg,'seed':s,'checkpoints':[
                      {**artifact(d/v['file']),'transition':v['transition']} for v in metadata['checkpoints']],
                    'training_log':artifact(d/'training.csv'),'metadata':artifact(d/'model.json'),
                    'origin':f'5.{n}'},cfg)
            progress(n,'RUNNING','training',a,s,None,None,len(models),total)
    return {f'{a}:{s}':models[key] for (a,s),key in todo.items()}


def progress(n,phase,operation,method,seed,demand,scale,finished,total):
    import psutil
    state({'current_step':f'5.{n}','status':phase,'operation':operation,'method':method,
           'training_seed':seed,'demand_seed':demand,'scale':scale,
           'completed':finished,'remaining':total-finished,
           'free_bytes':shutil.disk_usage(BASE).free,'available_ram':psutil.virtual_memory().available})


def candidate(method,model,demand,scale,route,footprint=3,mark=None):
    if model is None:
        config_id=method
        checkpoint=None
        seed=0
        cfg=config(algorithm=method,footprint=footprint)
    else:
        cfg=model['configuration']
        seed=model['seed']
        config_id=model_key(cfg,seed)
        checkpoint=next((x for x in model['checkpoints'] if x['transition']==mark),None) if mark is not None else model['checkpoints'][-1]
        need(checkpoint is not None,'Missing requested checkpoint')
    return {'configuration':cfg,'configuration_id':config_id,'demand':demand,'scale':scale,
            'route':artifact(route),'checkpoint':checkpoint,'seed':seed}


def evaluate_grid(n,digest,requests):
    """Deduplicate simulation cases while retaining every requested comparison label."""
    groups={}
    for label,c in requests:
        mark=c['checkpoint']['transition'] if c['checkpoint'] else 0
        key=f"{c['configuration_id']}_d{c['demand']}_x{c['scale']}_t{mark}_{c['configuration']['footprint']}TLS"
        groups.setdefault(key,(c,[]))[1].append(label)
    flat=[]
    for i,(ident,(c,labels)) in enumerate(groups.items()):
        p=step(n)/'completed'/ident
        cfg={'action':'eval','case':c,'plan_sha':digest}
        started=not p.exists()
        if started:
            progress(n,'RUNNING','evaluation',labels[0],c['seed'],c['demand'],c['scale'],i,len(groups))
            attempt(n,ident,cfg,p)
        r=read(p/'result.json')
        need(r['case']==c and r['plan_sha']==digest and r['tripinfo_sha']==sha(p/'tripinfo.xml'),
             'Evaluation artifact drift')
        if c['checkpoint']:
            checked_path(c['checkpoint'])
        route=core.route(str(checked_path(c['route'])),c['scale'])
        computed=core.legacy.metrics(core.common.external.parse_tripinfo(p/'tripinfo.xml'),route,r)
        need(all(r[k]==v for k,v in computed.items()),'Metric reproduction drift')
        row={k:v for k,v in r.items() if k!='case'}
        flat.extend({'method':a,'canonical_run':ident,'footprint':c['configuration']['footprint'],
                     'seed':c['seed'],'demand':c['demand'],'scale':c['scale'],
                     'checkpoint_transition':c['checkpoint']['transition'] if c['checkpoint'] else None,**row}
                    for a in dict.fromkeys(labels))
        if started:
            log(n,f'EVAL {ident}')
            progress(n,'RUNNING','evaluation',labels[0],c['seed'],c['demand'],c['scale'],i+1,len(groups))
    return flat,len(groups)


def finish(n,data):
    files=[p for p in step(n).glob('*.json') if p.name!='FINAL_AUDIT.json']
    files+=list((step(n)/'summary').glob('*'))
    outputs=core.hashes([p for p in files if p.is_file()])
    put(step(n)/'FINAL_AUDIT.json',{'status':'PASS',**data,'outputs':outputs})
    manifest=step(n)/'manifest.sha256'
    if not manifest.exists():
        manifest.write_text(''.join(f'{h}  {p}\n' for p,h in sorted(outputs.items())),encoding='utf-8')
    log(n,'PASS audit')
