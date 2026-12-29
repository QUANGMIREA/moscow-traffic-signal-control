"""Step 5.52: native benchmark, decision diagnostics and research audit."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import math
import random
from statistics import mean, median
import subprocess
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import psutil
import traci

import corrected_549_core as c
import corrected_549_engine as engine
import step_5_49_corrected_training as t49
import step_5_50_corrected_generalization as t50
import step_5_51_final_independent_validation as t51
from step_5_45_mp_decisions import Trace, TELEPORT_COLUMNS
from step_5_46_computational_cost import Timer, DIMS, quiet

STEP=52
OUT=c.step(STEP)
BASENCH3=('FT','MP','Q-learning-QN','DQN-QN','A','B','C','D')
BASENCH7=('S7-FT','S7-MP','S7-Q','S7-QN')
DIAG3=('MP','PPO-Q','PPO-QN','ABS-0.05','B','C','D')
DIAG7=('S7-MP','S7-Q','S7-QN')
QUERY={
    'lane':('getLastStepOccupancy','getLastStepHaltingNumber','getLastStepVehicleNumber','getLength'),
    'simulation':('getTime',),
}


class CorrectedTrace(Trace):
    policy=None

    def cycle(self,t,env,agents,obs,choose,native,case):
        from occupancy_corrected_v5 import occupancy_fraction

        probs,values=None,None
        if self.policy is not None:
            import torch
            batch=np.stack([obs[a] for a in agents])
            masks=np.stack([env.action_masks(a) for a in agents])
            device=self.policy.policy.device
            with torch.no_grad():
                tensor=torch.as_tensor(batch,device=device)
                probs=self.policy.policy.get_distribution(tensor,action_masks=masks).distribution.probs.cpu().numpy()
                values=self.policy.policy.predict_values(tensor).flatten().cpu().numpy()
        start=len(self.decisions)
        lane_begin=len(self.lanes)
        result=super().cycle(t,env,agents,obs,choose,native,case)
        entries={r['lane']:r for r in self.lanes[lane_begin:]}
        for i,row in enumerate(self.decisions[start:]):
            agent=row['agent']
            incoming=sorted({u for u,v in self.movement[agent]})
            lanes=self.outgoing[agent]
            row['incoming_halted']=sum(entries[l]['halted'] for l in incoming)
            row['outgoing_queue']=mean(entries[l]['halted']/self.cap[l] for l in lanes)
            row['downstream_occupancy_raw']=mean(entries[l]['occupancy']*100. for l in lanes)
            row['downstream_occupancy_corrected']=mean(occupancy_fraction(entries[l]['occupancy']*100.) for l in lanes)
            row['weighted_penalty_over_next5']=result[1][4][agent].get('weighted_penalty')
            row['ppo_probability_keep']=float(probs[i,0]) if probs is not None else None
            row['ppo_probability_switch']=float(probs[i,1]) if probs is not None else None
            row['ppo_value']=float(values[i]) if values is not None else None
        return result

    def save(self,smoke):
        # The legacy Trace stores raw Lane occupancy divided by 100. Restore
        # the fraction, then recompute means from each actual outgoing lane.
        from v2_downstream_core import load_movement_topology
        from occupancy_corrected_v5 import occupancy_fraction

        outgoing=load_movement_topology(c.core.legacy.MOVEMENTS) if self.tls==__import__(
            'multi_tls_parallel_env').TLS else {a:t['outgoing'] for a,t in c.core.topology().items()}
        by={}
        for row in self.lanes:
            c.need(0.<=row['occupancy']<1.,'Legacy intermediate clipping would obscure the raw fraction')
            raw=row['occupancy']*100.
            row['occupancy_raw_fraction']=raw
            row['occupancy']=occupancy_fraction(raw)
            by[row['second'],row['lane']]=row['occupancy']
        for d in self.decisions:
            d['downstream_occupancy']=mean(by[d['second'],l] for l in outgoing[d['agent']])
        return super().save(smoke)


class CorrectedTimer(Timer):
    """Split observation wall time with exclusive wrappers only during observation."""
    def before_reset(self,case,env,agents,target):
        super().before_reset(case,env,agents,target)
        self.active_query=False
        self.query_ns=0
        self.installed=[]
        original=self.original_observation
        for domain,methods in QUERY.items():
            obj=getattr(traci,domain)
            for name in methods:
                call=getattr(obj,name)
                def measured(*args,_call=call,**kwargs):
                    if not self.active_query:
                        return _call(*args,**kwargs)
                    t=time.perf_counter_ns()
                    try:
                        return _call(*args,**kwargs)
                    finally:
                        self.query_ns+=time.perf_counter_ns()-t
                setattr(obj,name,measured)
                self.installed.append((obj,name,call))
        def observation(agent):
            self.active_query=True
            try:
                return original(agent)
            finally:
                self.active_query=False
        self.original_observation=observation

    def setup(self,*args):
        super().setup(*args)
        self.initial_cpu=self.cpu()

    def cpu(self):
        observations={}
        for label,p in [('python',self.parent),('sumo',self.sumo)]:
            try:
                observations[label]=sum(p.cpu_times()[:2]) if p else None
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                observations[label]=None
        return observations

    def cycle(self,*args):
        self.query_ns=0
        count=len(self.rows)
        result=super().cycle(*args)
        if len(self.rows)>count:
            row=self.rows[-1]
            row['T1_observation_traci_ns']=self.query_ns
            row['T2_feature_and_query_overhead_ns']=row['query_observation_ns']-self.query_ns
            c.need(row['T2_feature_and_query_overhead_ns']>=0,'Observation timing subtraction drift')
        return result

    def capture_memory(self):
        super().capture_memory()
        final=self.cpu()
        self.cpu_s={k:final[k]-initial if final[k] is not None and initial is not None else None
                    for k,initial in self.initial_cpu.items()}

    def restore(self):
        for obj,name,call in self.installed:
            setattr(obj,name,call)
        super().restore()

    def save(self,smoke):
        data=super().save(smoke)
        fields=('T1_observation_traci_ns','T2_feature_and_query_overhead_ns',*DIMS)
        data['cpu_s']=self.cpu_s
        data['timing_fields']={}
        for name in fields:
            values=np.array([r[name]/1e6 for r in self.rows])
            data['timing_fields'][name]={'mean_ms':float(values.mean()),'sd_ms':float(values.std(ddof=1)),
                      'median_ms':float(np.median(values)),'p95_ms':float(np.quantile(values,.95)),
                      'p99_ms':float(np.quantile(values,.99)),'maximum_ms':float(values.max())}
        return data


def build_jobs(models,plan):
    routes={d:c.step(51)/'independent_routes'/f'corrected_final_{d}.rou.xml' for d in c.FINAL[:5]}
    dev={d:c.step(49)/'development_routes'/f'corrected_dev_{d}.rou.xml' for d in c.DEV[:5]}
    def cases(labels,scales,mode,repeats,split_routes):
        result=[]
        for label,d,x,rep in product(labels,split_routes,scales,repeats):
            n=7 if label.startswith('S7-') else 3
            method=label.removeprefix('S7-')
            s=0 if method in ('FT','MP') else 11
            m=models.get(f'{label}:{s}')
            case=c.candidate(method,m,d,x,split_routes[d],n)
            result.append({'action':mode,'case':case,'label':label,'replicate':rep})
        return result
    diagnostic=cases((*DIAG3,*DIAG7),tuple(plan['diagnostics']['scales']),'diagnostic',(0,),dev)
    benchmark=cases((*BASENCH3,*BASENCH7),tuple(plan['benchmark']['scales']),'benchmark',(1,2,3),routes)
    random.Random(2026121152).shuffle(benchmark)
    replay=[dict(j,action='eval') for j in benchmark if j['label'] in ('A','MP','S7-QN')
            and j['case']['demand']==c.FINAL[0] and j['case']['scale']==4 and j['replicate']==1]
    return diagnostic,benchmark,replay


def run(jobs,digest):
    unique={}
    alias=[]
    for j in jobs:
        case=j['case']
        identity=f"{j['action']}_{case['configuration_id']}_d{case['demand']}_x{case['scale']}_r{j['replicate']}_{case['configuration']['footprint']}TLS"
        unique.setdefault(identity,j)
        alias.append((identity,j['label']))
    results={}
    for i,(ident,j) in enumerate(unique.items()):
        dst=OUT/'runs'/ident
        if not dst.exists():
            if j['action']=='benchmark':
                quiet()
            case=j['case']
            c.progress(STEP,'RUNNING',j['action'],j['label'],case['seed'],case['demand'],case['scale'],i,len(unique))
            c.attempt(STEP,ident,{**j,'plan_sha':digest},dst)
            c.log(STEP,f'PASS {ident}')
        d=c.read(dst/'result.json')
        c.need(d['case']==j['case'] and d['plan_sha']==digest and d['tripinfo_sha']==c.sha(dst/'tripinfo.xml'),
               'Diagnostic/benchmark result drift')
        for filename,digest_file in d.get('trace_hashes',{}).items():
            c.need(c.sha(dst/filename)==digest_file,'Diagnostic trace drift')
        if j['action']=='benchmark':
            c.need(d['timed_cycles']==828,'Wrong timing window')
        if j['action']=='diagnostic':
            c.need(d['decision_rows']==840*j['case']['configuration']['footprint'] and
                   d['teleport_starts_traced']==d['teleports'],'Diagnostic telemetry incomplete')
        results[ident]=d
        c.progress(STEP,'RUNNING',j['action'],j['label'],j['case']['seed'],j['case']['demand'],
                   j['case']['scale'],i+1,len(unique))
    return [(ident,label,results[ident]) for ident,label in alias]


def diagnostics(data,summary):
    phase,lags,events,failures,states=[],[],[],[],[]
    for name,label,r in data:
        folder=OUT/'runs'/name
        dec=c.csv_read(folder/'decision_trace.csv.gz')
        option=[d for d in dec if d['optional']=='1']
        switched=[d for d in dec if d['action']=='1']
        holds=[float(d['green_elapsed_s']) for d in switched if d['green_elapsed_s']]
        def avg(values):
            return mean(values) if values else None
        phase.append({'case':name,'method':label,'footprint':r['case']['configuration']['footprint'],
                      'scale':r['case']['scale'],'decision_count':len(dec),'keep_fraction':1-len(switched)/len(dec),
                      'switch_fraction':len(switched)/len(dec),'green_mean_s':avg(holds),
                      'green_median_s':median(holds) if holds else None,'optional_decisions':len(option),
                      'same_state_disagreement_rate':avg([int(x['disagreement']) for x in option]),
                      'at_minimum_green':mean(x['green_elapsed_s'] in ('10','10.0') for x in dec),
                      'at_maximum_green':mean(x['green_elapsed_s'] in ('30','30.0') for x in dec),
                      'sampled_transition_fraction':mean(x['phase'] in ('1','3') for x in dec)})
        index={(d['agent'],int(d['second'])):d for d in dec}
        for action,t in product(('0','1'),(5,15,30)):
            pairs=[(d,index[d['agent'],int(d['second'])+t]) for d in option if d['action']==action
                   and (d['agent'],int(d['second'])+t) in index]
            lags.append({'case':name,'method':label,'action':action,'lag_s':t,'samples':len(pairs),
                         'pressure_gap_mean':avg([float(a['gap']) for a,b in pairs]),
                         'queue_change':avg([float(b['queue'])-float(a['queue']) for a,b in pairs]),
                         'occupancy_change':avg([float(b['downstream_occupancy'])-float(a['downstream_occupancy'])
                                                 for a,b in pairs]),
                         'network_arrivals_next_5_seconds':avg([int(a['after5_arrivals']) for a,b in pairs])})
        tr=c.csv_read(folder/'teleport_events.csv')
        events.extend({'case':name,'method':label,**x} for x in tr)
        failures.append({'case':name,'method':label,'unfinished':r['unfinished'],'not_inserted':r['uninserted'],
                         'teleports':r['teleports'],'jam_warnings':r['warn_jam'],'yield_warnings':r['warn_yield'],
                         'wrong_lane_warnings':r['warn_wrong_lane'],'raw_source':c.core.rel(folder)})
        hist=Counter(float(d['green_elapsed_s']) for d in switched if d['green_elapsed_s'])
        states.extend({'case':name,'method':label,'green_elapsed_s':k,'switches':v} for k,v in sorted(hist.items()))
    for name,rows in [('phase_behavior_summary',phase),('lagged_queue_occupancy',lags),
                      ('failure_cases',failures),('green_histogram',states)]:
        t49.csv(summary/f'{name}.csv',rows)
    p=summary/'teleport_events.csv'
    if not p.exists():
        c.csv_write(p,events,['case','method',*TELEPORT_COLUMNS])
    return phase,failures


def benchmark(data,summary,models):
    flat=[]
    for ident,label,r in data:
        case=r['case']
        model=models.get(f'{label}:{case["seed"]}')
        meta=c.read(c.checked_path(model['metadata'])) if model else {}
        for segment,values in r['timing_fields'].items():
            flat.append({'case':ident,'method':label,'footprint':case['configuration']['footprint'],
                         'demand':case['demand'],'scale':case['scale'],'segment':segment,'cycles':r['timed_cycles'],
                         'cpu_python_s':r['cpu_s']['python'],'cpu_sumo_s':r['cpu_s']['sumo'],
                         'ram_python_bytes':r['peak_rss_bytes'].get('python'),
                         'ram_sumo_bytes':r['peak_rss_bytes'].get('sumo'),
                         'model_bytes':c.checked_path(case['checkpoint']).stat().st_size if case['checkpoint'] else None,
                         'neural_parameters':meta.get('neural_parameters'),
                         'training_s':meta.get('wall_training_s'),**values})
    t49.csv(summary/'timing_runs.csv',flat)
    groups=defaultdict(list)
    for r in flat:
        groups[r['method'],r['scale'],r['segment']].append(r)
    data=[{'method':method,'scale':scale,'segment':segment,'runs':len(rows),
           'mean_ms':mean(r['mean_ms'] for r in rows),'median_run_p95_ms':median(r['p95_ms'] for r in rows),
           'maximum_ms':max(r['maximum_ms'] for r in rows)}
          for (method,scale,segment),rows in sorted(groups.items())]
    t49.csv(summary/'timing_summary.csv',data)
    return data


def reruns(rows):
    results=[]
    for ident,label,r in rows:
        case=r['case']
        base=f"{case['configuration_id']}_d{case['demand']}_x{case['scale']}_t{case['checkpoint']['transition'] if case['checkpoint'] else 0}_{case['configuration']['footprint']}TLS"
        previous=c.read(c.step(51)/'completed'/base/'result.json')
        delta={k:r[k]-previous[k] for k in ('lower_bound_s','arrived','teleports','unfinished')}
        results.append({'method':label,'current':ident,'archived':base,**delta,
                        'deterministic_match':all(abs(v)<1e-8 for v in delta.values())})
    t49.csv(OUT/'summary/independent_replays.csv',results)
    return results


def execute():
    c.require(51)
    models,_=t51.registry()
    manifest=c.step(51)/'FINAL_TEST_FROZEN_PLAN.json'
    final=c.read(manifest)
    a,b,r=build_jobs(models,final)
    comparisons=[]
    v4=c.core.BASE/'step_5_42/inputs/routes'
    for demand in (85001,85002):
        case=c.candidate('PPO-QN',models['A:11'],demand,4,v4/f'dev_{demand}.rou.xml')
        comparisons.append({'action':'eval','case':case,'label':'corrected-trained-occupancy','replicate':0})
    plan={'step':STEP,'final_plan_sha':c.sha(manifest),'diagnostic_cases':a,'benchmark_cases':b,
          'independent_replay_cases':r,'occupancy_impact_cases':comparisons,
          'benchmark_timing':'serial; 60 seconds simulated warm-up; split TraCI observation queries from construction; MP query inside action',
          'source_hashes':c.source_lock(STEP,__file__,Path(engine.__file__),manifest)}
    c.put(OUT/'plan.json',plan)
    c.validate_sources(plan)
    digest=c.sha(OUT/'plan.json')
    diagnostics_data=run(a,digest)
    benchmarks=run(b,digest)
    replay_data=run(r,digest)
    occupancy_data=run(comparisons,digest)
    summary=OUT/'summary'
    summary.mkdir(exist_ok=True)
    phase,fail=diagnostics(diagnostics_data,summary)
    timing=benchmark(benchmarks,summary,models)
    independent=reruns(replay_data)
    impact=[]
    prior=c.csv_read(c.pilot.V5/'pilot_results.csv')
    for name,label,result in occupancy_data:
        d=result['case']['demand']
        for old in [x for x in prior if x['method']=='PPO-QN' and x['footprint']=='3' and x['demand']==str(d)]:
            c.need(old['route_sha']==result['case']['route']['sha256'],'Occupancy comparison route drift')
            impact.append({'case':'5.47','demand':d,'seed':11,
                           'category':'legacy weights + '+('corrected observation, diagnostic only'
                                                            if old['corrected']=='True' else 'legacy observation'),
                           'T_LB_s':old['lower_bound_s'],'completion_pct':old['completion_pct'],
                           'teleports':old['teleports'],'queue':old['mean_normalized_queue'],
                           'max_raw_occupancy':old['raw_max']})
        impact.append({'case':name,'demand':d,'seed':11,'category':'corrected weights + corrected observation',
                       'T_LB_s':result['lower_bound_s'],'completion_pct':result['cohort_completion_pct'],
                       'teleports':result['teleports'],'queue':result['mean_normalized_queue'],
                       'max_raw_occupancy':result['raw_max']})
    t49.csv(summary/'occupancy_correction_comparison.csv',impact)
    from teacher_revision_552_report import publish
    publish(c,phase,fail,timing,independent,plan,digest)
    c.finish(STEP,{'status':'PASS_WITH_LIMITATIONS','diagnostic_unique':len({n for n,_,_ in diagnostics_data}),
                   'benchmark_unique':len({n for n,_,_ in benchmarks}),'independent_replays':len(independent),
                   'replay_all_match':all(r['deterministic_match'] for r in independent),'plan_sha':digest})
    from teacher_revision_552_report import archive
    archive(c)


def audit():
    return all(c.sha(c.ROOT/k)==v for k,v in c.require(STEP)['outputs'].items())
