"""Step 5.47 controlled Lane API probe and frozen-checkpoint development pilot."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from itertools import product
import math
from pathlib import Path
import shutil
import subprocess
import sys
from statistics import mean
import xml.etree.ElementTree as ET

import teacher_revision_later as core
import occupancy_corrected_v5 as fixed
import step_5_42_reward_optimization as reward
import teacher_revision_reward_selection as candidates
import teacher_revision_reward as original_reward
import step_5_34_rl_baselines as old

import numpy as np
import traci

OUT = core.BASE.parent / 'v5_occupancy_correction_v1'
need, read, write, sha = core.need, core.read, core.write, core.sha
TAG = 'legacy_checkpoint_diagnostic_only'


def controlled_probe():
    destination = OUT / 'calibration'
    destination.mkdir(exist_ok=True)
    lengths = (0,5,50,80,95)
    nodes, edges, routes = (ET.Element(tag) for tag in ('nodes','edges','routes'))
    for i, size in enumerate(lengths):
        a,b = f'a{i}',f'b{i}'
        ET.SubElement(nodes,'node',id=a,x='0',y=str(i*30))
        ET.SubElement(nodes,'node',id=b,x='100',y=str(i*30))
        ET.SubElement(edges,'edge',{'id':f'e{i}','from':a,'to':b,'numLanes':'1','speed':'10','length':'100'})
        if size:
            ET.SubElement(routes,'vType',id=f't{i}',length=str(size),minGap='0')
    for i,size in enumerate(lengths):
        if size:
            v = ET.SubElement(routes,'vehicle',id=f'v{i}',type=f't{i}',depart='0',
                              departPos=str(size+2),departSpeed='0')
            ET.SubElement(v,'route',edges=f'e{i}')
    for file,xml in [('nodes',nodes),('edges',edges),('probe',routes)]:
        path = destination / (file+'.xml')
        if not path.exists():
            ET.ElementTree(xml).write(path,encoding='utf-8')
    net = destination/'probe.net.xml'
    if not net.exists():
        subprocess.run(['netconvert','--node-files',str(destination/'nodes.xml'),'--edge-files',
                        str(destination/'edges.xml'),'-o',str(net)],check=True)
    rows = []
    traci.start(['sumo','-n',str(net),'-r',str(destination/'probe.xml'),'--no-step-log','true','--seed','2028'])
    try:
        version = traci.getVersion()
        need('1.28.0' in version[1],f'Unexpected SUMO version {version}')
        traci.simulationStep()
        for i,size in enumerate(lengths):
            lane = f'e{i}_0'
            ids = traci.lane.getLastStepVehicleIDs(lane)
            sizes = [traci.vehicle.getLength(v) for v in ids]
            fronts = [traci.vehicle.getLanePosition(v) for v in ids]
            length = traci.lane.getLength(lane)
            raw = traci.lane.getLastStepOccupancy(lane)
            n = traci.lane.getLastStepVehicleNumber(lane)
            need(n == len(ids) == int(bool(size)) and sizes == ([size] if size else [])
                 and all(v <= p <= length for v,p in zip(sizes,fronts)),f'Unexpected vehicle placement {lane}')
            expected = sum(sizes)/length
            need(abs(raw-expected)<1e-10,f'Lane API contradicts length ratio: {lane} {raw} {expected}')
            rows.append({'api':'traci.lane.getLastStepOccupancy','sumo_version':version[1],
                         'lane':lane,'lane_length_m':length,'vehicle_count':n,'vehicle_ids':';'.join(ids),
                         'vehicle_lengths_m':';'.join(map(str,sizes)),'vehicle_front_positions_m':';'.join(map(str,fronts)),
                         'raw_occupancy':raw,'physical_length_ratio':expected,'expected_if_percent':100*expected,
                         'corrected_blocked':fixed.occupancy_features([raw])[2],
                         'corrected_spillback':fixed.pressure_terms([0],[raw])[2],
                         'legacy_spillback':original_reward.pressure_terms([0],[raw])[2]})
    finally:
        traci.close()
    core.csv_write(OUT/'raw_occupancy_validation.csv',rows)
    return rows


def unit():
    data = []
    for value, blocked, spill in [(0,0,0),(.5,0,0),(.8,1,0),(.95,1,.15),(1.,1,.2)]:
        obs = fixed.occupancy_features([value])
        term = fixed.pressure_terms([.6,-.6],[value])
        np.testing.assert_allclose(obs,(value,value,blocked),rtol=0,atol=1e-12)
        np.testing.assert_allclose(term,(0,.6,spill),rtol=0,atol=1e-12)
        np.testing.assert_allclose(-(.1 * term[2]), -.1*spill,rtol=0,atol=1e-12)
        data.append({'occupancy':value,'mean':obs[0],'max':obs[1],'blocked':obs[2],
                     'spillback':term[2],'lambda_0_1_reward_delta':-.1*term[2]})
    assert fixed.occupancy_fraction(1.05) == 1.
    np.testing.assert_allclose(fixed.occupancy_features([0.,.5,.95]),(1.45/3,.95,1/3))
    for value in (float('nan'),float('inf'),-.01):
        try:
            fixed.occupancy_fraction(value)
        except ValueError:
            continue
        raise AssertionError('Accepted malformed lane occupancy')
    return data


def plan():
    p = OUT/'pilot_plan.json'
    if p.exists():
        v = read(p)
        for name,digest in v['input_hashes'].items():
            need(sha(core.ROOT/name)==digest,f'Pilot input drift {name}')
        return v
    combo = candidates.Candidate(**read(reward.OUT/'combo_frozen.json')['candidate'])
    variants = [('PPO-QN',candidates.SIGNED[0]),('PPO-ABS',next(c for c in candidates.ABS if c.beta==combo.beta)),
                ('PPO-SP',next(c for c in candidates.SP if c.spillback_weight==combo.spillback_weight)),
                ('PPO-ABS-SP',combo)]
    cases = []
    for (arm,c),d,corrected in product(variants,(85001,85002),(False,True)):
        path = reward.model_path(c,11)
        case = core.case(arm,11,d,4,reward.route_path(d),path,controller='PPO-QN')
        cases.append(dict(case, corrected=corrected,beta=c.beta,spillback_weight=c.spillback_weight,
                          absolute=c.family in ('ABS','ABS-SP'),horizon=4200))
    _, routes = core.common.fresh_routes()
    model = core.expanded.model_path('PPO-QN',11)
    for corrected in (False,True):
        case = core.case('PPO-QN',11,84001,4,routes[84001]['path'],model,7,controller='PPO-QN')
        cases.append(dict(case,corrected=corrected,beta=0.,spillback_weight=0.,absolute=False,horizon=600))
    refs = core.source_inputs(__file__,Path(fixed.__file__),Path(original_reward.__file__),
                              core.ROOT/'tests/v2_downstream_core.py',core.ROOT/'tests/v2_downstream_env.py',
                              core.ROOT/'tests/step_5_36_scalability.py',reward.OUT/'summary/reward_selection.json',
                              *(core.ROOT/c[k] for c in cases for k in ('route','model')))
    result = {'status':'FROZEN_BEFORE_PILOT','purpose':TAG,'cases':cases,'sumo_seed':2028,
              'threshold':fixed.THRESHOLD,'scale':4,'full_36d_cases':16,'short_40d_cases':2,
              'train_steps':0,'confirmatory_test_seeds_used':False,
              'scope_40d':'84001 already-seen historical route, replay only; T_LB reported only for 4200 seconds',
              'input_hashes':core.hashes(refs)}
    write(p,result)
    return result


class Telemetry:
    def __init__(self):
        self.rows = []
        self.samples = []
        self.model_values = []
        self.active_model_proxy = []
        self.raw_active_groups = []
        self.time = 0

    def observe(self,agent,lanes,raw,proxy):
        self.active_model_proxy.append(proxy)
        self.raw_active_groups.append(any(x>fixed.THRESHOLD for x in raw))
        for lane,value in zip(lanes,raw,strict=True):
            self.samples.append(value)
            self.rows.append({'second':self.time,'agent':agent,'lane':lane,'raw_fraction':value})

    def eval_env(self,c,directory):
        if c['footprint']==3:
            return fixed.MeasuredRewardEnv(corrected=c['corrected'],observer=self.observe,
                       beta=c['beta'],spillback_weight=c['spillback_weight'],absolute_pressure=c['absolute'],
                       route_file=core.ROOT/c['route'],tripinfo_output=directory/'tripinfo.xml',
                       episode_seconds=c['horizon'],decision_interval=5,demand_scale=4.,
                       min_green=10,max_green=30,include_neighbor_obs=True,enforce_action_masks=True),old.AGENTS
        env,agents = core.build_env(c,directory,c['horizon'])
        return fixed.install_40d(env,core.topology(),c['corrected']),agents


def pilot_child(directory,c):
    import torch

    torch.set_num_threads(1)
    choose,_ = core.build_policy(c)
    env,agents = Telemetry().eval_env(c,directory)
    stats = getattr(env,'observer',None)
    telemetry = stats.__self__ if stats is not None else Telemetry()
    start_obs = fixed.OBS36 if c['footprint']==3 else fixed.OBS40
    counts, queues = Counter(), []
    steps = c['horizon']//5
    diffs = []
    try:
        observations,_ = env.reset(seed=2028)
        for t in range(steps):
            batch = np.stack([observations[a] for a in agents])
            need(batch.shape==(len(agents),36 if c['footprint']==3 else 40),'Shape mismatch')
            telemetry.model_values.extend(batch[:,start_obs].tolist())
            if c['footprint']==7:
                for i,agent in enumerate(agents):
                    lanes = core.topology()[agent]['outgoing']
                    raw = [traci.lane.getLastStepOccupancy(lane) for lane in lanes]
                    telemetry.observe(agent,lanes,raw,0.)
                    v = fixed.occupancy_features(raw if c['corrected'] else [x/100. for x in raw])
                    np.testing.assert_allclose(batch[i,list(start_obs)],v,atol=1e-7)
            mask = np.stack([env.action_masks(a) for a in agents])
            actions = np.asarray(choose(batch,mask,env,agents),int).reshape(-1)
            need(actions.shape==(len(agents),) and mask[np.arange(len(agents)),actions].all(),'Illegal pilot action')
            telemetry.time = t*5
            observations,rewards,terms,truncs,info = env.step(dict(zip(agents,map(int,actions))))
            need(not any(terms.values()) and all(v==(t==steps-1) for v in truncs.values()),'Pilot horizon drift')
            counts.update(info[agents[0]]['traffic_counts'])
            queues.extend(info[a]['mean_queue_component'] for a in agents)
            if c['footprint']==3:
                for a in agents:
                    i = info[a]
                    want = -(i['mean_queue_component']+c['beta']*i['mean_pressure_component']
                             +c['spillback_weight']*i['mean_spillback_proxy'])
                    need(abs(want-rewards[a])<1e-9,'Reward arithmetic drift')
                    diffs.append(c['spillback_weight']*i['mean_spillback_proxy'])
        remaining = int(traci.simulation.getMinExpectedNumber())
    finally:
        env.close()
    trip = directory/'tripinfo.xml'
    counts = {k:counts[k] for k in ('arrived','departed','teleports')} | {'remaining':remaining}
    traffic = {'lower_bound_s':None,'cohort_completion_pct':None}
    route = core.route(str(core.ROOT/c['route']),4)
    if c['horizon']==4200:
        traffic = core.legacy.metrics(core.common.external.parse_tripinfo(trip),route,counts)
    samples = np.asarray(telemetry.samples)
    proxy = telemetry.active_model_proxy
    model_stats = np.asarray(telemetry.model_values)
    core.csv_write(directory/'raw_lane_occupancy.csv.gz',telemetry.rows)
    q = np.quantile(samples,[.5,.9,.95,.99,.999])
    row = {**c,**counts,'lower_bound_s':traffic['lower_bound_s'],'completion_pct':traffic['cohort_completion_pct'],
           'mean_normalized_queue':mean(queues),'raw_samples':int(samples.size),'raw_mean':float(samples.mean()),
           'raw_max':float(samples.max()),**{key:float(v) for key,v in zip(('p50','p90','p95','p99','p999'),q)},
           'raw_lane_fraction_ge_0_8':float((samples>=.8).mean()),
           'raw_lane_fraction_gt_0_8':float((samples>.8).mean()),
           'raw_agent_sample_fraction_gt_0_8':mean(telemetry.raw_active_groups),
           'observation_mean_occupancy':float(model_stats[:,0].mean()),
           'observation_max_occupancy':float(model_stats[:,1].max()),
           'observed_blocked_fraction':float(model_stats[:,2].mean()),
           'spillback_proxy_activation_rate':mean(v>0 for v in proxy) if c['footprint']==3 else None,
           'spillback_penalty_activation_rate':mean(v>0 for v in diffs) if c['footprint']==3 else None,
           'weighted_spillback_mean_per_decision':mean(diffs) if diffs else None,
           'weighted_spillback_max_per_decision':max(diffs) if diffs else None,
           'tripinfo_sha':sha(trip),'raw_trace_sha':sha(directory/'raw_lane_occupancy.csv.gz'),'diagnostic':TAG}
    write(directory/'result.json',row)


def run():
    OUT.mkdir(exist_ok=True)
    if not (OUT/'raw_occupancy_validation.csv').exists():
        controlled_probe()
    if not (OUT/'corrected_unit_tests.json').exists():
        write(OUT/'corrected_unit_tests.json',{'status':'PASS','cases':unit()})
    frozen = plan()
    rows = []
    for c in frozen['cases']:
        key = core.key(c)+('_corrected' if c['corrected'] else '_legacy')
        target = OUT/'pilot_cases'/key
        if not target.exists():
            stage = core.common.stage(OUT,key)
            cfg = stage/'config.json'
            write(cfg,c)
            print('RUN',key,flush=True)
            with (stage/'stdout.log').open('wb') as stdout,(stage/'stderr.log').open('wb') as stderr:
                cmd = [sys.executable,'-u',__file__,'--child',str(stage)]
                code = subprocess.call(cmd,cwd=core.ROOT,stdout=stdout,stderr=stderr)
            write(stage/'attempt.json',{'exit_code':code})
            need(code==0,f'Pilot failed, see {stage}')
            target.parent.mkdir(exist_ok=True)
            stage.rename(target)
        data = read(target/'result.json')
        need(all(data[k]==v for k,v in c.items()) and sha(target/'tripinfo.xml')==data['tripinfo_sha']
             and sha(target/'raw_lane_occupancy.csv.gz')==data['raw_trace_sha'],'Pilot output drift')
        rows.append(data)
        print('PASS',key,data['lower_bound_s'],data['raw_max'],flush=True)
    path=OUT/'pilot_results.csv'
    if not path.exists():
        core.csv_write(path,rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child',type=Path)
    args = parser.parse_args()
    if args.child:
        pilot_child(args.child,read(args.child/'config.json'))
    else:
        run()
