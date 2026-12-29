"""Step 5.45: same-state Max-Pressure replay and post-hoc diagnostics."""
from __future__ import annotations

from collections import defaultdict, Counter
from itertools import product
from pathlib import Path
import math
from statistics import mean, median
import time

import numpy as np
import traci

import teacher_revision_later as core
from baseline_controllers import SignedPhasePressure
from multi_tls_parallel_env import TLS as TLS3

STEP = 45
OUT = core.folder(STEP)
SCALES = (4,5,6)
need, sha, read = core.need, core.sha, core.read
TELEPORT_COLUMNS = ['run','second','vehicle','event','duration_s','cause']


def cases():
    archived, routes = core.common.fresh_routes()
    footprints = (3,7)
    values = []
    for n, d, x in product(footprints,core.FRESH,SCALES):
        values.append(core.case('MP',0,d,x,routes[d]['path'],footprint=n))
        for seed in core.SEEDS:
            model = core.common.statistics.model_path({'footprint':n,'method':'PPO-QN','seed':seed})
            values.append(core.case('PPO-QN',seed,d,x,routes[d]['path'],model,n))
    need(len(values)==180, 'Incorrect diagnostic grid')
    return values, archived


class Trace:
    def __init__(self):
        self.decisions = []
        self.lanes = []
        self.teleports = []
        self.started = {}

    def before_reset(self,c,env,agents,target):
        self.run = core.key(c)
        self.target = target
        self.original_start = traci.start
        self.original_step = traci.simulationStep

        def start(command,*args,**kwargs):
            return self.original_start([*command,'--log',str(target/'sumo.log'),
                                        '--error-log',str(target/'sumo_warnings.log')],*args,**kwargs)

        def step(*args,**kwargs):
            result = self.original_step(*args,**kwargs)
            now = int(traci.simulation.getTime())
            for vehicle in traci.simulation.getStartingTeleportIDList():
                self.started[vehicle] = now
                self.teleports.append({'run':self.run,'second':now,'vehicle':vehicle,'event':'start',
                                       'duration_s':None,'cause':None})
            for vehicle in traci.simulation.getEndingTeleportIDList():
                before = self.started.pop(vehicle,None)
                self.teleports.append({'run':self.run,'second':now,'vehicle':vehicle,'event':'end',
                                       'duration_s':now-before if before is not None else None,'cause':None})
            return result
        traci.start = start
        traci.simulationStep = step

    def setup(self,c,env,agents,target):
        if c['footprint']==3:
            native = SignedPhasePressure(core.legacy.MOVEMENTS,hysteresis=.20)
            self.pairs = {a:{p:native.movements[a,p] for p in (0,2)} for a in agents}
            self.tls = TLS3
        else:
            top = core.topology()
            self.pairs = {a:{int(p):list(map(tuple,pairs)) for p,pairs in top[a]['phase_pairs'].items()}
                          for a in agents}
            self.tls = core.expanded.TLS
        self.movement = {a:set().union(*map(set,phases.values())) for a,phases in self.pairs.items()}
        self.outgoing = {a:sorted({v for _,v in movement}) for a,movement in self.movement.items()}
        self.controls = sorted({lane for movement in self.movement.values() for pair in movement for lane in pair})
        self.cap = {l:max(1.,traci.lane.getLength(l)/7.5) for l in self.controls}

    def cycle(self,t,env,agents,obs,choose,native,c):
        masks = np.stack([env.action_masks(a) for a in agents])
        batch = None if native else np.stack([obs[a] for a in agents])
        start = time.perf_counter_ns()
        actual = np.asarray(choose(batch,masks,env,agents),int).reshape(-1)
        elapsed = time.perf_counter_ns()-start
        need(actual.shape==(len(agents),) and masks[np.arange(len(agents)),actual].all(),'Illegal traced action')
        now = int(traci.simulation.getTime())
        measure = {}
        for lane in self.controls:
            n = traci.lane.getLastStepVehicleNumber(lane)
            h = traci.lane.getLastStepHaltingNumber(lane)
            occ = min(1.,max(0.,traci.lane.getLastStepOccupancy(lane)/100.))
            measure[lane] = n/self.cap[lane],occ
            self.lanes.append({'run':self.run,'second':now,'lane':lane,'edge':lane.rsplit('_',1)[0],
                               'vehicles':n,'halted':h,'occupancy':occ})
        first = len(self.decisions)
        for i,a in enumerate(agents):
            zone = env.tracker[a]
            phase = zone['phase']
            free = bool(masks[i].all())
            gap = None
            alternate = None
            current_score = alt_score = None
            if phase in (0,2):
                alternate = 2 if phase==0 else 0
                current_score,alt_score = (sum(measure[u][0]-measure[v][0] for u,v in self.pairs[a][p])
                                           for p in (phase,alternate))
                gap = alt_score-current_score
            cf = int(gap>.20) if free else int(not masks[i,0])
            if native:
                need(cf==actual[i],'Counterfactual formula differs from native MP')
            diffs = [measure[u][0]-measure[v][0] for u,v in sorted(self.movement[a])]
            self.decisions.append({'run':self.run,'second':now,'agent':a,'tls_id':self.tls[a],
                         'phase':phase,'green_elapsed_s':None if zone['green_since'] is None else now-zone['green_since'],
                         'mask_keep':int(masks[i,0]),'mask_switch':int(masks[i,1]),'action':int(actual[i]),
                         'alternative':alternate,'mp_current':current_score,'mp_alternative':alt_score,
                         'gap':gap,'mp_action_same_state':cf,'optional':int(free),
                         'disagreement':int(free and cf!=actual[i]),'queue':env._qnorm(a),
                         'P_signed':abs(mean(diffs)),'P_abs':mean(map(abs,diffs)),
                         'downstream_occupancy':mean(measure[l][1] for l in self.outgoing[a]),
                         'after5_arrivals':None,'outcome':None})
        nxt = env.step(dict(zip(agents,map(int,actual))))
        info = nxt[4]
        for i,a in enumerate(agents):
            self.decisions[first+i]['after5_arrivals'] = info[a]['traffic_counts']['arrived']
            self.decisions[first+i]['outcome'] = info[a]['outcomes'][0]
        return actual,nxt,elapsed

    def restore(self):
        traci.start = self.original_start
        traci.simulationStep = self.original_step

    def save(self,smoke):
        warns = self.target/'sumo_warnings.log'
        warnings = warns.read_text(encoding='utf-8',errors='replace') if warns.exists() else ''
        paths = ('decision_trace.csv.gz','lane_trace.csv.gz','teleport_events.csv')
        for row in self.teleports:
            if row['event']=='start':
                matching = [l.strip() for l in warnings.splitlines() if row['vehicle']+"'" in l
                            and 'Teleporting vehicle' in l and f"time={row['second']:.2f}" in l]
                row['cause'] = matching[0] if matching else None
        core.csv_write(self.target/paths[0],self.decisions)
        core.csv_write(self.target/paths[1],self.lanes)
        core.csv_write(self.target/paths[2],self.teleports,TELEPORT_COLUMNS)
        return {'trace_hashes':{name:sha(self.target/name) for name in paths},
                'decision_rows':len(self.decisions),'lanes_rows':len(self.lanes),
                'teleport_starts_traced':sum(r['event']=='start' for r in self.teleports),
                'warn_jam':warnings.lower().count('(jam)'),'warn_yield':warnings.lower().count('(yield)'),
                'warn_wrong_lane':warnings.lower().count('(wrong lane)')}


def child(directory):
    cfg = read(directory/'config.json')
    result = core.evaluate(cfg['case'],directory,cfg['plan_sha'],horizon=cfg.get('horizon',4200),recorder=Trace())
    if not result.get('smoke'):
        need(result['teleports']==result['teleport_starts_traced'],'Teleport trace incomplete')
    print(result,flush=True)


def self_test():
    data,_ = cases()
    need(len({core.key(r) for r in data})==180, 'Replay grid duplicates')
    print('PASS 5.45 diagnostic grid',flush=True)


def freeze(grid,history):
    refs = core.source_inputs(__file__,core.require_summary(44),
                             core.common.statistics.OUT/'inputs/plan.json',
                             *(core.ROOT/r['route'] for r in grid),
                             *(core.ROOT/r['model'] for r in grid if r['model']))
    return core.new_plan(STEP,{'step':STEP,'reused':[],'history_plan_sha':history,'cases':grid,
                               'diagnostic_only':True,'hysteresis':.20,'typical_case':'median rank T_LB per method and footprint; lexicographic ties',
                               'bins':{'gap':[-.2,.2,1.], 'downstream_occupancy':[.5,.8]},
                               'inputs':core.hashes(refs)})


def archived(row):
    if row['scale']!=4:
        return None,None
    c = {k:row[k] for k in ('method','seed','demand','footprint')}
    path = core.common.statistics.OUT/'evaluation'/core.expanded.cid(c)
    if not (path/'result.json').is_file():
        return None,None
    before = read(path/'result.json')
    need(before['route_sha']==row['route_sha'] and before['model_sha']==row['model_sha'],
         'Replay archive provenance mismatched')
    return sha(path/'result.json'),row[core.LB]-before[core.LB]


def append_aggregate(target,paths):
    columns = None
    def rows():
        for path in paths:
            yield from core.csv_read(path)
    core.csv_write(target,rows())


def output(rows,dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    traces = defaultdict(list)
    cases = []
    paired = []
    index = {(r['method'],r['seed'],r['demand'],r['scale'],r['footprint']):r for r in rows}
    trace_dirs = []
    for r in rows:
        directory = OUT/'completed'/core.key(r)
        trace_dirs.append(directory)
        decisions = core.csv_read(directory/'decision_trace.csv.gz')
        need(len(decisions)==840*r['footprint'] and r['teleport_starts_traced']==r['teleports'],
             'Incomplete replay')
        archive_sha,delta = archived(r)
        cases.append({'запуск':core.key(r),'метод':r['method'],'агентов':r['footprint'],'масштаб':r['scale'],
                      'спрос':r['demand'],'seed':r['seed'],'T_LB_с':r[core.LB],'завершение_проц':r['cohort_completion_pct'],
                      'телепортаций':r['teleports'],'предупреждений_затор':r['warn_jam'],
                      'предупреждений_уступание':r['warn_yield'],'предупреждений_полоса':r['warn_wrong_lane'],
                      'архив_sha':archive_sha,'архив_разность_с':delta,
                      'архив_совпадает':None if delta is None else abs(delta)<=1e-8,
                      'сырые_данные':core.rel(directory)})
        if r['method']=='PPO-QN':
            mp = index['MP',0,r['demand'],r['scale'],r['footprint']]
            paired.append({'запуск':core.key(r),'спрос':r['demand'],'агентов':r['footprint'],'масштаб':r['scale'],
                           'разность_T_LB_с':r[core.LB]-mp[core.LB],
                           'разность_завершения_пп':r['cohort_completion_pct']-mp['cohort_completion_pct'],
                           'разность_телепортаций':r['teleports']-mp['teleports']})
        traces[r['method'],r['footprint'],r['scale']].append((r,decisions))
    phase,disagreement,trajectory,holds = [],[],[],[]
    for (m,n,x), items in sorted(traces.items()):
        group = [d for _,ds in items for d in ds]
        opt = [d for d in group if d['optional']=='1']
        switched = [d for d in group if d['action']=='1']
        phase.append({'метод':m,'агентов':n,'масштаб':x,'решений':len(group),'свободных':len(opt),
                      'переключений':len(switched),'частота':len(switched)/len(group),
                      'принудительно':sum(d['outcome']=='forced_max_green' for d in group),
                      'медиана_удержания_с':median(float(d['green_elapsed_s']) for d in switched) if switched else None})
        buckets = defaultdict(list)
        for d in opt:
            gap,occ = float(d['gap']),float(d['downstream_occupancy'])
            a = int(np.searchsorted([-.2,.2,1.],gap,side='right'))
            b = int(np.searchsorted([.5,.8],occ,side='right'))
            buckets[a,b].append(d)
        for (a,b), entries in sorted(buckets.items()):
            disagreement.append({'метод':m,'агентов':n,'масштаб':x,'интервал_давления':a,
                                'интервал_занятости':b,'свободных':len(entries),
                                'несовпадений':sum(int(d['disagreement']) for d in entries),
                                'доля_несовпадений':mean(int(d['disagreement']) for d in entries),
                                'средняя_разность_оценок':mean(float(d['gap']) for d in entries)})
        for duration,count in sorted(Counter(float(d['green_elapsed_s']) for d in switched).items()):
            holds.append({'метод':m,'агентов':n,'масштаб':x,'удержание_с':duration,'переключений':count})
        oc = defaultdict(list)
        for _,ds in items:
            by = {(d['agent'],int(d['second'])):d for d in ds}
            for d in ds:
                if d['optional']!='1':
                    continue
                for horizon in (5,15,30):
                    f = by.get((d['agent'],int(d['second'])+horizon))
                    if f:
                        oc[d['action'],horizon].append((float(f['queue'])-float(d['queue']),
                                                        float(f['downstream_occupancy'])-float(d['downstream_occupancy'])))
        for (action,h),v in sorted(oc.items()):
            trajectory.append({'метод':m,'агентов':n,'масштаб':x,'действие':action,'горизонт_с':h,
                               'состояний':len(v),'изменение_очереди':mean(a for a,_ in v),
                               'изменение_занятости':mean(b for _,b in v)})
    for name,data in [('phase_behavior_summary',phase),('disagreement_summary',disagreement),
                      ('case_diagnostics',cases),('paired_replays',paired),('green_hold_histogram',holds),
                      ('lagged_queue_occupancy',trajectory)]:
        core.csv_write(dest/f'{name}.csv',data)
    for name in ('decision_trace.csv.gz','lane_trace.csv.gz'):
        append_aggregate(dest/name,[p/name for p in trace_dirs])
    core.csv_write(dest/'teleport_events.csv',(r for p in trace_dirs for r in core.csv_read(p/'teleport_events.csv')),
                   TELEPORT_COLUMNS)
    fig,ax = plt.subplots(figsize=(8,4))
    for m in ('PPO-QN','MP'):
        data = [d for d in disagreement if d['метод']==m]
        ax.scatter([d['средняя_разность_оценок'] for d in data],
                   [d['доля_несовпадений'] for d in data],s=15,label=m,alpha=.55)
    ax.axvline(.2,ls='--',color='gray')
    ax.set(xlabel='Разность оценок альтернативной и текущей фаз',
           ylabel='Доля несовпадений при допустимых двух действиях')
    ax.legend()
    plots = [('pressure_action',fig)]
    fig,ax = plt.subplots(figsize=(9,4))
    typical = []
    for m,n in product(('PPO-QN','MP'),(3,7)):
        items = [item for x in SCALES for item in traces[m,n,x]]
        items.sort(key=lambda i:(i[0][core.LB],core.key(i[0])))
        r,ds = items[(len(items)-1)//2]
        typical.append(core.key(r))
        by = defaultdict(list)
        for d in ds:
            by[int(d['second'])].append(float(d['queue']))
        ax.plot(sorted(by),[mean(by[t]) for t in sorted(by)],label=f'{m}, {n}')
    ax.set(xlabel='Время моделирования, с',ylabel='Средняя нормированная очередь')
    ax.legend(ncols=2)
    plots.append(('queue_trajectory',fig))
    for name,fig in plots:
        fig.tight_layout()
        for ext in ('svg','png'):
            fig.savefig(dest/f'{name}_RU.{ext}',dpi=300)
        plt.close(fig)
    delta = mean(r['разность_T_LB_с'] for r in paired)
    (dest/'MP_vs_PPO_analysis_RU.md').write_text(
        '# Диагностика решений Max-Pressure и PPO\n\n'
        f'Сопоставлены {len(rows)} воспроизведений и {len(paired)} пар PPO–MP. '
        f'Средняя парная разность T_LB в этом диагностическом наборе составила {delta:.3f} с. '
        'Для оценки согласованности действие MP вычислялось на том же состоянии, которое видел PPO, '
        'и только свободные состояния использовались в знаменателе. '
        'Это описание связи, интервенционное сравнение не проводилось. '
        'Поток пересечения линии остановки напрямую не измерялся; поле after5_arrivals описывает прибытия по всей сети. '
        'Соответствие архиву приведено в case_diagnostics.csv для номинального масштаба. '
        'Сценарии для траекторий выбраны по заранее зафиксированному правилу медианного ранга.\n\n'
        + '\n'.join(f'- {case}' for case in typical)+'\n',encoding='utf-8')
    return {'replays':len(rows),'paired_cases':len(paired),'typical_cases':typical,
            'historical_metric_mismatches':sum(r['архив_совпадает'] is False for r in cases)}


def process(produce,publish):
    if produce:
        core.require_summary(44)
        data,history = cases()
        smoke_cases = [next(c for c in data if c['method']==m and c['footprint']==n)
                       for m,n in product(('MP','PPO-QN'),(3,7))]
        core.short_smoke(STEP,__file__,smoke_cases)
        plan,digest = freeze(data,history)
    else:
        plan,digest = core.check_plan(STEP)
    rows = list(core.run_grid(STEP,__file__,plan['cases'],digest,produce=produce))
    core.message(STEP,f'AUDIT {len(rows)}/180 diagnostic replays')
    if publish and len(rows)==180:
        core.publish_summary(STEP,digest,lambda target:output(rows,target))


def execute():
    self_test()
    process(True,True)


def audit(publish=False):
    process(False,publish)


if __name__=='__main__':
    core.cli(STEP,__file__,child,self_test,execute,audit)
