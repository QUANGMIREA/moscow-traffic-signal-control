"""Step 5.46: serial native-controller latency and resource benchmark."""
from __future__ import annotations

from itertools import product
import os
from pathlib import Path
import platform
import random
from statistics import mean, median
import subprocess
import sys
import time

import numpy as np
import psutil
import traci

import teacher_revision_later as core
import step_5_34_rl_baselines as old

STEP = 46
OUT = core.folder(STEP)
WARMUP = 60
ORDER_SEED = 2026120846
DIMS = ('query_observation_ns','mask_ns','action_ns','apply_initial_ns','apply_followup_ns',
        'simulation_ns','other_ns','controller_total_ns','full_cycle_ns','controller_residual_ns')
METHODS = {3:('FT','MP',*old.METHODS,'A','D'), 7:('FT','MP','PPO-Q','PPO-QN')}
need, read, sha = core.need, core.read, core.sha


def grid_keys():
    cells = [(n,m,d,x,rep) for n,d,x,rep in product((3,7),core.FRESH,(4,5),range(1,4))
             for m in METHODS[n]]
    random.Random(ORDER_SEED).shuffle(cells)
    return cells


def cases():
    selected = core.require_summary(43).parent/'frozen_final_candidates.json'
    policies = {(r['arm'],r['seed']):r for r in read(selected)['all_arms']}
    archived,routes = core.common.fresh_routes()
    data = []
    for n,m,d,x,rep in grid_keys():
        seed = 0 if m in ('FT','MP') else 11
        if m in ('A','D'):
            reference = policies[m,seed]
            model = core.ROOT/reference['model']
            need(sha(model)==reference['sha256'],'Benchmark model drift')
        else:
            model = core.common.statistics.model_path({'footprint':n,'method':m,'seed':seed})
        data.append(core.case(m,seed,d,x,routes[d]['path'],model,n,rep,
                              'PPO-QN' if m in ('A','D') else m))
    return data,selected,archived


def quiet():
    own = {p.pid for p in psutil.Process().parents()} | {os.getpid()}
    running = []
    for proc in psutil.process_iter(('pid','name','cmdline')):
        info = proc.info
        name = (info['name'] or '').lower()
        command = ' '.join(info['cmdline'] or []).lower()
        competing = (name.startswith('sumo') and name.endswith('.exe')) or (
                     name.startswith('python') and
                     any(x in command for x in ('step_5_4','training-grid','teacher_revision_common.py --child')))
        if competing and info['pid'] not in own:
            running.append(f"{info['pid']} {name}")
    need(not running, f'Benchmark requires idle SUMO and research training processes: {running}')


class Timer:
    def __init__(self):
        self.rows = []
        self.prepared = False

    def before_reset(self,c,env,agents,target):
        self.run = core.key(c)
        self.directory = target
        self.description = c
        self.original_observation = env._observation
        self.original_control = env._control_one_second
        self.original_step = traci.simulationStep
        env._observation = lambda _: None
        self.active = False
        counter = time.perf_counter_ns

        def apply(agent,action):
            start = counter()
            result = self.original_control(agent,action)
            if self.active:
                elapsed = counter()-start
                if self.sim_count==0:
                    self.initial += elapsed
                else:
                    self.followup += elapsed
            return result

        def sim(*args,**kwargs):
            start = counter()
            if self.active and self.sim_count==0:
                self.first_sim_ns = start
            result = self.original_step(*args,**kwargs)
            if self.active:
                self.sim_ns += counter()-start
                self.sim_count += 1
            return result

        traci.simulationStep = sim
        env._control_one_second = apply
        self.prepared = True

    def setup(self,c,env,agents,target):
        self.parent = psutil.Process()
        self.sumo = next((p for p in self.parent.children(recursive=True) if p.name().lower().startswith('sumo')),None)
        self.memory = {}

    def cycle(self,t,env,agents,obs,choose,native,c):
        counter = time.perf_counter_ns
        start = counter()
        batch = None if native else np.stack([self.original_observation(a) for a in agents])
        after_obs = counter()
        mask = np.stack([env.action_masks(a) for a in agents])
        after_mask = counter()
        actions = np.asarray(choose(batch,mask,env,agents),int).reshape(-1)
        after_action = counter()
        need(actions.shape==(len(agents),) and mask[np.arange(len(agents)),actions].all(),'Timing mask violation')
        self.sim_ns = self.sim_count = self.initial = self.followup = 0
        self.active = True
        nxt = env.step(dict(zip(agents,map(int,actions))))
        end = counter()
        self.active = False
        obs_ns = 0 if native else after_obs-start
        mask_ns = after_mask-after_obs
        action_ns = after_action-after_mask
        full = end-start
        controller = self.first_sim_ns-start
        other = full-(obs_ns+mask_ns+action_ns+self.initial+self.followup+self.sim_ns)
        residual = controller-(obs_ns+mask_ns+action_ns+self.initial)
        need(self.sim_count==5 and other>=0 and residual>=0 and full>=controller,'Timing arithmetic drift')
        if t*5>=WARMUP:
            self.rows.append({'запуск':self.run,'секунда':t*5,
                              **dict(zip(DIMS,(obs_ns,mask_ns,action_ns,self.initial,self.followup,self.sim_ns,
                                             other,controller,full,residual),strict=True))})
        return actions,nxt,action_ns

    def restore(self):
        if self.prepared:
            traci.simulationStep = self.original_step

    def capture_memory(self):
        for label,proc in [('python',self.parent),('sumo',self.sumo)]:
            try:
                self.memory[label] = getattr(proc.memory_info(),'peak_wset',None) if proc else None
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                self.memory[label] = None

    def save(self,smoke):
        count = len(self.rows)
        need(count>0 and (smoke or count==828),'Unexpected measured cycle count')
        p = self.directory/'timing_cycles.csv.gz'
        core.csv_write(p,self.rows)
        metrics = {}
        for tag in DIMS:
            data = [r[tag]/1e6 for r in self.rows]
            q50,q95,q99 = np.quantile(data,[.5,.95,.99])
            metrics[tag] = {'среднее_мс':mean(data),'p50_мс':float(q50),'p95_мс':float(q95),
                            'p99_мс':float(q99),'максимум_мс':max(data)}
        return {'trace_hashes':{p.name:sha(p)},'timed_cycles':count,'timing':metrics,
                'peak_rss_bytes':self.memory,'native_controller':self.description['controller'] in ('FT','MP')}


def child(directory):
    cfg = read(directory/'config.json')
    quiet()
    timer = Timer()
    result = core.evaluate(cfg['case'],directory,cfg['plan_sha'],horizon=cfg.get('horizon',4200),recorder=timer)
    print(result,flush=True)


def self_test():
    data = grid_keys()
    need(len(data)==len(set(data))==300 and len(DIMS)==10 and WARMUP==60,'Timing grid failed')
    class BoundaryProbe:
        def action_masks(self, _agent):
            return np.array([True,False])

        def _observation(self, _agent):
            return np.ones(2)

        def _control_one_second(self, _agent, _action):
            return 'keep'

        def step(self, action):
            for _ in range(5):
                self._control_one_second('A2',action['A2'])
                traci.simulationStep()

    original = traci.simulationStep
    try:
        for native in (True,False):
            traci.simulationStep = lambda: None
            c = {'footprint':3,'method':'FT','seed':0,'demand':84001,'scale':4,'replicate':1}
            env = BoundaryProbe()
            timer = Timer()
            timer.before_reset(c,env,('A2',),None)
            timer.cycle(11,env,('A2',),None,lambda *_:[0],native,c)
            timer.cycle(12,env,('A2',),None,lambda *_:[0],native,c)
            need(len(timer.rows)==1,'Warm-up should produce no timing record')
            row = timer.rows[0]
            need(row['full_cycle_ns']==sum(row[k] for k in DIMS[:7]) and
                 row['controller_total_ns']==sum(row[k] for k in DIMS[:4])+row['controller_residual_ns'] and
                 (not native or row['query_observation_ns']==0),'Exclusive timing intervals do not reconcile')
            timer.restore()
    finally:
        traci.simulationStep = original
    print('PASS 5.46 serial timing grid',flush=True)


def environment():
    import importlib.metadata as md

    power = subprocess.run(['powercfg','/getactivescheme'],capture_output=True,encoding='oem',errors='replace')
    info = read(core.BASE/'environment.json')
    return {'machine':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),
            'physical_cores':psutil.cpu_count(logical=False),'ram_bytes':psutil.virtual_memory().total,
            'python':sys.executable,'python_version':sys.version,'sumo':info['sumo_version'],
            'sumo_executable':info['sumo_executable'],'package_versions':
                {k:md.version(k) for k in ('torch','numpy','psutil','traci','sb3-contrib')},
            'power_scheme':power.stdout.strip() if power.returncode==0 else None,'workers':1,'torch_threads':1,
            'timer':'perf_counter_ns','timer_resolution_s':time.get_clock_info('perf_counter').resolution,
            'warmup_sim_seconds':WARMUP,'order_seed':ORDER_SEED,
            'memory_method':'Windows peak working set sampled once at the end before SUMO closes; null when unavailable',
            'boundaries':{'query_observation_ns':'state reads plus feature assembly; no vector for native FT/MP',
              'apply_initial_ns':'first 1 s control routine across agents; includes its phase/time TraCI calls',
              'apply_followup_ns':'same routine before second through fifth SUMO steps',
              'simulation_ns':'sum of five non-overlapping SUMO step calls',
              'controller_total_ns':'cycle start to start of first SUMO step',
              'full_cycle_ns':'cycle start to return of env.step, including reward/traffic counters',
              'other_ns':'exclusive remainder of measured full cycle',
              'controller_residual_ns':'direct controller total minus observed controller segments'},
            'timing_scope':'serial simulation process only, independent training not running; no field latency'}


def freeze(data,selected,archive):
    env_file = OUT/'environment.json'
    if not env_file.exists():
        core.atomic(STEP,env_file,environment())
    refs = core.source_inputs(__file__,env_file,selected,core.require_summary(45),
                              *(core.ROOT/r['route'] for r in data),
                              *(core.ROOT/r['model'] for r in data if r['model']))
    return core.new_plan(STEP,{'step':STEP,'reused':[],'history_plan_sha':archive,'cases':data,'measure_order':ORDER_SEED,
                              'warmup_sim_seconds':WARMUP,'cases_expected':300,'inputs':core.hashes(refs)})


def cost_table(cases):
    output = []
    for n,m in product((3,7),('FT','MP','A','D','Q-learning-QN','DQN-QN','PPO-Q','PPO-QN')):
        r = next((x for x in cases if x['method']==m and x['footprint']==n),None)
        if r is None:
            continue
        model = core.ROOT/r['model'] if r['model'] else None
        data = {}
        if model:
            for name in ('metadata.json','training_metadata.json'):
                p = model.parent/name
                if p.is_file():
                    data = read(p)
                    break
        output.append({'метод':m,'агентов':n,'seed':r['seed'],'байтов_модель':model.stat().st_size if model else None,
                       'переходов':data.get('steps',data.get('agent_timesteps')),
                       'секунд_обучение':next((data[k] for k in ('training_seconds','elapsed_s','elapsed_seconds',
                                                             'wall_time_seconds') if k in data),None),
                       'источник':p.relative_to(core.ROOT).as_posix() if data else None,
                       'сопоставимость':'архивный журнал' if data else 'Н/П'})
    return output


def output(rows,dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    need(len(rows)==300 and sum(r['timed_cycles'] for r in rows)==248400,'Incomplete timing benchmark')
    import shutil
    shutil.copyfile(OUT/'environment.json',dest/'environment.json')
    cycles = (c for r in rows for c in core.csv_read(OUT/'completed'/core.key(r)/'timing_cycles.csv.gz'))
    core.csv_write(dest/'timing_cycles.csv.gz',cycles)
    flat = []
    for r in rows:
        identity = {k:r[k] for k in ('method','footprint','seed','demand','scale','replicate','timed_cycles')}
        for tag,stats in r['timing'].items():
            flat.append({**identity,'этап':tag,**stats,'пик_RAM_Python_байт':r['peak_rss_bytes'].get('python'),
                         'пик_RAM_SUMO_байт':r['peak_rss_bytes'].get('sumo')})
    core.csv_write(dest/'timing_runs.csv',flat)
    stats = []
    for n in (3,7):
        for m,x,tag in product(METHODS[n],(4,5),DIMS):
            subset = [r for r in flat if (r['method'],r['footprint'],r['scale'],r['этап'])==(m,n,x,tag)]
            need(len(subset)==15,'Incomplete timing group')
            stats.append({'метод':m,'агентов':n,'масштаб':x,'этап':tag,'запусков':15,'спросов':5,
                          'циклов':sum(r['timed_cycles'] for r in subset),
                          'среднее_средних_мс':mean(r['среднее_мс'] for r in subset),
                          'медиана_p50_мс':median(r['p50_мс'] for r in subset),
                          'медиана_p95_мс':median(r['p95_мс'] for r in subset),
                          'медиана_p99_мс':median(r['p99_мс'] for r in subset),
                          'максимум_мс':max(r['максимум_мс'] for r in subset),
                          'разброс_p95_между_спросами_мс':float(np.std([
                               mean(r['p95_мс'] for r in subset if r['demand']==d) for d in core.FRESH],ddof=1)),
                          'разброс_p95_повторов_мс':mean(float(np.std([
                               r['p95_мс'] for r in subset if r['demand']==d],ddof=1)) for d in core.FRESH)})
    core.csv_write(dest/'timing_summary.csv',stats)
    core.csv_write(dest/'training_cost_summary.csv',cost_table(rows))
    identifiers = [(n,m) for n in (3,7) for m in METHODS[n]]
    labels = [f'{m} ({n})' for n,m in identifiers]
    fig,ax = plt.subplots(figsize=(11,4))
    bottoms = np.zeros(len(labels))
    sections = ['Запрос/признаки','Маска','Решение','Начальное управление','Дальнейшее управление','SUMO','Прочее']
    for tag,label in zip(DIMS[:7],sections,strict=True):
        values = [next(r['среднее_средних_мс'] for r in stats
                       if (r['агентов'],r['метод'],r['масштаб'],r['этап'])==(n,m,4,tag))
                   for n,m in identifiers]
        ax.bar(labels,values,bottom=bottoms,label=label)
        bottoms += values
    ax.set_ylabel('Среднее время цикла, мс')
    ax.tick_params(axis='x',rotation=25)
    ax.legend(ncols=4)
    plots = [('timing_breakdown',fig)]
    fig,ax = plt.subplots(figsize=(11,4))
    for scale in (4,5):
        points = [next(r['медиана_p95_мс'] for r in stats
                       if (r['агентов'],r['метод'],r['масштаб'],r['этап'])==(n,m,scale,'controller_total_ns'))
                  for n,m in identifiers]
        ax.plot(labels,points,'o-',label=f'Масштаб {scale}')
    ax.set_ylabel('Медиана p95 контроллера, мс')
    ax.tick_params(axis='x',rotation=25)
    ax.legend()
    plots.append(('timing_p95',fig))
    for name,fig in plots:
        fig.tight_layout()
        for ext in ('svg','png'):
            fig.savefig(dest/f'{name}_RU.{ext}',dpi=300)
        plt.close(fig)
    return {'timed_runs':len(rows),'timed_cycles':248400,'repetitions_per_method_case':3}


def process(produce,publish):
    if produce:
        core.require_summary(45)
        quiet()
        data,selected,archive = cases()
        core.short_smoke(STEP,__file__,[next(c for c in data if c['method']==m and c['footprint']==n)
                                      for n,m in [(3,'FT'),(3,'D'),(7,'MP'),(7,'PPO-Q')]])
        plan,digest = freeze(data,selected,archive)
    else:
        plan,digest = core.check_plan(STEP)
    rows = list(core.run_grid(STEP,__file__,plan['cases'],digest,produce=produce))
    core.message(STEP,f'AUDIT {len(rows)}/300 timed runs')
    if publish and len(rows)==300:
        core.publish_summary(STEP,digest,lambda target:output(rows,target))


def execute():
    self_test()
    process(True,True)


def audit(publish=False):
    process(False,publish)


if __name__=='__main__':
    core.cli(STEP,__file__,child,self_test,execute,audit)
