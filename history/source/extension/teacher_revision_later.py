"""Shared immutable plans and resumable SUMO case execution for steps 5.43–5.46."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
import gzip
import math
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import time

import teacher_revision_common as common

ROOT, BASE, SEEDS, LB = common.ROOT, common.BASE, common.SEEDS, common.LB
read, write, sha, need, folder = common.read, common.write, common.sha, common.need, common.folder
legacy, expanded = common.sensitivity, common.scalability
DEMANDS = tuple(range(85001, 85011))
FRESH = tuple(range(84001, 84006))
SCALES = (2, 3, 4, 5, 6)
ADDITIONAL7 = expanded.OUT / 'expanded.add.xml'


def message(step, detail):
    print(f'5.{step} {detail}', flush=True)
    with (BASE / 'progress.log').open('a', encoding='utf-8') as file:
        print(time.strftime('%Y-%m-%dT%H:%M:%S%z'), f'5.{step}', detail, file=file)


def csv_read(path):
    opener = gzip.open if path.suffix == '.gz' else Path.open
    with opener(path, 'rt' if path.suffix == '.gz' else 'r', encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def csv_write(path, rows, columns=None):
    rows = iter(rows)
    first = next(rows, None)
    if first is None and columns is None:
        raise RuntimeError(f'No rows for {path}')
    opener = gzip.open if path.suffix == '.gz' else Path.open
    mode = 'xt' if path.suffix == '.gz' else 'x'
    with opener(path, mode, encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns or list(first))
        writer.writeheader()
        if first is not None:
            writer.writerow(first)
            writer.writerows(rows)


def atomic(step, path, data):
    temporary = common.stage(folder(step), path.stem) / path.name
    write(temporary, data)
    temporary.rename(path)


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def hashes(paths):
    return {rel(p): sha(p) for p in sorted(set(paths))}


def require_summary(step):
    path = folder(step) / 'summary/summary.json'
    need(path.is_file(), f'Complete and audit 5.{step} first')
    data = read(path)
    for name, digest in data.get('outputs', {}).items():
        need(sha(path.parent / name) == digest, f'Summary drift {name}')
    return path


def source_inputs(module, *extras):
    from multi_tls_parallel_env import NETWORK, ADDITIONAL, PRESSURE_MOVEMENT_CSV

    return [Path(module), Path(__file__), NETWORK, ADDITIONAL, PRESSURE_MOVEMENT_CSV,
            expanded.NET, ADDITIONAL7, *extras]


def check_plan(step):
    path = folder(step) / 'plan.json'
    plan = read(path)
    for name, digest in plan['inputs'].items():
        need(sha(ROOT / name) == digest, f'Frozen input drift {name}')
    return plan, sha(path)


def new_plan(step, plan):
    path = folder(step) / 'plan.json'
    if not path.exists():
        atomic(step, path, plan)
    return check_plan(step)


def execute_case(step, module, action, name, cfg, target=None):
    if target is not None and target.exists():
        return target
    for _ in range(2):
        need(shutil.disk_usage(BASE).free > 5 * 1024**3, 'Less than 5 GiB free before starting next case')
        scratch = common.stage(folder(step), name)
        write(scratch / 'config.json', {'action': action, **cfg})
        start = time.perf_counter()
        with (scratch / 'stdout.log').open('wb') as stdout, (scratch / 'stderr.log').open('wb') as stderr:
            code = subprocess.call([sys.executable, '-u', module, '--child', str(scratch)],
                                   cwd=ROOT, stdout=stdout, stderr=stderr)
        write(scratch / 'attempt.json', {'exit_code': code, 'wall_seconds': time.perf_counter() - start})
        if code == 0:
            if target is None:
                return scratch
            target.parent.mkdir(exist_ok=True, parents=True)
            scratch.rename(target)
            return target
        need('FatalTraCIError' in (scratch / 'stderr.log').read_text(errors='replace'),
             f'5.{step} failed, see {scratch}')
    raise RuntimeError(f'5.{step} repeated TraCI connection failure, see {scratch}')


@lru_cache(maxsize=1)
def topology():
    return expanded.topology()


@lru_cache(maxsize=None)
def route(path, scale):
    return legacy.expand(Path(path), scale)


def case(method, seed, demand, scale, path, policy=None, footprint=3, replicate=0, controller=None):
    r = route(str(path), scale)
    return {'method': method, 'controller': controller or method, 'seed': seed, 'demand': demand,
            'scale': scale, 'footprint': footprint, 'replicate': replicate,
            'route': rel(path), 'route_sha': r['sha256'],
            'model': rel(policy) if policy else None, 'model_sha': sha(policy) if policy else None}


def key(c):
    return f"{c['footprint']}TLS_{c['method']}_s{c['seed']}_d{c['demand']}_x{c['scale']}_rep{c['replicate']}"


def build_env(c, target, horizon=4200, native=False):
    import step_5_34_rl_baselines as old

    path = ROOT / c['route']
    trip = target / 'tripinfo.xml'
    n, method = c['footprint'], c['controller']
    if n == 7:
        env = expanded.make_env(path, trip, topology(), ADDITIONAL7, method != 'PPO-Q', horizon)
        agents = expanded.AGENTS
    else:
        env = old.env_make(path, horizon, trip)
        env.include_neighbor_obs = method != 'PPO-Q'
        agents = old.AGENTS
    env.demand_scale = float(c['scale'])
    if native:
        env._observation = lambda _: None
    return env, agents


def build_policy(c):
    import torch

    import step_5_34_rl_baselines as old
    from baseline_controllers import FixedTime, SignedPhasePressure

    torch.set_num_threads(1)
    method = c['controller']
    path = ROOT / c['model'] if c['model'] else None
    if path:
        need(sha(path) == c['model_sha'], 'Checkpoint changed before load')
    if method.startswith('PPO'):
        from sb3_contrib import MaskablePPO

        policy = MaskablePPO.load(str(path), device='cpu')
        need(policy.observation_space.shape == ((36 if c['footprint'] == 3 else 40),)
             and policy.action_space.n == 2, 'Checkpoint shape mismatch')
        return lambda obs, mask, env, agents: policy.predict(obs, action_masks=mask, deterministic=True)[0], None
    if method in old.METHODS:
        policy = old.make(method, c['seed'])
        policy.load(path)
        return lambda obs, mask, env, agents: old.choose(policy.predict(obs, mask), mask), None
    if method == 'FT':
        policy = FixedTime(10, 10)
        return lambda obs, mask, env, agents: [policy.action(env, a) for a in agents], None
    need(method == 'MP', f'Unknown controller {method}')
    if c['footprint'] == 7:
        capacities = {}
        return lambda obs, mask, env, agents: [expanded.mp_action(env, a, topology(), capacities)
                                               for a in agents], None
    policy = SignedPhasePressure(legacy.MOVEMENTS, hysteresis=.20)
    return lambda obs, mask, env, agents: [policy.action(env, a) for a in agents], policy.initialize


def evaluate(c, target, plan, *, horizon=4200, recorder=None):
    import numpy as np
    import traci

    r = route(str(ROOT / c['route']), c['scale'])
    need(r['sha256'] == c['route_sha'], 'Route hash drift')
    method = c['controller']
    native = method in ('FT', 'MP')
    choose, setup = build_policy(c)
    env, agents = build_env(c, target, horizon, native=native)
    counts, queues, timings = Counter(), [], []
    steps = horizon // 5
    started = time.perf_counter()
    try:
        if recorder:
            recorder.before_reset(c, env, agents, target)
        obs, _ = env.reset(seed=2028)
        if setup:
            setup(env)
        if recorder:
            recorder.setup(c, env, agents, target)
        for t in range(steps):
            if recorder:
                acts, nxt, elapsed = recorder.cycle(t, env, agents, obs, choose, native, c)
            else:
                masks = np.stack([env.action_masks(a) for a in agents])
                batch = None if native else np.stack([obs[a] for a in agents])
                before = time.perf_counter_ns()
                acts = np.asarray(choose(batch, masks, env, agents), dtype=int).reshape(-1)
                elapsed = time.perf_counter_ns() - before
                need(acts.shape == (len(agents),) and masks[np.arange(len(agents)), acts].all(), 'Mask violation')
                nxt = env.step(dict(zip(agents, map(int, acts))))
            obs, _, terms, truncs, info = nxt
            need(not any(terms.values()) and all(truncs[a] == (t == steps - 1) for a in agents),
                 'Evaluation horizon mismatch')
            need(all(info[a]['rejected_switches'] == 0 and 'forced_max_green' not in info[a]['outcomes'][1:]
                     for a in agents), 'Phase constraint violation')
            counts.update(info[agents[0]]['traffic_counts'])
            queues.extend(info[a]['mean_queue_component'] for a in agents)
            timings.append(elapsed)
            if t == 719:
                arrivals_3600 = counts['arrived']
        remaining = int(traci.simulation.getMinExpectedNumber())
        if recorder and hasattr(recorder, 'capture_memory'):
            recorder.capture_memory()
    finally:
        env.close()
        if recorder:
            recorder.restore()
    if horizon < 4200:
        if recorder:
            recorder.save(smoke=True)
        return {'smoke': True, 'ticks': steps, 'wall_seconds': time.perf_counter() - started}
    counts = {k: counts[k] for k in ('departed', 'arrived', 'teleports')} | {'remaining': remaining}
    trip = target / 'tripinfo.xml'
    result = {**c, **counts, **legacy.metrics(common.external.parse_tripinfo(trip), r, counts),
              'tripinfo_sha': sha(trip), 'plan_sha': plan, 'arrived_3600': arrivals_3600,
              'mean_normalized_queue': mean(queues), 'decision_ms_per_tick': mean(timings) / 1e6,
              'wall_seconds': time.perf_counter() - started}
    if recorder:
        result.update(recorder.save(smoke=False))
    write(target / 'result.json', result)
    return result


def verified_case(directory, c, digest):
    data = read(directory / 'result.json')
    trip = directory / 'tripinfo.xml'
    need(all(data[k] == v for k, v in c.items()) and data['plan_sha'] == digest
         and sha(trip) == data['tripinfo_sha'], f'Evaluation provenance drift {directory}')
    r = route(str(ROOT / c['route']), c['scale'])
    for k, v in legacy.metrics(common.external.parse_tripinfo(trip), r, data).items():
        need(math.isclose(v, data[k], rel_tol=0, abs_tol=1e-8) if isinstance(v, float)
             else v == data[k], f'Case metric drift {directory}: {k}')
    need(all(math.isfinite(data[k]) for k in ('mean_normalized_queue', 'decision_ms_per_tick'))
         and 0 <= data['arrived_3600'] <= data['arrived'], f'Queue or timing invalid {directory}')
    for name, check in data.get('trace_hashes', {}).items():
        need(sha(directory / name) == check, f'Trace drift {directory}/{name}')
    return data


def run_grid(step, module, cases, digest, *, produce=True):
    need(len({key(c) for c in cases}) == len(cases), 'Duplicate case IDs')
    for c in cases:
        name = key(c)
        dest = folder(step) / 'completed' / name
        if not dest.exists():
            if not produce:
                continue
            execute_case(step, module, 'eval', name, {'case': c, 'plan_sha': digest}, dest)
            message(step, f'completed {name}')
        yield verified_case(dest, c, digest)


def short_smoke(step, module, cases, *, horizon=100):
    path = folder(step) / 'smoke.json'
    if not path.exists():
        attempts = []
        for c in cases:
            stage = execute_case(step, module, 'eval', f'smoke_{key(c)}',
                                 {'case': c, 'plan_sha': None, 'horizon': horizon})
            attempts.append(rel(stage))
        atomic(step, path, {'excluded': True, 'horizon': horizon, 'attempts': attempts})


def publish_summary(step, digest, outputs):
    path = folder(step) / 'summary'
    if path.exists():
        saved = read(path / 'summary.json')
        need(saved['plan_sha'] == digest, 'Summary plan drift')
        for file, fingerprint in saved['outputs'].items():
            need(sha(path / file) == fingerprint, f'Summary output drift {file}')
        return
    scratch = common.stage(folder(step), 'summary')
    metadata = outputs(scratch)
    write(scratch / 'summary.json', {'status': 'COMPLETE', 'plan_sha': digest, **metadata,
                                  'outputs': {p.name: sha(p) for p in scratch.iterdir() if p.is_file()}})
    scratch.rename(path)


def cli(step, module, child, self_test, execute, audit):
    parser = argparse.ArgumentParser(description=f'Teacher revision step 5.{step}')
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--child', type=Path)
    for op in ('self-test', 'run-all', 'audit', 'summary'):
        actions.add_argument('--' + op, dest='action', action='store_const', const=op)
    args = parser.parse_args()
    if args.child:
        child(args.child)
    elif args.action == 'self-test':
        self_test()
    elif args.action == 'run-all':
        from run_revision_539_546 import main

        sys.argv[1:] = ['--step', f'5.{step}']
        main()
    else:
        audit(publish=args.action == 'summary')
