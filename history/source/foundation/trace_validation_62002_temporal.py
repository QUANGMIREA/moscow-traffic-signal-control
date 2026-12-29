r"""STEP 5.20n: retrospective temporal SUMO replay of one matched QP/QPN pair.

This is a NEW, explicitly POST-HOC VALIDATION diagnostic. It neither changes
nor re-ranks the frozen v1 beta selection. It never reads held-out test routes.

Install in PROJECT_ROOT/tests alongside step 5.20j and 5.20k scripts:
 .\.venv\Scripts\python.exe tests\trace_validation_62002_temporal.py --self-test
 .\.venv\Scripts\python.exe tests\trace_validation_62002_temporal.py --dry-run
 .\.venv\Scripts\python.exe tests\trace_validation_62002_temporal.py --run-pair

Default matched pair: beta=0.03, training seed=11, validation demand=62002.
Replay uses the original 4200 s/5 s decision, SUMO seed 2028, 32D observation,
exact saved checkpoints and the original deterministic action masks. Compares
full completed vehicle IDs and 6 TripInfo time fields with frozen original.

5-second snapshots contain ONLY (a) A2/A3/A4 incoming lanes and (b) eight
predeclared edges highlighted by the route-association diagnostic. These are
ACTUALLY OBSERVED lane states but not exhaustive network telemetry and cannot
alone prove causation. Occupancy is SUMO's last-step lane occupancy in percent.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / '04_Experiments' / 'multi_agent_design'
FROZEN = BASE / 'beta_probe_validation_v1'
TRAIN = BASE / 'beta_probe_train_v1'
OUTROOT = BASE / 'formal_preflight' / 'beta_temporal_replay_v1'
AGENTS = ('A2', 'A3', 'A4')
DEMAND_SEED = 62002
SUMO_SEED = 2028
HORIZON = 4200
TICK = 5
FLEET = 1312
COHORT = 1200
FOCUS_EDGES = (
    '426769023', '426769025', '1052523128#0', '201451452#0',
    '101925153', '1409118624#0', '1409118626#0', '1409118685',
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def jobid(variant, beta, seed):
    return f'{variant.lower().replace("-", "_")}_beta{beta:.2f}_seed{seed}'


def runid(variant, beta, seed):
    return f'{jobid(variant, beta, seed)}_validation{DEMAND_SEED}'


def departure_window(t):
    require(0 < t <= HORIZON and t % TICK == 0, f'Unexpected time {t}')
    return min((int(t) - 1) // 300 * 300, 3900)


def select_specs(rows, beta, seed):
    require(beta in (0.03, 0.10, 0.30) and seed in (11, 22, 33),
            'Pair is outside frozen 18-job beta grid')
    chosen = {}
    for variant in ('PPO-QP', 'PPO-QPN'):
        rid = runid(variant, beta, seed)
        matched = [r for r in rows if r['run_id'] == rid]
        require(len(matched) == 1, f'Frozen validation result missing: {rid}')
        chosen[variant] = matched[0]
    return chosen


def compare_tripinfo(frozen, replay, *, tolerance=0.035):
    """Do not accept observations unless SUMO replay reproduces original trips."""
    require(set(frozen) == set(replay),
            f'Completed vehicle ID sets differ: frozen={len(frozen)} replay={len(replay)}')
    max_delta = 0.0
    for vid in frozen:
        for key in ('arrival_s', 'duration_s', 'waiting_s', 'time_loss_s',
                    'depart_s', 'depart_delay_s'):
            diff = abs(frozen[vid][key] - replay[vid][key])
            require(math.isfinite(diff) and diff <= tolerance,
                    f'Non-reproducible TripInfo: {vid} {key}: '
                    f'frozen={frozen[vid][key]} replay={replay[vid][key]} diff={diff}')
            max_delta = max(max_delta, diff)
    return max_delta


def summary_rows(raw):
    """Pure consolidation over time-bin/edge; NO waiting-time ranking."""
    bins = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    for r in raw:
        k = (r['variant'], int(r['window_start_s']), r['edge_id'])
        z = bins[k]
        z[0] += float(r['halting_vehicles'])
        z[1] += float(r['lane_occupancy_mean_pct'])
        z[2] += float(r['vehicles'])
        z[3] += 1
    byedge = []
    for (variant, start, edge), (h, occ, veh, n) in sorted(bins.items()):
        require(n == 60, f'Missing five-second samples for {variant} {start} {edge}: {n}')
        byedge.append({'variant': variant, 'window_start_s': start,
                       'window_end_s': start + 300, 'edge_id': edge,
                       'samples': n, 'mean_halting_vehicles': round(h / n, 5),
                       'mean_lane_occupancy_pct_UNWEIGHTED': round(occ / n, 5),
                       'mean_vehicles': round(veh / n, 5)})
    return byedge


def self_test():
    require(jobid('PPO-QPN', .03, 11) == 'ppo_qpn_beta0.03_seed11', 'Job ID wrong')
    require(runid('PPO-QP', .10, 33).endswith('validation62002'), 'Run ID wrong')
    require([departure_window(t) for t in (5, 300, 305, 600, 4200)] ==
            [0, 0, 300, 300, 3900], 'Bin boundaries wrong')
    item = {k: v for k, v in zip(('arrival_s','duration_s','waiting_s','time_loss_s',
                                    'depart_s','depart_delay_s'), (500,100,20,35,400,0))}
    require(compare_tripinfo({'a':item},{'a':dict(item)}) == 0.0, 'Equal trips rejected')
    wrong = dict(item, arrival_s=501)
    try:
        compare_tripinfo({'a':item},{'a':wrong})
    except RuntimeError:
        pass
    else:
        raise AssertionError('Replay drift was not rejected')
    mock = [dict(variant='PPO-QP',window_start_s=0,edge_id='e',
                 halting_vehicles=2,lane_occupancy_mean_pct=50,vehicles=4)
            for _ in range(60)]
    require(summary_rows(mock)[0]['mean_halting_vehicles'] == 2, 'Summation wrong')
    print('PASS: frozen run IDs, 300s windows, exact completed-trip replay checks')
    print('PASS: monitored-edge aggregation; deliberately rejected replay drift')
    print('PASS: self-test reads NO project files and writes NO files')
    print('STEP 5.20n SELF-TEST COMPLETED')


def preflight(beta, seed):
    import diagnose_beta_validation_failures as prior
    import evaluate_frozen_beta_validation as frozen

    rows, selection = prior.audit_rows()  # all 54 JSON + TripInfo SHA checks
    require(selection['selected_beta'] is None and
            selection['status'] == 'NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT',
            'Frozen selection status changed')
    chosen = select_specs(rows, beta, seed)
    routes = frozen.read_manifest()   # validation XML only, NEVER held-out test
    cohorts = frozen.read_cohorts(routes)
    require(len(cohorts[DEMAND_SEED]['members']) == COHORT,
            'Expected route-derived validation cohort of 1200')
    route = routes[DEMAND_SEED]['path']
    checks = {}
    for variant, record in chosen.items():
        ckpt = TRAIN / jobid(variant, beta, seed) / 'model.zip'
        require(ckpt.is_file() and sha(ckpt) == record['checkpoint_sha256'],
                f'Checkpoint mismatch for {variant}')
        trip = FROZEN / 'tripinfo' / f'{record["run_id"]}.xml'
        require(trip.is_file() and sha(trip) == record['tripinfo_sha256'],
                f'Frozen TripInfo drift {variant}')
        require(record['evaluation_deterministic'] is True and
                record['sumo_seed'] == SUMO_SEED and
                record['episode_seconds'] == HORIZON and
                record['decision_ticks'] == HORIZON//TICK and
                record['mask_checks'] == HORIZON//TICK * len(AGENTS),
                f'Incompatible frozen SUMO evaluation {variant}')
        checks[variant] = {'ckpt':ckpt, 'trip':trip, 'result':record}
    return checks, route, cohorts[DEMAND_SEED], frozen


def monitored_lanes(env):
    import traci
    all_lanes = set(traci.lane.getIDList())
    edge_map = defaultdict(list)
    for lane in sorted(all_lanes):
        edge = traci.lane.getEdgeID(lane)
        if edge in FOCUS_EDGES:
            edge_map[edge].append(lane)
    missing = set(FOCUS_EDGES) - set(edge_map)
    require(not missing,
            f'Predeclared planned-route edges missing from network: {sorted(missing)}')
    all_monitored = set(l for ls in env.lanes.values() for l in ls)
    for lanes in edge_map.values():
        all_monitored.update(lanes)
    require(all_monitored <= all_lanes, 'Missing monitored lanes')
    require(all(edge_map[e] for e in FOCUS_EDGES), 'Monitored edge without lanes')
    return sorted(all_monitored), {e: sorted(edge_map[e]) for e in FOCUS_EDGES}


def take_snapshot(variant, time_s, env, actions, masks, info, lanes, edge_map):
    import traci
    lane_state = {}
    lane_rows = []
    for lane in lanes:
        halted = int(traci.lane.getLastStepHaltingNumber(lane))
        count = int(traci.lane.getLastStepVehicleNumber(lane))
        occ = float(traci.lane.getLastStepOccupancy(lane))
        speed = float(traci.lane.getLastStepMeanSpeed(lane))
        require(halted >= 0 and count >= 0 and math.isfinite(occ) and
                math.isfinite(speed), f'Invalid SUMO lane telemetry: {lane}')
        edge = traci.lane.getEdgeID(lane)
        lane_state[lane] = (halted, count, occ, speed)
        lane_rows.append({'variant':variant, 'time_s':time_s,
                          'window_start_s':departure_window(time_s),
                          'lane_id':lane, 'edge_id':edge,
                          'incoming_for_agents': '|'.join(a for a in AGENTS
                                                         if lane in env.lanes[a]),
                          'planned_edge_monitor':int(edge in FOCUS_EDGES),
                          'halting_vehicles':halted, 'vehicles':count,
                          'lane_occupancy_pct':round(occ,6),
                          'mean_speed_mps':round(speed,6)})
    tls_rows = []
    for i, a in enumerate(AGENTS):
        incoming = [lane_state[l] for l in env.lanes[a]]
        tls_rows.append({'variant':variant, 'time_s':time_s,
                         'window_start_s':departure_window(time_s),
                         'agent':a, 'tls_id':info[a]['tls_id'],
                         'phase_index':int(traci.trafficlight.getPhase(info[a]['tls_id'])),
                         'phase_state':traci.trafficlight.getRedYellowGreenState(info[a]['tls_id']),
                         'requested_action':int(actions[a]),
                         'mask_keep':int(bool(masks[i,0])),
                         'mask_switch':int(bool(masks[i,1])),
                         'input_lane_count':len(incoming),
                         'incoming_halting_vehicles':sum(x[0] for x in incoming),
                         'incoming_vehicles':sum(x[1] for x in incoming),
                         'incoming_lane_mean_occupancy_pct_UNWEIGHTED':round(
                             mean(x[2] for x in incoming),6),
                         'qnorm':round(float(info[a]['qnorm']),8),
                         'accepted_switches_cumulative':int(info[a]['accepted_switches']),
                         'forced_switches_cumulative':int(info[a]['forced_switches']),
                         'rejected_switches_cumulative':int(info[a]['rejected_switches'])})
    edge_rows = []
    for e in FOCUS_EDGES:
        values = [lane_state[l] for l in edge_map[e]]
        edge_rows.append({'variant':variant, 'time_s':time_s,
                          'window_start_s':departure_window(time_s),
                          'edge_id':e, 'lane_count':len(values),
                          'halting_vehicles':sum(x[0] for x in values),
                          'vehicles':sum(x[1] for x in values),
                          'lane_occupancy_mean_pct':round(mean(x[2] for x in values),6)})
    return tls_rows, lane_rows, edge_rows


def write_csv(path, rows):
    require(rows and not path.exists(), f'Empty/existing diagnostic CSV: {path}')
    with path.open('w', newline='', encoding='utf-8-sig') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay_one(variant, beta, seed, ctx, route, cohort, frozen, output):
    import traci
    from sb3_contrib import MaskablePPO
    from multi_tls_parallel_env import MoscowTLSParallelEnv

    ckpt = ctx['ckpt']
    original = ctx['trip']
    frozen_row = ctx['result']
    trip_output = output / 'replay_tripinfo.xml'
    require(not trip_output.exists(), f'Refusing to overwrite {trip_output}')
    model = MaskablePPO.load(str(ckpt), device='cpu')
    require(model.observation_space.shape == (32,) and model.action_space.n == 2,
            f'Wrong checkpoint policy spaces: {variant}')
    require(sum(p.numel() for p in model.policy.parameters()) == 12739,
            'Policy parameter count differs from the frozen 32D definition')

    env = MoscowTLSParallelEnv(
        route_file=route,
        tripinfo_output=trip_output,
        episode_seconds=HORIZON,
        decision_interval=TICK,
        demand_scale=4.0,
        min_green=10,
        max_green=30,
        include_neighbor_obs=(variant == 'PPO-QPN'),
        pressure_beta=beta,
        enforce_action_masks=True,
        pad_local_to_32=True,
    )
    lane_rows, tls_rows, edge_rows = [], [], []
    count_departed = 0
    count_arrived = 0
    count_teleported = 0
    masks_checked = 0
    one_choices = 0
    last_remaining = None
    ticks = 0
    try:
        obs, _ = env.reset(seed=SUMO_SEED)
        require(tuple(env.agents) == AGENTS, 'Wrong active agents')
        monitored, edge_map = monitored_lanes(env)
        print(f'{variant}: observing {len(monitored)} lanes, {len(edge_map)} planned edges, '
              f'{len(AGENTS)} TLS; 840 five-second snapshots', flush=True)
        while env.agents:
            masks = np.stack([env.action_masks(a) for a in AGENTS]).astype(bool)
            batch = np.stack([obs[a] for a in AGENTS]).astype(np.float32)
            require(masks.shape == (3,2) and batch.shape == (3,32),
                    'Wrong policy observation/mask shapes')
            require(np.all(masks.any(axis=1)), 'No action allowed by mask')
            acts, _ = model.predict(batch, action_masks=masks, deterministic=True)
            acts = np.asarray(acts).reshape(-1)
            require(acts.shape == (3,), 'Policy action count differs from three TLS')
            require(all(int(acts[i]) in (0,1) and bool(masks[i,int(acts[i])])
                        for i in range(3)), 'Masked action was chosen')
            actions = {a:int(acts[i]) for i,a in enumerate(AGENTS)}
            obs, rewards, term, trunc, info = env.step(actions)
            ticks += 1
            masks_checked += 3
            one_choices += int(np.sum(masks.sum(axis=1) == 1))
            for a in AGENTS:
                require(math.isfinite(float(rewards[a])), 'Non-finite reward')
                require(int(info[a]['rejected_switches']) == 0,
                        'The replay has an invalid switch')
            require(not any(term.values()), 'Unexpected SUMO termination')
            tc = info[AGENTS[0]]['traffic_counts']
            count_departed += int(tc['departed'])
            count_arrived += int(tc['arrived'])
            count_teleported += int(tc['teleports'])
            t = int(info[AGENTS[0]]['sim_time'])
            require(t == ticks * TICK, 'Temporal drift from 5-second decision grid')
            tls, lanes, edges = take_snapshot(variant,t,env,actions,masks,info,
                                               monitored,edge_map)
            tls_rows.extend(tls)
            lane_rows.extend(lanes)
            edge_rows.extend(edges)
            if all(trunc.values()):
                last_remaining = int(traci.simulation.getMinExpectedNumber())
                break
        require(ticks == 840 and last_remaining is not None,
                'Wrong evaluation episode length')
    finally:
        env.close()

    # Crucial: verify original SUMO outcome and EXACT completed vehicle set.
    frozen_records = frozen.trip_data(original)
    replay_records = frozen.trip_data(trip_output)
    max_trip_delta = compare_tripinfo(frozen_records,replay_records)
    counts = {
        'departed_4200':count_departed,
        'arrived_4200':count_arrived,
        'teleports_4200':count_teleported,
        'remaining_4200':last_remaining,
    }
    for key,value in counts.items():
        require(value == int(frozen_row[key]),
                f'{variant} non-reproducible {key}: replay={value} '
                f'frozen={frozen_row[key]}')
    metrics = frozen.calculate_metrics(replay_records, cohort, counts)
    require(metrics['cohort_completed'] == frozen_row['cohort_completed'] and
            metrics['cohort_unfinished'] == frozen_row['cohort_unfinished'],
            f'{variant}: cohort comparison differs from frozen validation')
    require(masks_checked == frozen_row['mask_checks'],
            'Mask checks differ from frozen validation')
    require(one_choices == frozen_row['single_choice_masks'],
            'Masked single-choice count differs from original validation')
    require(len(edge_rows) == 840 * len(FOCUS_EDGES) and
            len(tls_rows) == 840 * len(AGENTS),
            'Unexpected trace row counts')

    write_csv(output / 'tls_5sec.csv', tls_rows)
    write_csv(output / 'lanes_5sec.csv', lane_rows)
    write_csv(output / 'focus_edges_5sec.csv', edge_rows)
    result = {
        'status':'VERIFIED_POSTHOC_TEMPORAL_REPLAY_VALIDATION_ONLY',
        'variant':variant, 'beta':beta, 'training_seed':seed,
        'validation_seed':DEMAND_SEED,'sumo_seed':SUMO_SEED,
        'frozen_run_id':frozen_row['run_id'],
        'frozen_tripinfo_sha256':sha(original),
        'replay_tripinfo_sha256':sha(trip_output),
        'frozen_checkpoint_sha256':sha(ckpt),
        'frozen_route_sha256':cohort['route_sha256'],
        'frozen_cohort_sha256':cohort['cohort_csv_sha256'],
        'frozen_arrived':frozen_row['arrived_4200'],
        'replay_arrived':count_arrived,
        'frozen_teleports':frozen_row['teleports_4200'],
        'replay_teleports':count_teleported,
        'frozen_cohort_completed':frozen_row['cohort_completed'],
        'replay_cohort_completed':metrics['cohort_completed'],
        'max_tripinfo_numeric_delta_s':max_trip_delta,
        'compared_completed_vehicle_ids':len(replay_records),
        'mask_checks':masks_checked,'single_choice_masks':one_choices,
        'sample_interval_seconds':TICK,
        'lane_occupancy_units':'SUMO percent [0,100 nominal]',
        'focus_edges':list(FOCUS_EDGES),
        'sample_coverage':'3 controlled TLS incoming lanes plus 8 planned-route edges; '
                          'NOT the whole SUMO network',
        'interpretation':'POST-HOC descriptive, NOT beta tuning, NOT proof of '
                         'bottleneck causation; congestion on other network edges unmeasured',
        'held_out_test_accessed':False,
        'beta_selected':None,
    }
    summary_path = output / 'replay_integrity.json'
    require(not summary_path.exists(), f'Refusing to overwrite {summary_path}')
    summary_path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',
                            encoding='utf-8')
    print(f'PASS: {variant} replay matches frozen completed IDs/time, '
          f'arrived={count_arrived}/{FLEET}, teleports={count_teleported}, '
          f'cohort={metrics["cohort_completed"]}/{COHORT}; '
          f'max_trip_delta={max_trip_delta:.5f}s', flush=True)
    return result, edge_rows


def paired_edge_deltas(aggregates):
    keyed = {(r['variant'],r['window_start_s'],r['edge_id']):r for r in aggregates}
    out = []
    for start in range(0,HORIZON,300):
        for edge in FOCUS_EDGES:
            qp = keyed['PPO-QP',start,edge]
            qpn = keyed['PPO-QPN',start,edge]
            out.append({'window_start_s':start,'window_end_s':start+300,
                        'edge_id':edge,
                        'QP_mean_halting':qp['mean_halting_vehicles'],
                        'QPN_mean_halting':qpn['mean_halting_vehicles'],
                        'QPN_minus_QP_mean_halting':round(
                            qpn['mean_halting_vehicles']-qp['mean_halting_vehicles'],5),
                        'QP_mean_lane_occupancy_pct':qp['mean_lane_occupancy_pct_UNWEIGHTED'],
                        'QPN_mean_lane_occupancy_pct':qpn['mean_lane_occupancy_pct_UNWEIGHTED'],
                        'QPN_minus_QP_occupancy_pct':round(
                            qpn['mean_lane_occupancy_pct_UNWEIGHTED']-
                            qp['mean_lane_occupancy_pct_UNWEIGHTED'],5)})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--self-test',action='store_true')
    group.add_argument('--dry-run',action='store_true')
    group.add_argument('--run-pair',action='store_true')
    parser.add_argument('--beta',type=float,default=.03,
                        choices=(.03,.10,.30))
    parser.add_argument('--seed',type=int,default=11,
                        choices=(11,22,33))
    args = parser.parse_args()
    print('='*96)
    print('STEP 5.20n — MATCHED TEMPORAL REPLAY (POST-HOC VALIDATION ONLY; NO BETA RESELECTION)')
    print('='*96)
    if args.self_test:
        self_test()
        return
    context, route, cohort, frozen = preflight(args.beta,args.seed)
    print('PASS: 54 frozen validation TripInfo SHA256 verified; no test route opened')
    print('PASS: validation62002 source route/cohort verified; beta remains None')
    for variant in ('PPO-QP','PPO-QPN'):
        r=context[variant]['result']
        print(f'FROZEN {variant} | arrived={r["arrived_4200"]}/1312 '
              f'| teleports={r["teleports_4200"]} '
              f'| cohort_completed={r["cohort_completed"]}/1200')
    target = OUTROOT / f'pair_beta{args.beta:.2f}_seed{args.seed}'
    require(not target.exists(), f'Diagnostic already exists or is partial; '
                                 f'refusing to overwrite: {target}')
    if args.dry_run:
        print('DRY RUN: no files written, no SUMO simulation started')
        print('Replay with --run-pair; held-out test untouched; frozen beta status unchanged')
        print('STEP 5.20n DRY-RUN COMPLETED')
        return
    target.mkdir(parents=True,exist_ok=False)
    all_edges = []
    checks = []
    for variant in ('PPO-QP','PPO-QPN'):
        part = target / variant
        part.mkdir()
        result, edge_trace = replay_one(variant,args.beta,args.seed,context[variant],
                                         route,cohort,frozen,part)
        checks.append(result)
        all_edges.extend(edge_trace)
    aggregates = summary_rows(all_edges)
    write_csv(target / 'focus_edges_300s_by_policy.csv',aggregates)
    deltas = paired_edge_deltas(aggregates)
    write_csv(target / 'paired_focus_edges_300s_differences.csv',deltas)
    largest = sorted(deltas,key=lambda x:-x['QPN_minus_QP_mean_halting'])[:8]
    result = {
        'status':'COMPLETE_VERIFIED_POSTHOC_TEMPORAL_PAIR',
        'beta':args.beta,'training_seed':args.seed,
        'demand_seed':DEMAND_SEED,'sumo_seed':SUMO_SEED,
        'frozen_beta_selection':'NO_BETA_ELIGIBLE_STOP_AND_DOCUMENT',
        'replay_verifications':checks,
        'top_positive_QPN_minus_QP_halting_windows_DESCRIPTIVE':largest,
        'sample_period_seconds':TICK,
        'monitored_edges':list(FOCUS_EDGES),
        'limited_coverage_warning':'Planned-edge subset + controlled incoming lanes, '
                                   'not whole network, no causal attribution',
        'held_out_test_accessed':False,
    }
    (target / 'temporal_pair_summary.json').write_text(
        json.dumps(result,indent=2,allow_nan=False)+'\n', encoding='utf-8')
    print('TOP OBSERVED FOCUS-EDGE HALTING GAPS (QPN-QP; descriptive, 300s windows):')
    for r in largest[:6]:
        print(f'  t={r["window_start_s"]:4d}-{r["window_end_s"]:4d} '
              f'edge={r["edge_id"]:20s} '
              f'QP={r["QP_mean_halting"]:.2f} QPN={r["QPN_mean_halting"]:.2f} '
              f'delta={r["QPN_minus_QP_mean_halting"]:+.2f}')
    print('Saved:',target)
    print('FROZEN beta selection remains None; held-out test route/outcomes accessed: NO')
    print('STEP 5.20n TEMPORAL PAIRED REPLAY COMPLETED')


if __name__=='__main__':
    main()
