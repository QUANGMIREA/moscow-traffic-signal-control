from __future__ import annotations

import math
import time
from collections import Counter

import numpy as np
import psutil
import torch
import traci

import network
import observations
import records as c
import value_agents
from monitoring import Collector
from vector_environment import SharedMaskedSUMOVecEnv

need = c.need
from benchmark import Benchmark
from policies import load_policy
from switching import instrument, schedule


def train(cfg, directory):
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import VecEnv

    conf = cfg["configuration"]
    seed, n = cfg["seed"], conf["footprint"]
    tracks = Collector()
    route_events = schedule(conf, seed)
    data = iter(route_events)
    first = c.ROOT / route_events[0]["route"]
    env = observations.build(
        first, None, 4, 3600, n, conf["reward"], tracks, neighbor=conf["neighbor"]
    )
    instrument(env, conf, tracks)
    budget = conf["training_transitions"]
    smoke = bool(cfg.get("smoke"))
    if smoke:
        budget = n * 256 if conf["algorithm"] == "PPO" else 1200
    marks = {0, budget} if smoke else {0, *range(budget // 5, budget + 1, budget // 5)}
    checks, updates, events = [], [], []
    serial = psutil.Process()
    started = time.perf_counter()
    first_cpu = sum(serial.cpu_times()[:2])
    peak_rss = serial.memory_info().rss
    sumo_peak = None

    def resource():
        nonlocal peak_rss, sumo_peak
        memory = serial.memory_info()
        peak_rss = max(peak_rss, getattr(memory, "peak_wset", memory.rss))
        for child in serial.children(recursive=True):
            try:
                if child.name().lower().startswith("sumo"):
                    mm = child.memory_info()
                    sumo_peak = max(sumo_peak or 0, getattr(mm, "peak_wset", mm.rss))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

    def save(model, mark, suffix):
        path = directory / f"checkpoint_{mark:06d}{suffix}"
        model.save(str(path) if suffix == ".zip" else path)
        checks.append(
            {
                "transition": mark,
                "file": path.name,
                "sha256": c.sha(path),
                "wall_s": time.perf_counter() - started,
            }
        )

    def set_route():
        row = next(data)
        env.route_file = c.ROOT / row["route"]
        env.demand_scale = float(row["scale"])
        events.append(row)
        return row

    if conf["algorithm"] == "PPO":

        class Vec(SharedMaskedSUMOVecEnv):
            def __init__(self):
                self.parallel_env = env
                self.agent_order = tuple(env.possible_agents)
                self._pending_seed = None
                self._waiting_actions = None
                self.last_step_masks = None
                self.last_step_actions = None
                self.mask_checks = 0
                self.episode_resets = 0
                self._closed = False
                VecEnv.__init__(
                    self,
                    n,
                    env.observation_space(self.agent_order[0]),
                    env.action_space(self.agent_order[0]),
                )

            def reset(self):
                row = set_route()
                super().seed(row["sumo_seed"])
                return super().reset()

        vec = Vec()

        class PPO(MaskablePPO):
            def train(self):
                super().train()
                stats = {
                    k.split("/", 1)[1]: float(v)
                    for k, v in self.logger.name_to_value.items()
                    if k
                    in (
                        "train/policy_gradient_loss",
                        "train/value_loss",
                        "train/entropy_loss",
                        "train/approx_kl",
                        "train/clip_fraction",
                        "train/explained_variance",
                    )
                    and math.isfinite(float(v))
                }
                updates.append({"transitions": self.num_timesteps, **stats})
                if self.num_timesteps in marks:
                    save(self, self.num_timesteps, ".zip")

        class Check(BaseCallback):
            def __init__(self):
                super().__init__()
                self.transitions = 0

            def _on_step(self):
                a = np.asarray(self.locals["actions"]).reshape(-1).astype(int)
                m = np.asarray(self.locals["action_masks"], bool)
                info = self.locals["infos"]
                need(
                    np.array_equal(m, vec.last_step_masks)
                    and m[np.arange(n), a].all()
                    and all(i["corrected_observation"] for i in info),
                    "Invalid rollout action or observation",
                )
                for i, r in zip(info, self.locals["rewards"], strict=True):
                    need(
                        abs(i["reward_corrected"] - float(r)) < 2e-6,
                        "Rollout reward drift",
                    )
                self.transitions += n
                if self.locals["dones"].all():
                    resource()
                    tracks.flush(self.transitions, True)
                    print("transitions", self.transitions, flush=True)
                return True

        try:
            model = PPO(
                "MlpPolicy",
                vec,
                learning_rate=0.0003,
                n_steps=256,
                batch_size=64,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                seed=seed,
                device="cpu",
                verbose=0,
                policy_kwargs={
                    "net_arch": {"pi": [64, 64], "vf": [64, 64]},
                    "activation_fn": torch.nn.Tanh,
                },
            )
            model.set_logger(configure(format_strings=[]))
            params = sum(p.numel() for p in model.policy.parameters())
            need(params == 13251 + (n - 3) * 128, "PPO parameter mismatch")
            save(model, 0, ".zip")
            audit = Check()
            model.learn(total_timesteps=budget, callback=audit, use_masking=True)
            resource()
            need(
                audit.transitions == vec.mask_checks == budget
                and model._n_updates == 10 * budget // (256 * n),
                "PPO budget drift",
            )
            tracks.flush(budget, False)
            loaded = MaskablePPO.load(str(directory / checks[-1]["file"]), device="cpu")
            need(
                all(
                    torch.equal(a, b)
                    for a, b in zip(
                        model.policy.parameters(),
                        loaded.policy.parameters(),
                        strict=True,
                    )
                ),
                "PPO reload differs",
            )
        finally:
            vec.close()
    else:
        algo = conf["algorithm"]
        model = value_agents.make(algo, seed)
        rng = np.random.default_rng(seed)
        suffix = ".npz" if algo == value_agents.METHODS[0] else ".pt"
        params = (
            sum(p.numel() for p in model.net.parameters())
            if hasattr(model, "net")
            else None
        )
        save(model, 0, suffix)
        td, losses = [], []
        try:
            o, _ = env.reset(seed=set_route()["sumo_seed"])
            for t in range(1, budget // 3 + 1):
                obs = value_agents.batch(o)
                masks = value_agents.masks(env)
                trans = 3 * t
                eps = max(0.05, 1.0 - 0.95 * (trans - 3) / 23040)
                values = model.predict(obs, masks)
                actions = value_agents.choose(values, masks, rng, eps)
                o, r, terms, trunc, info = env.step(
                    dict(zip(value_agents.AGENTS, map(int, actions)))
                )
                done = all(trunc.values())
                need(
                    not any(terms.values())
                    and (done == (t % 720 == 0))
                    and all(i["corrected_observation"] for i in info.values()),
                    "Baseline transition drift",
                )
                nxt = value_agents.batch(o)
                next_masks = (
                    value_agents.next_masks(env) if done else value_agents.masks(env)
                )
                reward = np.array([r[a] for a in value_agents.AGENTS], np.float32)
                if algo == value_agents.METHODS[0]:
                    next_values = np.where(
                        next_masks, model.predict(nxt, next_masks), -np.inf
                    ).max(axis=1)
                    td.extend(
                        map(
                            abs,
                            reward
                            + value_agents.GAMMA * next_values
                            - values[np.arange(3), actions],
                        )
                    )
                loss = model.learn(obs, masks, actions, reward, nxt, next_masks, t)
                if loss is not None:
                    losses.append(loss)
                if trans in marks:
                    save(model, trans, suffix)
                if done or trans == budget:
                    resource()
                    tracks.flush(trans, done)
                    updates.append(
                        {
                            "transitions": trans,
                            "epsilon": eps,
                            "absolute_td_error": float(np.mean(td)) if td else None,
                            "dqn_loss": float(np.mean(losses)) if losses else None,
                        }
                    )
                    td.clear()
                    losses.clear()
                    print("transitions", trans, flush=True)
                    if done and trans < budget:
                        o, _ = env.reset(seed=set_route()["sumo_seed"])
            p = directory / checks[-1]["file"]
            second = value_agents.make(algo, seed)
            second.load(p)
            np.testing.assert_array_equal(
                second.predict(obs, masks), model.predict(obs, masks)
            )
            need(model.updates > 0, "Missing RL updates")
        finally:
            env.close()
    need(
        {r["transition"] for r in checks} == marks
        and (smoke or len(events) == budget // (720 * n) + 1),
        "Checkpoint or route grid mismatch",
    )
    c.csv_write(directory / "training.csv", tracks.episodes)
    if updates:
        cols = sorted(set().union(*(row.keys() for row in updates)))
        c.csv_write(directory / "optimizer_metrics.csv", updates, cols)
    c.write(
        directory / "model.json",
        {
            **cfg,
            "checkpoints": checks,
            "routes": events,
            "neural_parameters": params,
            "wall_training_s": time.perf_counter() - started,
            "cpu_s": sum(serial.cpu_times()[:2]) - first_cpu,
            "python_peak_rss_bytes": peak_rss,
            "sumo_sampled_peak_rss_bytes": sumo_peak,
            "reward_components": tracks.summary(),
            "training_sha": c.sha(directory / "training.csv"),
        },
    )


def evaluate(cfg, directory):
    from sb3_contrib import MaskablePPO

    from controllers import FixedTime, SignedPhasePressure

    case = cfg["case"]
    r = case["configuration"]
    n, algo = r["footprint"], r["algorithm"]
    route = c.checked_path(case["route"])
    trip = directory / "tripinfo.xml"
    native = algo in ("FT", "MP")

    class EvaluationCollector(Collector):
        def __init__(self):
            super().__init__()
            self.raw = []
            self.normalized_downstream_queue = []

        def lanes(self, _time, _agent, _lanes, samples):
            for occ, q in samples:
                self.raw.append(occ)
                self.normalized_downstream_queue.append(q)

    tracks = EvaluationCollector()
    if native:
        env = observations.build(route, trip, case["scale"], 4200, n, {}, tracks)
        agents = tuple(env.possible_agents)
        setup = None
        if algo == "FT":
            controller = FixedTime(10, 10)
            predict = lambda *_: [controller.action(env, a) for a in agents]
        elif n == 3:
            controller = SignedPhasePressure(
                c.ROOT / "data/movements.csv", hysteresis=0.20
            )
            setup = controller.initialize
            predict = lambda *_: [controller.action(env, a) for a in agents]
        else:
            cap = {}
            topology = network.topology()
            predict = lambda *_: [
                network.mp_action(env, a, topology, cap) for a in agents
            ]
    else:
        env = observations.build(
            route,
            trip,
            case["scale"],
            4200,
            n,
            r["reward"],
            tracks,
            neighbor=r["neighbor"],
        )
        agents = tuple(env.possible_agents)
        setup = None
        checkpoint = c.checked_path(case["checkpoint"])
        if cfg.get("published"):
            predict = load_policy(checkpoint, algo, case["seed"], 33 + n)
        elif algo == "PPO":
            model = MaskablePPO.load(str(checkpoint), device="cpu")
            need(
                model.observation_space.shape == (15 + n + 18,),
                "Checkpoint observation shape mismatch",
            )
            predict = lambda o, m: model.predict(o, action_masks=m, deterministic=True)[
                0
            ]
        else:
            model = value_agents.make(algo, case["seed"])
            model.load(checkpoint)
            predict = lambda o, m: value_agents.choose(model.predict(o, m), m)
    timer = Benchmark() if cfg.get("benchmark") else None
    description = {"controller": algo, "name": directory.name}
    phase_trace = None if timer else instrument(env, r, tracks, directory)
    if timer and native:
        env._pressure = lambda agent: 0.0

        env.step = type(env).step.__get__(env)

    counts, queue, decision_times = Counter(), [], []
    started = time.perf_counter()
    try:
        if timer:
            timer.before_reset(description, env, agents, directory)
        obs, _ = env.reset(seed=2028)
        if setup:
            setup(env)
        if timer:
            timer.setup(description, env, agents, directory)
        for t in range(840):
            if timer:
                acts, transition, elapsed = timer.cycle(
                    t,
                    env,
                    agents,
                    obs,
                    lambda o, m, *_: predict(o, m),
                    native,
                    description,
                )
                decision_times.append(elapsed)
            else:
                m = np.stack([env.action_masks(a) for a in agents])
                batch = None if native else np.stack([obs[a] for a in agents])
                t0 = time.perf_counter_ns()
                acts = np.asarray(predict(batch, m), int)
                decision_times.append(time.perf_counter_ns() - t0)
                need(
                    acts.shape == (n,) and m[np.arange(n), acts].all(),
                    "Evaluation action violation",
                )
                transition = env.step(dict(zip(agents, map(int, acts))))
            obs, _, terminated, truncated, infos = transition
            need(
                not any(terminated.values())
                and all(z == (t == 839) for z in truncated.values()),
                "Evaluation horizon drift",
            )
            counts.update(infos[agents[0]]["traffic_counts"])
            queue.extend(i["mean_queue_component"] for i in infos.values())
            if t == 719:
                arrivals3600 = counts["arrived"]
        remaining = int(traci.simulation.getMinExpectedNumber())
        if timer:
            timer.capture_memory()
    finally:
        if timer:
            timer.restore()
        env.close()
    counts = {k: counts[k] for k in ("arrived", "departed", "teleports")} | {
        "remaining": remaining
    }
    records = c.parse_tripinfo(trip)
    metrics = c.metrics(records, c.expand(route, case["scale"]), counts)
    tracks.flush(n * 840, True)
    fields = (
        "signed_pressure",
        "absolute_pressure",
        "spill_occ",
        "spill_queue",
        "weighted_penalty",
        "penalty_activation_rate",
    )
    summary = tracks.summary() if not native else dict.fromkeys(fields)
    occupied = np.asarray(tracks.raw)
    occ_keys = ("raw_max", "raw_p95", "lane_fraction_ge_0_8", "mean_downstream_queue")
    occupancy = (
        dict(
            zip(
                occ_keys,
                (
                    float(occupied.max()),
                    float(np.quantile(occupied, 0.95)),
                    float((occupied >= 0.8).mean()),
                    float(np.mean(tracks.normalized_downstream_queue)),
                ),
                strict=True,
            )
        )
        if occupied.size
        else dict.fromkeys(occ_keys)
    )
    c.write(
        directory / "result.json",
        {
            "case": case,
            "plan_sha": cfg["plan_sha"],
            "tripinfo_sha": c.sha(trip),
            **counts,
            **metrics,
            "arrived_3600": arrivals3600,
            "mean_normalized_queue": float(np.mean(queue)),
            "throughput_per_hour": counts["arrived"] * 3600 / 4200,
            "decision_ms": float(np.mean(decision_times)) / 1e6,
            "wall_seconds": time.perf_counter() - started,
            "all_arrived_mean_waiting_s": float(
                np.mean([r["waitingTime"] for r in records.values()])
            )
            if records
            else None,
            "all_arrived_mean_duration_s": float(
                np.mean([r["duration"] for r in records.values()])
            )
            if records
            else None,
            "all_arrived_mean_time_loss_s": float(
                np.mean([r["timeLoss"] for r in records.values()])
            )
            if records
            else None,
            **{k: summary[k] for k in fields},
            **occupancy,
            **(timer.save(False) if timer else phase_trace.summary()),
        },
    )
