import time
from statistics import mean

import numpy as np
import psutil
import traci

import records as core
from records import need, sha

WARMUP = 60
DIMS = (
    "query_observation_ns",
    "mask_ns",
    "action_ns",
    "apply_initial_ns",
    "apply_followup_ns",
    "simulation_ns",
    "other_ns",
    "controller_total_ns",
    "full_cycle_ns",
    "controller_residual_ns",
)
QUERY = {
    "lane": (
        "getLastStepOccupancy",
        "getLastStepHaltingNumber",
        "getLastStepVehicleNumber",
        "getLength",
    ),
    "simulation": ("getTime",),
}


class Timer:
    def __init__(self):
        self.rows = []
        self.prepared = False

    def before_reset(self, c, env, agents, target):
        self.run = c["name"]
        self.directory = target
        self.description = c
        self.original_observation = env._observation
        self.original_control = env._control_one_second
        self.original_step = traci.simulationStep
        env._observation = lambda _: None
        self.active = False
        counter = time.perf_counter_ns

        def apply(agent, action):
            start = counter()
            result = self.original_control(agent, action)
            if self.active:
                elapsed = counter() - start
                if self.sim_count == 0:
                    self.initial += elapsed
                else:
                    self.followup += elapsed
            return result

        def sim(*args, **kwargs):
            start = counter()
            if self.active and self.sim_count == 0:
                self.first_sim_ns = start
            result = self.original_step(*args, **kwargs)
            if self.active:
                self.sim_ns += counter() - start
                self.sim_count += 1
            return result

        traci.simulationStep = sim
        env._control_one_second = apply
        self.prepared = True

    def setup(self, c, env, agents, target):
        self.parent = psutil.Process()
        self.sumo = next(
            (
                p
                for p in self.parent.children(recursive=True)
                if p.name().lower().startswith("sumo")
            ),
            None,
        )
        self.memory = {}

    def cycle(self, t, env, agents, obs, choose, native, c):
        counter = time.perf_counter_ns
        start = counter()
        batch = (
            None if native else np.stack([self.original_observation(a) for a in agents])
        )
        after_obs = counter()
        mask = np.stack([env.action_masks(a) for a in agents])
        after_mask = counter()
        actions = np.asarray(choose(batch, mask, env, agents), int).reshape(-1)
        after_action = counter()
        need(
            actions.shape == (len(agents),)
            and mask[np.arange(len(agents)), actions].all(),
            "Timing mask violation",
        )
        self.sim_ns = self.sim_count = self.initial = self.followup = 0
        self.active = True
        nxt = env.step(dict(zip(agents, map(int, actions))))
        end = counter()
        self.active = False
        obs_ns = 0 if native else after_obs - start
        mask_ns = after_mask - after_obs
        action_ns = after_action - after_mask
        full = end - start
        controller = self.first_sim_ns - start
        other = full - (
            obs_ns + mask_ns + action_ns + self.initial + self.followup + self.sim_ns
        )
        residual = controller - (obs_ns + mask_ns + action_ns + self.initial)
        need(
            self.sim_count == 5 and other >= 0 and residual >= 0 and full >= controller,
            "Timing arithmetic drift",
        )
        if t * 5 >= WARMUP:
            self.rows.append(
                {
                    "запуск": self.run,
                    "секунда": t * 5,
                    **dict(
                        zip(
                            DIMS,
                            (
                                obs_ns,
                                mask_ns,
                                action_ns,
                                self.initial,
                                self.followup,
                                self.sim_ns,
                                other,
                                controller,
                                full,
                                residual,
                            ),
                            strict=True,
                        )
                    ),
                }
            )
        return actions, nxt, action_ns

    def restore(self):
        if self.prepared:
            traci.simulationStep = self.original_step

    def capture_memory(self):
        for label, proc in [("python", self.parent), ("sumo", self.sumo)]:
            try:
                self.memory[label] = (
                    getattr(proc.memory_info(), "peak_wset", None) if proc else None
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                self.memory[label] = None

    def save(self, smoke):
        count = len(self.rows)
        need(count > 0 and (smoke or count == 828), "Unexpected measured cycle count")
        p = self.directory / "timing_cycles.csv.gz"
        core.csv_write(p, self.rows)
        metrics = {}
        for tag in DIMS:
            data = [r[tag] / 1e6 for r in self.rows]
            q50, q95, q99 = np.quantile(data, [0.5, 0.95, 0.99])
            metrics[tag] = {
                "среднее_мс": mean(data),
                "p50_мс": float(q50),
                "p95_мс": float(q95),
                "p99_мс": float(q99),
                "максимум_мс": max(data),
            }
        return {
            "trace_hashes": {p.name: sha(p)},
            "timed_cycles": count,
            "timing": metrics,
            "peak_rss_bytes": self.memory,
            "native_controller": self.description["controller"] in ("FT", "MP"),
        }


class Benchmark(Timer):
    """Split observation wall time with exclusive wrappers only during observation."""

    def before_reset(self, case, env, agents, target):
        super().before_reset(case, env, agents, target)
        self.active_query = False
        self.query_ns = 0
        self.installed = []
        original = self.original_observation
        for domain, methods in QUERY.items():
            obj = getattr(traci, domain)
            for name in methods:
                call = getattr(obj, name)

                def measured(*args, _call=call, **kwargs):
                    if not self.active_query:
                        return _call(*args, **kwargs)
                    t = time.perf_counter_ns()
                    try:
                        return _call(*args, **kwargs)
                    finally:
                        self.query_ns += time.perf_counter_ns() - t

                setattr(obj, name, measured)
                self.installed.append((obj, name, call))

        def observation(agent):
            self.active_query = True
            try:
                return original(agent)
            finally:
                self.active_query = False

        self.original_observation = observation

    def setup(self, *args):
        super().setup(*args)
        self.initial_cpu = self.cpu()

    def cpu(self):
        observations = {}
        for label, p in [("python", self.parent), ("sumo", self.sumo)]:
            try:
                observations[label] = sum(p.cpu_times()[:2]) if p else None
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                observations[label] = None
        return observations

    def cycle(self, *args):
        self.query_ns = 0
        count = len(self.rows)
        result = super().cycle(*args)
        if len(self.rows) > count:
            row = self.rows[-1]
            row["T1_observation_traci_ns"] = self.query_ns
            row["T2_feature_and_query_overhead_ns"] = (
                row["query_observation_ns"] - self.query_ns
            )
            need(
                row["T2_feature_and_query_overhead_ns"] >= 0,
                "Observation timing subtraction drift",
            )
        return result

    def capture_memory(self):
        super().capture_memory()
        final = self.cpu()
        self.cpu_s = {
            k: final[k] - initial
            if final[k] is not None and initial is not None
            else None
            for k, initial in self.initial_cpu.items()
        }

    def restore(self):
        for obj, name, call in self.installed:
            setattr(obj, name, call)
        super().restore()

    def save(self, smoke):
        data = super().save(smoke)
        fields = ("T1_observation_traci_ns", "T2_feature_and_query_overhead_ns", *DIMS)
        data["cpu_s"] = self.cpu_s
        data["timing_fields"] = {}
        for name in fields:
            values = np.array([r[name] / 1e6 for r in self.rows])
            data["timing_fields"][name] = {
                "mean_ms": float(values.mean()),
                "sd_ms": float(values.std(ddof=1)),
                "median_ms": float(np.median(values)),
                "p95_ms": float(np.quantile(values, 0.95)),
                "p99_ms": float(np.quantile(values, 0.99)),
                "maximum_ms": float(values.max()),
            }
        return data
