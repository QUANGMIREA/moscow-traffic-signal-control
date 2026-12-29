from collections import Counter
from itertools import product
from statistics import mean, median
from types import MethodType

import numpy as np
import traci

import records as c


def schedule(cfg, seed):
    budget = cfg["training_transitions"]
    count = 27
    routes = [c.ROOT / f"data/train/{i}.rou.xml" for i in range(51001, 51007)]
    if cfg["distribution"] == "multi":
        cells = tuple(product(routes, (2, 4, 6)))
        rng = np.random.default_rng(np.random.SeedSequence([20261208, seed]))
        order = []
        while len(order) < count:
            order.extend(cells[i] for i in rng.permutation(len(cells)))
    else:
        permutation = np.random.default_rng(seed).permutation(6)
        order = [(routes[permutation[i % 6]], 4) for i in range(count)]
    return [
        {
            "episode": ep,
            "route": c.rel(r),
            "demand_seed": int(r.name[:5]),
            "route_sha256": c.sha(r),
            "sumo_seed": 100000 * seed + ep + 1,
            "scale": x,
            "planned_transitions": min(
                720 * cfg["footprint"], budget - 720 * cfg["footprint"] * ep
            ),
        }
        for ep, (r, x) in enumerate(order[:count])
    ]


class PhaseTrace:
    def __init__(self, directory):
        self.directory = directory
        self.counts = Counter()
        self.green = []
        self.rows = []
        self.episode = -1

    def summary(self):
        if self.directory is not None:
            c.csv_write(self.directory / "switching_events.csv", self.rows)
        return {
            **{
                k: self.counts[k]
                for k in (
                    "decisions",
                    "switch_requests",
                    "valid_switch_requests",
                    "actual_switches",
                    "accepted_switches",
                    "forced_switches",
                    "phase_transitions",
                    "rejected_switches",
                )
            },
            "switch_rate_pct": 100
            * self.counts["actual_switches"]
            / self.counts["decisions"],
            "switches_per_agent_hour": self.counts["actual_switches"]
            * 720
            / self.counts["decisions"],
            "mean_green_s": mean(self.green),
            "median_green_s": median(self.green),
            "complete_green_intervals": len(self.green),
        }


def instrument(env, conf, collector, directory=None):
    """Count actual green exits once, including forced exits, and preserve the original safety manager."""
    minimum = conf.get("min_green", 10)
    weight = conf.get("lambda_switch", 0.0)
    c.need(
        env.min_green == 10 and env.max_green == 30 and env.decision_interval == 5,
        "Base signal settings drift",
    )
    env.min_green = minimum
    from network import TLS as signal_ids

    trace = PhaseTrace(directory)
    step_counts = Counter()
    control, observe, reset, step = (
        env._control_one_second,
        env._observe_phase_after_step,
        env.reset,
        env.step,
    )
    collect = collector.decision
    collector.decision = lambda _: None

    def reset_wrapper(self, *args, **kwargs):
        trace.episode += 1
        return reset(*args, **kwargs)

    def control_wrapper(self, agent, action):
        state = self.tracker[agent]
        phase, since = state["phase"], state["green_since"]
        now = traci.simulation.getTime()
        outcome = control(agent, action)
        actual = traci.trafficlight.getPhase(signal_ids[agent])
        if outcome in ("accepted_switch", "forced_max_green"):
            c.need(phase in (0, 2) and actual == phase + 1, "Switch command failed")
            duration = now - since
            c.need(minimum <= duration <= 30, "Green duration violated")
            trace.green.append(duration)
            step_counts[agent] += 1
            trace.counts["actual_switches"] += 1
            trace.counts[
                "accepted_switches"
                if outcome == "accepted_switch"
                else "forced_switches"
            ] += 1
            if directory is not None:
                trace.rows.append(
                    {
                        "episode": trace.episode,
                        "agent": agent,
                        "time_s": now,
                        "from_phase": phase,
                        "to_phase": actual,
                        "event": outcome,
                        "green_s": duration,
                        "requested_action": action,
                    }
                )
        else:
            c.need(actual == phase, "Unexpected commanded phase change")
        c.need(outcome != "rejected_min_green", "Rejected masked action")
        return outcome

    def observe_wrapper(self, agent):
        previous = self.tracker[agent]["phase"]
        observe(agent)
        new = self.tracker[agent]["phase"]
        if previous != new:
            trace.counts["phase_transitions"] += 1
            if directory is not None and previous in (1, 3):
                trace.rows.append(
                    {
                        "episode": trace.episode,
                        "agent": agent,
                        "time_s": traci.simulation.getTime(),
                        "from_phase": previous,
                        "to_phase": new,
                        "event": "automatic_transition",
                        "green_s": None,
                        "requested_action": None,
                    }
                )

    def step_wrapper(self, actions):
        step_counts.clear()
        for a, action in actions.items():
            c.need(self.action_masks(a)[action], "Invalid sampled action")
            trace.counts["decisions"] += 1
            trace.counts["switch_requests"] += int(action == 1)
            trace.counts["valid_switch_requests"] += int(action == 1)
        obs, rewards, terms, trunc, infos = step(actions)
        for a, i in infos.items():
            count = step_counts[a]
            c.need(count in (0, 1), "More than one green exit in decision")
            rewards[a] -= weight * count
            i.update(
                reward_corrected=rewards[a],
                actual_switch=count,
                switch_penalty=weight * count,
            )
            if directory is not None:
                trace.rows.append(
                    {
                        "episode": trace.episode,
                        "agent": a,
                        "time_s": i["sim_time"] - 5,
                        "from_phase": None,
                        "to_phase": None,
                        "event": "valid_decision",
                        "green_s": None,
                        "requested_action": actions[a],
                    }
                )
        collect(infos)
        collector.pending["actual_switches"] += sum(step_counts.values())
        collector.pending["switch_penalty"] += weight * sum(step_counts.values())
        return obs, rewards, terms, trunc, infos

    env.reset = MethodType(reset_wrapper, env)
    env._control_one_second = MethodType(control_wrapper, env)
    env._observe_phase_after_step = MethodType(observe_wrapper, env)
    env.step = MethodType(step_wrapper, env)
    return trace
