from collections import Counter

FIELDS = (
    "mean_queue_component",
    "signed_pressure",
    "absolute_pressure",
    "spill_occ",
    "spill_queue",
    "weighted_penalty",
    "reward_corrected",
)


class Collector:
    def __init__(self, trace=False):
        self.trace = trace
        self.lane_rows = []
        self.decision_rows = []
        self.total = Counter()
        self.pending = Counter()
        self.episodes = []

    def lanes(self, t, agent, lanes, samples):
        if self.trace:
            self.lane_rows.extend(
                {
                    "second": int(t),
                    "decision": (int(t) - 1) // 5,
                    "agent": agent,
                    "lane": l,
                    "occupancy_raw": occ,
                    "downstream_queue": q,
                }
                for l, (occ, q) in zip(lanes, samples, strict=True)
            )

    def decision(self, infos):
        for agent, i in infos.items():
            term = {k: i[k] for k in FIELDS}
            self.pending.update(term)
            self.pending["samples"] += 1
            self.pending["active_penalty_samples"] += int(i["weighted_penalty"] > 0.0)
            if self.trace:
                self.decision_rows.append(
                    {
                        "decision": int(i["sim_time"]) // 5 - 1,
                        "agent": agent,
                        "arrivals_5s_network": i["traffic_counts"]["arrived"],
                        "teleports_5s_network": i["traffic_counts"]["teleports"],
                        **term,
                    }
                )
        self.pending.update(infos[next(iter(infos))]["traffic_counts"])

    def flush(self, transitions, complete):
        if not self.pending["samples"]:
            return
        self.total.update(self.pending)
        self.episodes.append(
            {
                "episode": len(self.episodes),
                "transitions": transitions,
                "complete_episode": complete,
                **dict(self.pending),
            }
        )
        self.pending.clear()

    def summary(self):
        n = self.total["samples"]
        return {
            **{k: self.total[k] / n for k in FIELDS},
            "penalty_activation_rate": self.total["active_penalty_samples"] / n,
            "agent_decisions": n,
        }
