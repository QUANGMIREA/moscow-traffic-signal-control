import gzip
import importlib.util
import math
import xml.etree.ElementTree as ET
from pathlib import Path

from records import ROOT, need

NET = ROOT / "data/moscow.net.xml.gz"
ADDITIONAL7 = ROOT / "data/signals_7.add.xml"
TLS = {
    "A2": "267758239",
    "A3": "267758240",
    "A4": "410985382",
    "A5": "267758015",
    "A6": "267758016",
    "A7": "267758014",
    "A8": "410992738",
}
AGENTS = tuple(TLS)
OBS = 40


def topology(path=NET):
    with gzip.open(path, "rb") as f:
        r = ET.parse(f).getroot()
    junctions = {
        j.get("id"): (float(j.get("x")), float(j.get("y")))
        for j in r.findall("junction")
    }
    result = {}
    for a, t in TLS.items():
        logics = [l for l in r.findall("tlLogic") if l.get("id") == t]
        need(len(logics) == 1, "Expected one original program " + t)
        phases = logics[0].findall("phase")
        states = [p.get("state") for p in phases]
        need(
            len(states) == 4
            and all("y" in states[i] for i in (1, 3))
            and all("y" not in states[i] for i in (0, 2)),
            "Incompatible phases " + t,
        )
        cs = [c for c in r.findall("connection") if c.get("tl") == t]
        links = [
            (
                int(c.get("linkIndex")),
                c.get("from") + "_" + c.get("fromLane"),
                c.get("to") + "_" + c.get("toLane"),
            )
            for c in cs
        ]
        need(links and max(i for i, _, _ in links) < len(states[0]), "Link index")
        ins = sorted({u for _, u, _ in links})
        need(1 <= len(ins) <= 5, "Lane count")
        pairs = {
            str(i): sorted({(u, v) for j, u, v in links if states[i][j] in "Gg"})
            for i in (0, 2)
        }
        need(all(pairs.values()), "Empty green movement")
        xy = junctions[t]
        neighbors = sorted(
            (b for b in TLS if b != a),
            key=lambda b: (math.dist(xy, junctions[TLS[b]]), b),
        )[:2]
        result[a] = {
            "tls": t,
            "states": states,
            "yellow": [float(phases[i].get("duration")) for i in (1, 3)],
            "xy": list(xy),
            "neighbors": neighbors,
            "incoming": ins,
            "phase_pairs": {k: [list(p) for p in v] for k, v in pairs.items()},
            "outgoing": sorted({v for ps in pairs.values() for _, v in ps}),
        }
    return result


def make_env(path, trip, top, add, neighbor=True, horizon=4200):
    import numpy as np
    from gymnasium import spaces

    spec = importlib.util.spec_from_file_location(
        "_isolated_7tls_env", ROOT / "src" / "signal_environment.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.TLS = TLS.copy()
    mod.EXPECTED_STATES = {a: t["states"] for a, t in top.items()}
    mod.ADDITIONAL = Path(add)

    class Expanded(mod.MoscowTLSParallelEnv):
        def __init__(self):
            super().__init__(
                episode_seconds=horizon,
                decision_interval=5,
                demand_scale=4.0,
                min_green=10,
                max_green=30,
                route_file=path,
                tripinfo_output=trip,
                include_neighbor_obs=neighbor,
                pressure_beta=0.0,
                enforce_action_masks=True,
            )
            self.obs_size = OBS
            self.observation_spaces = {
                a: spaces.Box(0.0, np.inf, (OBS,), dtype=np.float32) for a in AGENTS
            }
            self.dc = {}

        def reset(self, *a, **kw):
            self.dc = {}
            return super().reset(*a, **kw)

    return Expanded()


def mp_action(env, a, top, cap):
    import traci

    mask = env.action_masks(a)
    if not mask[1]:
        return 0
    if not mask[0]:
        return 1
    p = env.tracker[a]["phase"]
    pairs = top[a]["phase_pairs"]
    lanes = {l for ps in pairs.values() for pair in ps for l in pair}
    for l in lanes:
        if l not in cap:
            cap[l] = max(1.0, traci.lane.getLength(l) / 7.5)
    n = {l: traci.lane.getLastStepVehicleNumber(l) / cap[l] for l in lanes}
    score = lambda k: sum(n[u] - n[v] for u, v in pairs[str(k)])
    return int(score(2 if p == 0 else 0) > score(p) + 0.20)
