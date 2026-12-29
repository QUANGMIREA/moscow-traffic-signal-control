import numpy as np
import torch
from torch import nn

from records import need

METHODS = ("Q-learning-QN", "DQN-QN")
SEEDS = (11, 22, 33, 44, 55)
AGENTS = ("A2", "A3", "A4")
STEPS = 57600
GAMMA = 0.99
HYPER = {
    "gamma": GAMMA,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay_transitions": 23040,
    "tabular_alpha": 0.1,
    "queue_bins": [0.05, 0.2, 0.5],
    "elapsed_bins": [1 / 3, 2 / 3],
    "dqn_lr": 0.0003,
    "dqn_batch": 64,
    "dqn_replay": 50000,
    "dqn_warmup": 1024,
    "dqn_update_every_decision_ticks": 4,
    "dqn_target_every_updates": 250,
    "dqn_arch": [36, 64, 64, 2],
    "dqn_grad_clip": 10.0,
    "dqn_loss": "Huber",
    "bootstrap_on_time_limit": True,
    "evaluation_tie_break": "lowest valid action index",
}


def key(o, m):

    b = lambda v: int(np.searchsorted(HYPER["queue_bins"], v, side="right"))
    e = lambda v: int(np.searchsorted(HYPER["elapsed_bins"], v, side="right"))
    local = o[:5][o[5:10] > 0.5]
    k = [
        int(np.argmax(o[15:18])),
        int(np.argmax(o[10:14])),
        e(o[14]),
        b(float(local.mean()) if len(local) else 0),
        b(float(local.max()) if len(local) else 0),
        b(o[18]),
        b(o[19]),
        b(o[20]),
        int(o[21] > 0),
    ]
    for i in (22, 29):
        k.extend(
            [
                int(o[i + 6] > 0.5),
                b(o[i]),
                int(np.argmax(o[i + 1 : i + 5])),
                e(o[i + 5]),
            ]
        )
    return tuple(k + [int(m[0]), int(m[1])])


class Tabular:
    def __init__(self):
        self.q = {}
        self.updates = 0

    def values(self, o, m):
        return self.q.get(key(o, m), np.zeros(2, dtype=np.float32))

    def predict(self, o, m):
        return np.stack([self.values(x, z) for x, z in zip(o, m)])

    def learn(self, o, m, a, r, n, nm, t):

        targets = [
            float(y) + GAMMA * float(np.max(self.values(x, z)[z]))
            for y, x, z in zip(r, n, nm)
        ]
        for x, z, u, target in zip(o, m, a, targets):
            v = self.q.setdefault(key(x, z), np.zeros(2, dtype=np.float32))
            v[u] += 0.1 * (target - v[u])
            self.updates += 1
        return None

    def save(self, p):
        keys = np.array(list(self.q), dtype=np.int16)
        vals = np.array(list(self.q.values()), dtype=np.float32)
        np.savez_compressed(p, keys=keys, values=vals)

    def load(self, p):
        with np.load(p, allow_pickle=False) as d:
            self.q = {tuple(k): v.copy() for k, v in zip(d["keys"], d["values"])}


class DQN:
    def __init__(self, seed):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed + 177)
        self.net = nn.Sequential(
            nn.Linear(36, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2)
        )
        import copy

        self.target = copy.deepcopy(self.net)
        self.target.requires_grad_(False)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=HYPER["dqn_lr"])
        cap = HYPER["dqn_replay"]
        self.o = np.zeros((cap, 36), np.float32)
        self.n = self.o.copy()
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.m = np.zeros((cap, 2), bool)
        self.total = self.updates = 0

    def predict(self, o, m):
        with torch.no_grad():
            return self.net(torch.as_tensor(o, dtype=torch.float32)).numpy()

    def learn(self, o, m, a, r, n, nm, t):
        for j in range(len(a)):
            i = self.total % len(self.a)
            self.o[i] = o[j]
            self.n[i] = n[j]
            self.a[i] = a[j]
            self.r[i] = r[j]
            self.m[i] = nm[j]
            self.total += 1
        if self.total < HYPER["dqn_warmup"] or t % 4:
            return None
        ix = self.rng.choice(min(self.total, len(self.a)), size=64, replace=False)
        pred = (
            self.net(torch.from_numpy(self.o[ix]))
            .gather(1, torch.from_numpy(self.a[ix, None]))
            .squeeze(1)
        )
        with torch.no_grad():
            nxt = (
                self.target(torch.from_numpy(self.n[ix]))
                .masked_fill(~torch.from_numpy(self.m[ix]), -torch.inf)
                .max(1)
                .values
            )
            target = torch.from_numpy(self.r[ix]) + GAMMA * nxt
        loss = nn.functional.smooth_l1_loss(pred, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.opt.step()
        self.updates += 1
        if self.updates % 250 == 0:
            self.target.load_state_dict(self.net.state_dict())
        return float(loss.item())

    def save(self, p):
        torch.save(self.net.state_dict(), p)

    def load(self, p):
        self.net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        self.net.eval()


def make(method, seed):
    return Tabular() if method == METHODS[0] else DQN(seed)


def choose(values, m, rng=None, eps=0.0):
    need(
        values.shape == m.shape
        and m.shape == (3, 2)
        and m.any(1).all()
        and np.isfinite(values).all(),
        "Invalid values/mask",
    )
    a = np.where(m, values, -np.inf).argmax(1)
    if rng is not None:
        for i in range(3):
            valid = np.flatnonzero(m[i])
            best = valid[values[i, valid] == values[i, valid].max()]
            a[i] = rng.choice(valid if rng.random() < eps else best)
    need(m[np.arange(3), a].all(), "Masked action selected")
    return a


def batch(obs):
    a = np.stack([obs[x] for x in AGENTS]).astype(np.float32)
    need(a.shape == (3, 36) and np.isfinite(a).all(), "Invalid observation")
    return a


def masks(env):
    return np.stack([env.action_masks(a) for a in AGENTS]).astype(bool)


def next_masks(env):

    import traci

    from action_masks import mask_for_phase

    now = traci.simulation.getTime()
    return np.stack(
        [
            mask_for_phase(
                env.tracker[a]["phase"],
                None
                if env.tracker[a]["green_since"] is None
                else now - env.tracker[a]["green_since"],
                10,
                30,
                5,
            )
            for a in AGENTS
        ]
    )
