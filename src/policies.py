"""Load numeric policy parameters without deserializing Python objects."""

import numpy as np
import torch
from torch import nn

import value_agents
from records import need


def load_policy(path, algorithm, seed, dimensions):
    if algorithm == "Q-learning-QN":
        agent = value_agents.make(algorithm, seed)
        agent.load(path)
        return lambda obs, mask: value_agents.choose(agent.predict(obs, mask), mask)
    with np.load(path, allow_pickle=False) as archive:
        weights = {name: torch.from_numpy(archive[name]) for name in archive.files}
    if algorithm == "DQN-QN":
        agent = value_agents.make(algorithm, seed)
        agent.net.load_state_dict(weights)
        agent.net.eval()
        return lambda obs, mask: value_agents.choose(agent.predict(obs, mask), mask)
    need(algorithm == "PPO", "Expected a learned policy")
    actor = nn.Sequential(
        nn.Linear(dimensions, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, 2),
    )
    names = ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")
    for layer, name in zip(actor[::2], names, strict=True):
        layer.load_state_dict(
            {key: weights[f"{name}.{key}"] for key in ("weight", "bias")}
        )
    actor.eval()

    @torch.inference_mode()
    def choose(obs, mask):
        logits = actor(torch.as_tensor(obs, dtype=torch.float32))
        return (
            logits.masked_fill(~torch.as_tensor(mask), -1e8)
            .softmax(dim=1)
            .argmax(dim=1)
            .numpy()
        )

    return choose
