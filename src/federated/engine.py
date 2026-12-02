from __future__ import annotations

import copy
import time
from collections import OrderedDict

import torch

from src.training.trainer import evaluate, train_one_epoch


def weighted_average(states, weights):
    if not states or len(states) != len(weights):
        raise ValueError("states and weights must be non-empty and have equal length")
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("aggregation weights must sum to a positive value")
    result = OrderedDict()
    for key in states[0]:
        value = states[0][key].detach().clone() * (weights[0] / total)
        for state, weight in zip(states[1:], weights[1:]):
            value += state[key].detach() * (weight / total)
        result[key] = value
    return result


class FedAdamAggregator:
    def __init__(self, beta1=0.9, beta2=0.99, tau=1e-3, eta=0.01):
        self.beta1, self.beta2, self.tau, self.eta = beta1, beta2, tau, eta
        self.m, self.v, self.round = None, None, 0

    def aggregate(self, global_state, client_states, weights):
        average = weighted_average(client_states, weights)
        self.round += 1
        if self.m is None:
            self.m = OrderedDict((k, torch.zeros_like(v, dtype=torch.float32)) for k, v in global_state.items())
            self.v = OrderedDict((k, torch.zeros_like(v, dtype=torch.float32)) for k, v in global_state.items())
        updated = OrderedDict()
        for key, global_value in global_state.items():
            delta = average[key].float() - global_value.float()
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * delta
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * delta.square()
            m_hat = self.m[key] / (1 - self.beta1**self.round)
            v_hat = self.v[key] / (1 - self.beta2**self.round)
            updated[key] = (global_value.float() + self.eta * m_hat / (v_hat.sqrt() + self.tau)).to(global_value.dtype)
        return updated


def run_round(model, client_frames, dataset_factory, optimizer_factory, criterion, device, local_epochs=1, strategy="fedavg", aggregator=None):
    global_state = copy.deepcopy(model.state_dict())
    client_states, client_weights, client_metrics = [], [], {}
    started = time.perf_counter()
    for client_id, frame in sorted(client_frames.items()):
        local_model = copy.deepcopy(model).to(device)
        loader = dataset_factory(frame, train=True)
        optimizer = optimizer_factory(local_model.parameters())
        last_metrics = {}
        for _ in range(local_epochs):
            last_metrics = train_one_epoch(local_model, loader, optimizer, criterion, device)
        client_states.append(copy.deepcopy(local_model.state_dict()))
        client_weights.append(len(frame))
        client_metrics[client_id] = {"num_examples": len(frame), "loss": last_metrics.get("loss"), "macro_f1": last_metrics.get("macro_f1")}
    if strategy == "fedavg":
        new_state = weighted_average(client_states, client_weights)
    elif strategy == "fedadam":
        aggregator = aggregator or FedAdamAggregator()
        new_state = aggregator.aggregate(global_state, client_states, client_weights)
    else:
        raise ValueError("strategy must be fedavg or fedadam")
    model.load_state_dict(new_state)
    return {"client_metrics": client_metrics, "duration_seconds": time.perf_counter() - started, "aggregator": aggregator}
