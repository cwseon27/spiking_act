"""Same estimator for ANN and SNN: Conv2d, Linear and attention matmul.

Only explicitly marked affine layers receiving {-1,0,1} events use ACs.
Ordinary real-valued inputs, including zero-valued ANN activations, use MACs.
Actual calls include temporal repetitions. Conv SOPs count nonzero input
fanouts exactly, including stride, dilation, groups and padding boundaries.
Normalization, softmax, bias, neuron updates, additions and memory are excluded.
"""
from __future__ import annotations

import math
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch import nn

from policy.common import MultiHeadAttention


def _row():
    return dict(calls=0, dense_equivalent_mac=0, analog_mac=0, synaptic_ac=0,
                input_events=0, input_elements=0)


def _group(name):
    prefix = name.split(".")[0]
    return prefix if prefix in ("backbone", "encoder", "decoder", "head", "cvae_encoder") else "glue"


class OperationCounter:
    def __init__(self, model):
        self.model = model
        self.layers = defaultdict(_row)
        self.spikes = defaultdict(lambda: dict(events=0, elements=0, calls=0))
        self.handles = []

    def __enter__(self):
        for name, m in self.model.named_modules():
            if isinstance(m, (nn.Conv2d, nn.Linear, MultiHeadAttention)):
                self.handles.append(m.register_forward_hook(self._op_hook(name)))
            if getattr(m, "spike_output", False):
                self.handles.append(m.register_forward_hook(self._spike_hook(name)))
        return self

    def __exit__(self, *args):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def _spike_hook(self, name):
        def hook(module, inputs, output):
            row = self.spikes[name]
            row["events"] += int(torch.count_nonzero(output))
            row["elements"] += output.numel()
            row["calls"] += 1
        return hook

    def _op_hook(self, name):
        def hook(module, inputs, output):
            row = self.layers[name]
            row["calls"] += 1
            x = inputs[0]
            if isinstance(module, MultiHeadAttention):
                # QK^T and AV are analog in both implementations.
                B, Lq = x.shape[:2]
                Lk = inputs[1].shape[1]
                mac = 2 * B * Lq * Lk * module.d
                row["dense_equivalent_mac"] += mac
                row["analog_mac"] += mac
                return
            if isinstance(module, nn.Linear):
                mac = output.numel() * module.in_features
            else:
                kh, kw = module.kernel_size
                mac = output.numel() * (module.in_channels // module.groups) * kh * kw
            row["dense_equivalent_mac"] += mac
            if not getattr(module, "spiking_input", False):
                row["analog_mac"] += mac
                return
            if not bool(((x == 0) | (x == 1) | (x == -1)).all()):
                raise ValueError(f"{name}: declared spiking input contains non-event values (use eval mode)")
            events = x.ne(0)
            row["input_events"] += int(events.sum())
            row["input_elements"] += x.numel()
            if isinstance(module, nn.Linear):
                sop = int(events.sum()) * module.out_features
            else:
                if module.padding_mode != "zeros":
                    raise ValueError("Event Conv2d currently requires zero padding")
                # All input channels have the same fanout count, including in
                # grouped convolutions. Sum channels before spatial counting.
                spatial = events.float().sum(1, keepdim=True)
                ones = torch.ones((1, 1, *module.kernel_size), device=x.device)
                windows = F.conv2d(spatial, ones, stride=module.stride, padding=module.padding,
                                   dilation=module.dilation)
                sop = int(windows.sum().round()) * (module.out_channels // module.groups)
            row["synaptic_ac"] += sop
        return hook

    def report(self, samples=1, e_mac_pj=4.6, e_ac_pj=0.9):
        if samples < 1:
            raise ValueError("At least one observation is required")
        if any(not math.isfinite(x) or x <= 0 for x in (e_mac_pj, e_ac_pj)):
            raise ValueError("Energy costs must be positive finite pJ values")
        modules = defaultdict(lambda: dict(dense_equivalent_mac=0.0, analog_mac=0.0, synaptic_ac=0.0))
        layers = {}
        for name, raw in self.layers.items():
            row = {k: v / samples for k, v in raw.items()}
            row["input_event_rate"] = raw["input_events"] / raw["input_elements"] if raw["input_elements"] else None
            row["energy_mj"] = (row["analog_mac"] * e_mac_pj + row["synaptic_ac"] * e_ac_pj) * 1e-9
            layers[name] = row
            for key in ("dense_equivalent_mac", "analog_mac", "synaptic_ac"):
                modules[_group(name)][key] += row[key]
        total = {k: sum(r[k] for r in modules.values()) for k in ("dense_equivalent_mac", "analog_mac", "synaptic_ac")}
        for row in [*modules.values(), total]:
            row["energy_mj"] = (row["analog_mac"] * e_mac_pj + row["synaptic_ac"] * e_ac_pj) * 1e-9
        rates = {name: {**row, "event_rate": row["events"] / row["elements"]} for name, row in self.spikes.items()}
        if any(_group(name) == "cvae_encoder" for name in layers):
            raise ValueError("CVAE encoder was invoked; this is not inference profiling")
        return dict(samples=samples, costs_pj=dict(mac=e_mac_pj, ac=e_ac_pj),
                    total=total, modules=dict(modules), layers=layers, firing_rates=rates,
                    method="actual-call-counts; exact nonzero event fanouts; signed events use add/subtract",
                    excluded=["normalization", "softmax", "bias", "neuron updates", "elementwise additions",
                              "memory access", "preprocessing", "environment", "cvae_encoder"],
                    interpretation="Theoretical arithmetic energy on assumed event-driven 45 nm hardware; not GPU power.")


@torch.no_grad()
def profile_policy(policy, observations, max_samples=None, e_mac_pj=4.6, e_ac_pj=0.9):
    n = len(observations["qpos"])
    if len(observations["images"]) != n:
        raise ValueError("qpos/images counts differ")
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("max_samples must be positive")
        n = min(n, max_samples)
    was_training = policy.training
    policy.eval()
    try:
        with OperationCounter(policy) as counter:
            for i in range(n):
                policy.reset()
                policy.predict_chunk({k: observations[k][i:i + 1] for k in ("qpos", "images")})
        return counter.report(n, e_mac_pj, e_ac_pj)
    finally:
        policy.reset()
        policy.train(was_training)
