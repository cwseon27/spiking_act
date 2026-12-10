"""Surrogate-gradient LIF activations, constructed through make_activation.

Signed LIF uses two independent unipolar neurons. Its output is -1, 0 or 1;
the sign selects addition/subtraction on the assumed event-driven hardware.
Membranes are runtime state, never checkpoint buffers.
"""
from __future__ import annotations

import math

from torch import nn
from spikingjelly.activation_based import neuron, surrogate

from policy.registry import register


class LIFActivation(nn.Module):
    spike_output = True

    def __init__(self, tau=2.0, threshold=1.0, decay_input=False, detach_reset=True,
                 soft_reset=False, signed=False, surrogate_alpha=2.0):
        super().__init__()
        tau, threshold, surrogate_alpha = float(tau), float(threshold), float(surrogate_alpha)
        if not math.isfinite(tau) or tau <= 1:
            raise ValueError("LIF tau must be finite and > 1")
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("LIF threshold must be finite and > 0")
        if not math.isfinite(surrogate_alpha) or surrogate_alpha <= 0:
            raise ValueError("surrogate_alpha must be finite and > 0")
        self.signed = bool(signed)
        args = dict(tau=tau, decay_input=bool(decay_input), v_threshold=threshold,
                    v_reset=None if soft_reset else 0.0, detach_reset=bool(detach_reset),
                    surrogate_function=surrogate.ATan(alpha=surrogate_alpha), step_mode="s")
        self.positive = neuron.LIFNode(**args)
        if self.signed:
            # A separate surrogate instance and membrane for the negative branch.
            args["surrogate_function"] = surrogate.ATan(alpha=surrogate_alpha)
            self.negative = neuron.LIFNode(**args)

    def forward(self, x):
        positive = self.positive(x)
        return positive - self.negative(-x) if self.signed else positive


@register("activation", "spiking_lif")
def build_lif(**kw):
    return LIFActivation(**kw)


@register("activation", "spiking_signed_lif")
def build_signed_lif(**kw):
    return LIFActivation(**kw, signed=True)
