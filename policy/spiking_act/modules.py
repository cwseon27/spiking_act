"""Hybrid spiking encoder and ResNet, preserving ACT's module interfaces.

Each module resets at the start of an independent call, runs T single steps,
and returns the temporal mean. Backbone and encoder each run T times (not T²).
Residual streams, LayerNorm and softmax attention remain analog. Affine layers
whose inputs are signed/binary spikes carry explicit metadata for energy hooks.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from spikingjelly.activation_based import functional

from policy.act.backbone import ResNetBackbone
from policy.common import FrozenBatchNorm2d, MultiHeadAttention, make_activation, make_norm
from policy.registry import register


def time_steps(T):
    if isinstance(T, bool) or not isinstance(T, int) or T < 1:
        raise ValueError("T must be a positive integer")
    return T


def event_input(module):
    module.spiking_input = True
    return module


class SpikingAttention(MultiHeadAttention):
    """Spike-driven projections with ordinary analog softmax attention."""

    def __init__(self, d, nheads, dropout, signed_neuron):
        super().__init__(d, nheads, dropout)
        self.q_spike = make_activation(signed_neuron)
        self.k_spike = make_activation(signed_neuron)
        self.v_spike = make_activation(signed_neuron)
        self.out_spike = make_activation(signed_neuron)
        for m in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            event_input(m)

    def forward(self, q_in, k_in, v_in, key_padding_mask=None):
        q = self._split(self.q_proj(self.q_spike(q_in)))
        k = self._split(self.k_proj(self.k_spike(k_in)))
        v = self._split(self.v_proj(self.v_spike(v_in)))
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(q_in.shape[0], q_in.shape[1], self.d)
        return self.out_proj(self.out_spike(out))


class SpikingFeedForward(nn.Module):
    def __init__(self, d, dim_ff, dropout, neuron, signed_neuron):
        super().__init__()
        self.input_spike = make_activation(signed_neuron)
        self.fc1 = event_input(nn.Linear(d, dim_ff))
        self.act = make_activation(neuron)
        self.drop = nn.Dropout(dropout)
        self.fc2 = event_input(nn.Linear(dim_ff, d))

    def forward(self, x):
        return self.fc2(self.drop(self.act(self.fc1(self.input_spike(x)))))


class SpikingEncoderLayer(nn.Module):
    def __init__(self, p, neuron, signed_neuron, norm):
        super().__init__()
        d, drop = p["hidden_dim"], p.get("dropout", 0.1)
        self.self_attn = SpikingAttention(d, p["nheads"], drop, signed_neuron)
        self.ffn = SpikingFeedForward(d, p["dim_feedforward"], drop, neuron, signed_neuron)
        self.norm1, self.norm2 = make_norm(norm, d), make_norm(norm, d)
        self.drop1, self.drop2 = nn.Dropout(drop), nn.Dropout(drop)

    def forward(self, x, pos=None, key_padding_mask=None):
        q = k = x if pos is None else x + pos
        x = self.norm1(x + self.drop1(self.self_attn(q, k, x, key_padding_mask)))
        return self.norm2(x + self.drop2(self.ffn(x)))


class SpikingEncoder(nn.Module):
    def __init__(self, p, T=4, neuron="spiking_lif", signed_neuron="spiking_signed_lif", norm="layernorm"):
        super().__init__()
        self.T = time_steps(T)
        self.layers = nn.ModuleList(SpikingEncoderLayer(p, neuron, signed_neuron, norm)
                                    for _ in range(p["enc_layers"]))

    def forward(self, x, pos=None, key_padding_mask=None):
        functional.reset_net(self)
        outputs = []
        for _ in range(self.T):
            h = x
            for layer in self.layers:
                h = layer(h, pos, key_padding_mask)
            outputs.append(h)
        return torch.stack(outputs).mean(0)


class SpikingBackbone(ResNetBackbone):
    def __init__(self, hidden_dim, pretrained, T=4, neuron="spiking_lif", norm="frozen_batchnorm2d"):
        super().__init__(hidden_dim, pretrained, act=neuron, norm=norm)
        self.T = time_steps(T)
        # RGB is analog. Every later conv sees a binary activation (maxpool
        # preserves binary values), including residual downsample branches.
        for name, m in self.named_modules():
            if isinstance(m, nn.Conv2d) and name != "trunk.conv1":
                event_input(m)

    def forward(self, images):
        functional.reset_net(self)
        B, ncam = images.shape[:2]
        # The analog RGB current is constant throughout T. Its conv and frozen
        # BN can be computed once and reused without changing neuron dynamics.
        stem = self.trunk.conv1(images.flatten(0, 1))
        frozen_bn = isinstance(self.trunk.bn1, FrozenBatchNorm2d)
        if frozen_bn:
            stem = self.trunk.bn1(stem)
        outputs = []
        for _ in range(self.T):
            current = stem if frozen_bn else self.trunk.bn1(stem)
            f = self.trunk.maxpool(self.trunk.act1(current))
            f = self.trunk.layer4(self.trunk.layer3(self.trunk.layer2(self.trunk.layer1(f))))
            f = self.input_proj(f)
            D, h, w = f.shape[1:]
            tokens = f.view(B, ncam, D, h, w).permute(0, 1, 3, 4, 2).reshape(B, ncam * h * w, D)
            outputs.append(tokens)
        return torch.stack(outputs).mean(0), self._pos(ncam, h, w, images.device)


@register("encoder", "spiking_lif_transformer")
def build_spiking_encoder(pcfg, T=4, neuron="spiking_lif", signed_neuron="spiking_signed_lif", norm=None):
    return SpikingEncoder(pcfg, T, neuron, signed_neuron, norm or pcfg.get("norm", "layernorm"))


@register("backbone", "spiking_resnet18")
def build_spiking_backbone(pcfg, T=4, neuron="spiking_lif", norm=None):
    return SpikingBackbone(pcfg["hidden_dim"], pcfg.get("pretrained_backbone", True), T, neuron,
                           norm or pcfg.get("backbone_norm", "frozen_batchnorm2d"))
