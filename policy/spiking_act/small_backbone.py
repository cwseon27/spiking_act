"""Backbone-only SNN on the small ANN (hidden 256): threshold-calibrated spiking ResNet18.

Registered names
  backbone "spiking_resnet18_cal"      SpikingBackbone with per-LIF thresholds (theta) from the config
  norm     "affine_frozen_batchnorm2d" FrozenBatchNorm2d whose weight/bias are trainable (running stats fixed)

Threshold balancing (exactly equivalent to scaling weights, spikes stay {0, 1}):
  ANN       a_l = relu(z_l)
  SNN       s_l = LIF_{threshold 1}(z_l / theta_l)        (same spikes as LIF with threshold theta_l)
            mean_t(s_l) ~ a_l / theta_l, so every consumer of s_l multiplies its input by theta_l:
            conv:      conv(s, W * theta_l) + b             (input stays binary for the energy counter)
            identity:  residual add of theta_l * s           (an addition; no MAC/AC)
  theta = 1 everywhere reproduces spiking_resnet18 (the colleague's backbone) exactly.
The stem conv sees analog RGB and is computed once (as in SpikingBackbone).

For distillation the module can record per-stage temporal means in ANN units
(theta of the stage's last LIF x firing rate) in `self.stage_means` when `self.record_stages` is True.
"""
from __future__ import annotations

import torch
from torch import nn
from spikingjelly.activation_based import functional

from policy.common import FrozenBatchNorm2d
from policy.registry import register
from policy.spiking_act.modules import SpikingBackbone, time_steps
from policy.spiking_act.neurons import LIFActivation

STAGES = ("layer1", "layer2", "layer3", "layer4")


class AffineFrozenBatchNorm2d(FrozenBatchNorm2d):
    """Running mean/var stay fixed buffers; weight and bias are parameters (same state_dict keys)."""

    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__(num_features, eps)
        for k in ("weight", "bias"):
            v = self._buffers.pop(k)
            setattr(self, k, nn.Parameter(v))


register("norm", "affine_frozen_batchnorm2d")(lambda n, **kw: AffineFrozenBatchNorm2d(n, **kw))


class NormLIF(LIFActivation):
    """LIF with threshold 1 on z / theta (spikes identical to threshold theta; surrogate width relative to theta)."""

    def __init__(self, theta=1.0, **kw):
        kw = dict(kw)
        kw.pop("threshold", None)
        super().__init__(threshold=1.0, **kw)
        self.theta = float(theta)

    def forward(self, x):
        return super().forward(x / self.theta if self.theta != 1.0 else x)

    def extra_repr(self):
        return f"theta={self.theta:.4g}"


class ScaledInputConv2d(nn.Conv2d):
    """conv(theta * s) computed as conv(s, theta * W) + b: the module input (seen by hooks) stays binary."""

    in_scale = 1.0

    def forward(self, x):
        if self.in_scale == 1.0:
            return super().forward(x)
        return self._conv_forward(x, self.weight * self.in_scale, self.bias)


def _scaled_block_forward(self, x):
    idt = x * self.idt_scale if self.downsample is None else self.downsample(x)
    out = self.act1(self.bn1(self.conv1(x)))
    out = self.bn2(self.conv2(out))
    return self.act2(out + idt)


def lif_sites(trunk):
    """17 LIF sites in forward order: (name, parent module, attribute)."""
    sites = [("trunk.act1", trunk, "act1")]
    for li in range(1, 5):
        for bi, blk in enumerate(getattr(trunk, f"layer{li}")):
            for a in ("act1", "act2"):
                sites.append((f"trunk.layer{li}.{bi}.{a}", blk, a))
    return sites


class CalibratedSpikingBackbone(SpikingBackbone):
    def __init__(self, hidden_dim, pretrained, T=4, neuron="spiking_lif", norm="frozen_batchnorm2d",
                 thresholds=None):
        super().__init__(hidden_dim, pretrained, T, neuron, norm)
        thresholds = dict(thresholds or {})
        nkw = dict(neuron) if isinstance(neuron, dict) else {"name": neuron}
        if nkw.pop("name", "spiking_lif") != "spiking_lif":
            raise ValueError("spiking_resnet18_cal supports spiking_lif only")
        nkw.pop("threshold", None)
        t = self.trunk
        sites = lif_sites(t)
        names = [s[0] for s in sites]
        unknown = set(thresholds) - set(names)
        if unknown:
            raise ValueError(f"unknown threshold sites: {sorted(unknown)}")
        self.thetas = {}
        for name, parent, attr in sites:
            theta = float(thresholds.get(name, 1.0))
            if not theta > 0:
                raise ValueError(f"{name}: theta must be > 0")
            setattr(parent, attr, NormLIF(theta, **nkw))
            self.thetas[name] = theta
        # Consumers of each LIF output get its theta.
        blocks = [b for li in range(1, 5) for b in getattr(t, f"layer{li}")]
        prev = self.thetas["trunk.act1"]
        for li in range(1, 5):
            for bi, blk in enumerate(getattr(t, f"layer{li}")):
                self._scale_conv(blk.conv1, prev)
                if blk.downsample is None:
                    blk.idt_scale = prev
                else:
                    self._scale_conv(blk.downsample[0], prev)
                    blk.idt_scale = 1.0
                blk.forward = _scaled_block_forward.__get__(blk)
                self._scale_conv(blk.conv2, self.thetas[f"trunk.layer{li}.{bi}.act1"])
                prev = self.thetas[f"trunk.layer{li}.{bi}.act2"]
        self._scale_conv(self.input_proj, prev)
        assert len(blocks) == 8
        self.stage_theta = {f"layer{li}": self.thetas[f"trunk.layer{li}.1.act2"] for li in range(1, 5)}
        self.record_stages = False
        self.stage_means = None

    @staticmethod
    def _scale_conv(conv, theta):
        conv.__class__ = ScaledInputConv2d
        conv.in_scale = float(theta)

    def forward(self, images):
        functional.reset_net(self)
        B, ncam = images.shape[:2]
        stem = self.trunk.conv1(images.flatten(0, 1))
        frozen_bn = isinstance(self.trunk.bn1, FrozenBatchNorm2d)
        if frozen_bn:
            stem = self.trunk.bn1(stem)
        outputs = []
        rec = {s: 0.0 for s in STAGES} if self.record_stages else None
        for _ in range(self.T):
            current = stem if frozen_bn else self.trunk.bn1(stem)
            f = self.trunk.maxpool(self.trunk.act1(current))
            for s in STAGES:
                f = getattr(self.trunk, s)(f)
                if rec is not None:
                    rec[s] = rec[s] + f
            f = self.input_proj(f)
            D, h, w = f.shape[1:]
            outputs.append(f.view(B, ncam, D, h, w).permute(0, 1, 3, 4, 2).reshape(B, ncam * h * w, D))
        if rec is not None:
            self.stage_means = {s: rec[s] * (self.stage_theta[s] / self.T) for s in STAGES}
        return torch.stack(outputs).mean(0), self._pos(ncam, h, w, images.device)


@register("backbone", "spiking_resnet18_cal")
def build_calibrated_backbone(pcfg, T=4, neuron="spiking_lif", norm=None, thresholds=None):
    return CalibratedSpikingBackbone(pcfg["hidden_dim"], pcfg.get("pretrained_backbone", True), time_steps(T),
                                     neuron, norm or pcfg.get("backbone_norm", "frozen_batchnorm2d"), thresholds)
