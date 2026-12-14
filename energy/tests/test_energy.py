"""Arithmetic checks independent of learned weights or claimed energy savings."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from energy.profile import OperationCounter, profile_policy
from policy.common import MultiHeadAttention


def test_dense_mac_agrees_with_pytorch_flop_counter():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)
            self.fc = nn.Linear(4, 8)
            self.attn = MultiHeadAttention(8, 2)

        def forward(self, x):
            x = self.fc(self.conv(x).flatten(2).transpose(1, 2))
            return self.attn(x, x, x)

    m, x = Model().eval(), torch.randn(2, 3, 5, 6)
    with torch.no_grad(), OperationCounter(m) as count, FlopCounterMode(display=False) as flops:
        m(x)
    report = count.report()
    assert report["total"]["analog_mac"] == flops.get_total_flops() // 2
    assert report["total"]["synaptic_ac"] == 0
    assert report["total"]["energy_mj"] == pytest.approx(flops.get_total_flops() / 2 * 4.6e-9)


@pytest.mark.parametrize("groups,dilation,stride", [(1, 1, 1), (2, 1, 2), (2, 2, 1)])
def test_event_conv_counts_actual_fanouts(groups, dilation, stride):
    conv = nn.Conv2d(2, 4, 3, padding=1, groups=groups, dilation=dilation, stride=stride, bias=False)
    conv.spiking_input = True
    x = torch.zeros(1, 2, 6, 7)
    x[0, 0, 0, 0], x[0, 1, 2, 3] = -1, 1
    expected = F.conv2d(x.abs(), torch.ones_like(conv.weight), stride=stride, padding=1,
                        groups=groups, dilation=dilation).sum().item()
    with OperationCounter(conv) as count:
        conv(x)
    assert count.report()["total"]["synaptic_ac"] == expected
    assert count.report()["total"]["analog_mac"] == 0


def test_event_affine_repetition_and_nonbinary_rejection():
    m = nn.Linear(3, 5)
    m.spiking_input = True
    with OperationCounter(m) as count:
        for _ in range(4):
            m(torch.tensor([[1.0, 0.0, -1.0]]))
    r = count.report()["total"]
    assert r["dense_equivalent_mac"] == 4 * 3 * 5
    assert r["synaptic_ac"] == 4 * 2 * 5
    with pytest.raises(ValueError, match="non-event"), OperationCounter(m):
        m(torch.tensor([[0.5, 0.0, 0.0]]))
    assert not m._forward_hooks


def test_cvae_is_excluded_and_modes_restored():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(8, 8)
            self.cvae_encoder = nn.Linear(8, 8)

        def predict_chunk(self, obs):
            return self.head(obs["qpos"])

        def reset(self):
            pass

    m = Model().train()
    r = profile_policy(m, {"qpos": torch.zeros(2, 8), "images": torch.zeros(2, 1)})
    assert r["samples"] == 2 and r["total"]["analog_mac"] == 64
    assert "cvae_encoder" not in r["modules"] and m.training


def test_negative_or_empty_sample_counts_are_rejected():
    with pytest.raises(ValueError):
        OperationCounter(nn.Identity()).report(0)
