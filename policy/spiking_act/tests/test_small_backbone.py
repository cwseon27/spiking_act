"""spiking_resnet18_cal / affine_frozen_batchnorm2d (작은 backbone-only 실험)."""
import copy

import pytest
import torch

pytest.importorskip("spikingjelly")

from energy.profile import OperationCounter  # noqa: E402
from policy.common import make_norm  # noqa: E402
from policy.registry import build_policy  # noqa: E402
from policy.spiking_act.neurons import LIFActivation  # noqa: E402
from policy.spiking_act.small_backbone import NormLIF, lif_sites  # noqa: E402

NEURON = {"name": "spiking_lif", "tau": 2.0, "threshold": 1.0, "decay_input": False, "detach_reset": True}


def cfg(backbone, norm="frozen_batchnorm2d"):
    return {"seed": 0, "policy": {
        "name": "spiking_act", "backbone": backbone, "encoder": "transformer", "decoder": "transformer",
        "head": "linear", "cvae_encoder": "transformer", "hidden_dim": 64, "nheads": 4, "dim_feedforward": 128,
        "enc_layers": 1, "dec_layers": 1, "latent_dim": 8, "chunk_size": 4, "dropout": 0.0, "activation": "relu",
        "norm": "layernorm", "backbone_norm": norm, "pretrained_backbone": False},
        "train": {"kl_weight": 10.0}, "data": {"stats": "data/dataset_stats.json"}}


def images():
    return torch.rand(2, 2, 3, 64, 96, generator=torch.Generator().manual_seed(0)) * 4 - 2


def test_theta_one_equals_spiking_resnet18():
    torch.manual_seed(0)
    a = build_policy(cfg({"name": "spiking_resnet18", "T": 4, "neuron": NEURON})).eval()
    b = build_policy(cfg({"name": "spiking_resnet18_cal", "T": 4, "neuron": NEURON})).eval()
    b.load_state_dict(a.state_dict(), strict=True)
    with torch.no_grad():
        ta, _ = a.backbone(images())
        tb, _ = b.backbone(images())
    assert torch.equal(ta, tb)


def test_norm_lif_matches_threshold_theta():
    x = torch.rand(4, 1000, generator=torch.Generator().manual_seed(1)) * 6
    for theta in (0.3, 1.7, 14.0):
        ref, nl = LIFActivation(threshold=theta), NormLIF(theta)
        for t in range(4):
            assert torch.equal(ref(x[t]), nl(x[t]))


def test_threshold_balancing_is_weight_scaling():
    """theta 보정 backbone == (theta=1 LIF + 입력을 theta로 나누고 소비자에서 theta를 곱한) 수식과 같다: T=1 단일 블록 검사."""
    torch.manual_seed(0)
    thr = {n: 0.5 + 0.1 * i for i, (n, _, _) in enumerate(
        lif_sites(build_policy(cfg({"name": "spiking_resnet18_cal", "T": 1, "neuron": NEURON})).backbone.trunk))}
    p = build_policy(cfg({"name": "spiking_resnet18_cal", "T": 2, "neuron": NEURON, "thresholds": thr})).eval()
    t = p.backbone.trunk
    assert t.layer1[0].conv1.in_scale == thr["trunk.act1"] and t.layer1[0].idt_scale == thr["trunk.act1"]
    assert t.layer2[0].downsample[0].in_scale == thr["trunk.layer1.1.act2"] and t.layer2[0].idt_scale == 1.0
    assert t.layer3[1].conv2.in_scale == thr["trunk.layer3.1.act1"]
    assert p.backbone.input_proj.in_scale == thr["trunk.layer4.1.act2"]
    with OperationCounter(p) as c:          # 이벤트 입력이 {0,1}이 아니면 ValueError
        with torch.no_grad():
            p.backbone(images())
    rep = c.report(1)
    assert rep["modules"]["backbone"]["synaptic_ac"] > 0


def test_affine_frozen_bn_trainable_and_same_keys():
    bn = make_norm("affine_frozen_batchnorm2d", 8)
    fz = make_norm("frozen_batchnorm2d", 8)
    assert set(bn.state_dict()) == set(fz.state_dict())
    assert {n for n, _ in bn.named_parameters()} == {"weight", "bias"}
    bn.load_state_dict(fz.state_dict(), strict=True)
    x = torch.randn(2, 8, 3, 3)
    assert torch.allclose(bn(x), fz(x))
    a = build_policy(cfg({"name": "spiking_resnet18_cal", "T": 2, "neuron": NEURON}, "affine_frozen_batchnorm2d"))
    names = [n for n, q in a.backbone.named_parameters() if q.requires_grad and ("bn" in n or "downsample.1" in n)]
    assert len(names) == 2 * 20      # stem 1 + 블록 8 x 2 + downsample 3 = 20개 BN x (weight, bias)
    b = build_policy(cfg({"name": "spiking_resnet18_cal", "T": 2, "neuron": NEURON}))
    a.load_state_dict(copy.deepcopy(b.state_dict()), strict=True)
