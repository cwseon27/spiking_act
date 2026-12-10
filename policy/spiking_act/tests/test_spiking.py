"""B-owned integration tests; run alongside the unchanged shared tests/."""
import copy
from pathlib import Path

import pytest
import torch
import yaml
from spikingjelly.activation_based import neuron
from spikingjelly.activation_based import functional

from policy.act.backbone import ResNetBackbone
from policy.checkpoint import load_policy, save_checkpoint
from policy.common import make_activation
from policy.registry import build_policy

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def config(case):
    cfg = yaml.safe_load((CONFIGS / f"{case}.yaml").read_text())
    cfg["policy"].update(hidden_dim=32, nheads=4, dim_feedforward=64, enc_layers=2,
                         latent_dim=4, pretrained_backbone=False, dropout=0.0)
    return cfg


def batch(B=2):
    g = torch.Generator().manual_seed(31)
    return dict(qpos=torch.randn(B, 8, generator=g),
                images=torch.randint(0, 256, (B, 2, 3, 64, 80), dtype=torch.uint8, generator=g),
                action=torch.randn(B, 40, 8, generator=g), is_pad=torch.zeros(B, 40, dtype=torch.bool))


@pytest.mark.parametrize("case", ["encoder", "encoder_backbone"])
def test_train_reset_inference_and_checkpoint(case, tmp_path):
    torch.manual_seed(0)
    cfg, b = config(case), batch()
    p = build_policy(cfg)
    out = p(b)
    assert out["loss"].ndim == 0 and torch.isfinite(out["loss"])
    out["loss"].backward()
    assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in p.parameters() if q.requires_grad)
    p.zero_grad(set_to_none=True)
    p.eval()
    first = p.predict_chunk(b)
    assert first.shape == (2, 40, 8) and torch.isfinite(first).all()
    p.predict_chunk(batch(1))  # different input and batch size must not leak state
    assert torch.equal(first, p.predict_chunk(b))
    p.reset()
    assert all(isinstance(n.v, float) for n in p.modules() if isinstance(n, neuron.LIFNode))
    ckpt = tmp_path / "test.pt"
    save_checkpoint(ckpt, p, cfg, 2)
    restored, _ = load_policy(ckpt)
    assert torch.equal(first, restored.predict_chunk(b))
    assert not any(isinstance(n, neuron.LIFNode) for n in p.cvae_encoder.modules())
    assert bool(any(isinstance(n, neuron.LIFNode) for n in p.backbone.modules())) == (case == "encoder_backbone")


def test_unchanged_ann_weights_can_initialize_both_cases():
    cfg = config("encoder")
    ann_cfg = copy.deepcopy(cfg)
    ann_cfg["policy"].update(name="act", backbone="resnet18", encoder="transformer")
    state = build_policy(ann_cfg).state_dict()
    for case in ("encoder", "encoder_backbone"):
        build_policy(config(case)).load_state_dict(state, strict=True)


def test_masked_actions_do_not_change_loss():
    p, b = build_policy(config("encoder")).eval(), batch(1)
    b["is_pad"][:, 20:] = True
    altered = copy.deepcopy(b)
    altered["action"][:, 20:] += 100
    with torch.no_grad():
        assert torch.equal(p(b)["loss"], p(altered)["loss"])


def test_full_observation_contract():
    p = build_policy(config("encoder_backbone")).eval()
    obs = dict(qpos=torch.zeros(1, 8), images=torch.zeros(1, 2, 3, 240, 320, dtype=torch.uint8))
    calls = []
    h = p.encoder.register_forward_pre_hook(lambda m, args: calls.append(args[0].shape))
    try:
        assert p.predict_chunk(obs).shape == (1, 40, 8)
    finally:
        h.remove()
    assert calls == [torch.Size((1, 162, 32))]


def test_cached_analog_stem_matches_repeated_backbone_forward_and_gradients():
    torch.manual_seed(7)
    optimized = build_policy(config("encoder_backbone")).backbone
    reference = copy.deepcopy(optimized)
    x = torch.randn(1, 2, 3, 32, 40)
    got, _ = optimized(x)
    functional.reset_net(reference)
    expected = torch.stack([ResNetBackbone.forward(reference, x)[0] for _ in range(reference.T)]).mean(0)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    got.square().mean().backward()
    expected.square().mean().backward()
    for a, b in zip(optimized.parameters(), reference.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=1e-6)


def test_lif_is_stateful_with_surrogate_gradient():
    a = make_activation({"name": "spiking_signed_lif", "threshold": 0.5})
    x = torch.tensor([-0.4, 0.4], requires_grad=True)
    first, second = a(x), a(x)
    assert torch.equal(first, torch.tensor([0.0, 0.0]))
    assert torch.equal(second, torch.tensor([-1.0, 1.0]))
    (first.sum() + second.sum()).backward()
    assert x.grad.abs().sum() > 0


@pytest.mark.parametrize("T", [0, -1, 1.5, True])
def test_invalid_timestep_is_rejected(T):
    cfg = config("encoder")
    cfg["policy"]["encoder"]["T"] = T
    with pytest.raises(ValueError, match="positive integer"):
        build_policy(cfg)
