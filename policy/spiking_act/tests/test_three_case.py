"""Boundary contracts and launch guards for the prepared three-case suite.

All checks use CPU and synthetic tensors. No optimizer updates or experiment
training/rollouts are executed here.
"""
import copy
import json
from pathlib import Path
import sys

import pytest
import torch
import yaml
from spikingjelly.activation_based import neuron

from policy.act.transformer import TransformerEncoder, TransformerDecoder
from policy.registry import build_policy
from policy.spiking_act.modules import SpikingBackbone, SpikingEncoder
from policy.spiking_act import three_case as suite


def config(case):
    cfg = yaml.safe_load((suite.CONFIGS / f"{case}.yaml").read_text())
    cfg["policy"].update(hidden_dim=32, nheads=4, dim_feedforward=64, enc_layers=1,
                         latent_dim=4, pretrained_backbone=False, dropout=0.0)
    return cfg


@pytest.mark.parametrize("case", suite.CASES)
def test_case_scope_and_parameter_shapes(case):
    cfg = config(case)
    p = build_policy(cfg)
    assert isinstance(p.backbone, SpikingBackbone) == (case != "encoder_only")
    assert isinstance(p.encoder, SpikingEncoder) == (case != "backbone_only")
    if case == "backbone_only":
        assert isinstance(p.encoder, TransformerEncoder)
        assert not any(isinstance(n, neuron.LIFNode) for n in p.encoder.modules())
    assert isinstance(p.decoder, TransformerDecoder)
    for mod in (p.decoder, p.head, p.cvae_encoder):
        assert not any(isinstance(n, neuron.LIFNode) for n in mod.modules())
    ann_cfg = copy.deepcopy(cfg)
    ann_cfg["policy"].update(name="act", backbone="resnet18", encoder="transformer")
    ann = build_policy(ann_cfg)
    assert {n: tuple(v.shape) for n, v in p.named_parameters()} == {
        n: tuple(v.shape) for n, v in ann.named_parameters()}


@pytest.mark.parametrize("case", suite.CASES)
def test_real_token_boundaries_use_temporal_means(case):
    torch.manual_seed(8)
    p = build_policy(config(case)).eval()
    observed = dict(backbone=[], encoder_input=[], memory=[], decoder_input=[], spikes=[], projections=[], hidden=[])
    handles = [
        p.backbone.register_forward_hook(lambda m, a, out: observed["backbone"].append(out[0])),
        p.encoder.register_forward_pre_hook(lambda m, a: observed["encoder_input"].append(a[0])),
        p.encoder.register_forward_hook(lambda m, a, out: observed["memory"].append(out)),
        p.decoder.register_forward_pre_hook(lambda m, a: observed["decoder_input"].append(a[1])),
    ]
    if isinstance(p.backbone, SpikingBackbone):
        handles += [p.backbone.trunk.layer4.register_forward_hook(lambda m, a, out: observed["spikes"].append(out)),
                    p.backbone.input_proj.register_forward_hook(lambda m, a, out: observed["projections"].append(out))]
    if isinstance(p.encoder, SpikingEncoder):
        handles += [p.encoder.layers[-1].register_forward_hook(lambda m, a, out: observed["hidden"].append(out))]
    b = dict(qpos=torch.zeros(1, 8), images=torch.randint(0, 256, (1, 2, 3, 64, 80), dtype=torch.uint8))
    try:
        result = p.predict_chunk(b)
    finally:
        for h in handles:
            h.remove()
    assert result.shape == (1, 40, 8) and torch.isfinite(result).all()
    tokens, memory = observed["backbone"][0], observed["memory"][0]
    assert tokens.ndim == memory.ndim == 3 and tokens.is_floating_point() and memory.is_floating_point()
    torch.testing.assert_close(observed["encoder_input"][0][:, 2:], tokens, rtol=0, atol=0)
    torch.testing.assert_close(observed["decoder_input"][0], memory, rtol=0, atol=0)
    if isinstance(p.backbone, SpikingBackbone):
        assert len(observed["projections"]) == len(observed["spikes"]) == 4
        assert all(torch.all((s == 0) | (s == 1)) for s in observed["spikes"])
        # mean(W*s_t+b) == W*mean(s_t)+b: verifies the spike-rate boundary,
        # including bias, rather than merely checking that a mean() exists.
        projected_mean = torch.stack(observed["projections"]).mean(0)
        with torch.no_grad():
            rate_readout = p.backbone.input_proj(torch.stack(observed["spikes"]).mean(0))
        torch.testing.assert_close(projected_mean, rate_readout, rtol=1e-5, atol=1e-6)
        _, d, h, w = projected_mean.shape
        expected = projected_mean.view(1, 2, d, h, w).permute(0, 1, 3, 4, 2).reshape(1, 2*h*w, d)
        torch.testing.assert_close(tokens, expected, rtol=0, atol=0)
    if isinstance(p.encoder, SpikingEncoder):
        assert len(observed["hidden"]) == 4
        torch.testing.assert_close(memory, torch.stack(observed["hidden"]).mean(0), rtol=0, atol=0)


def test_backbone_only_full_resolution_and_gradient_crosses_ann_boundary():
    torch.manual_seed(12)
    p = build_policy(config("backbone_only"))
    # Backward only checks connectivity; no optimizer or parameter update.
    batch = dict(qpos=torch.zeros(1, 8), images=torch.randint(0, 256, (1, 2, 3, 64, 80), dtype=torch.uint8),
                 action=torch.zeros(1, 40, 8), is_pad=torch.zeros(1, 40, dtype=torch.bool))
    p(batch)["loss"].backward()
    for weight in (p.backbone.trunk.conv1.weight, p.encoder.layers[0].self_attn.q_proj.weight):
        assert weight.grad is not None and torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0
    p.zero_grad(set_to_none=True)
    p.eval()
    inputs = []
    h = p.encoder.register_forward_pre_hook(lambda m, a: inputs.append(tuple(a[0].shape)))
    obs = dict(qpos=torch.zeros(1, 8), images=torch.zeros(1, 2, 3, 240, 320, dtype=torch.uint8))
    try:
        first = p.predict_chunk(obs)
        p.reset()
        second = p.predict_chunk(obs)
    finally:
        h.remove()
    assert inputs == [(1, 162, 32), (1, 162, 32)]
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_plan_keeps_gates_before_main_and_independent_initialization(tmp_path):
    plan = suite.build_plan(tmp_path / "not_started")
    stages = plan["stages"]
    main = [i for i, s in enumerate(stages) if s["id"].startswith("main_train_")]
    gates = [i for i, s in enumerate(stages) if s["kind"] == "gate"]
    assert len(stages) == 19 and len(main) == len(gates) == 3 and max(gates) < min(main)
    for s in stages:
        if s["kind"] == "train":
            assert s["steps"] == (100000 if s["id"].startswith("main_") else 10000)
            assert "--resume" not in s["cmd"] and "--init-ann" not in s["cmd"]
    assert len({s["obs"] for s in stages if s["kind"] == "energy"}) == 1
    assert not (tmp_path / "not_started").exists()


def test_cli_default_is_plan_only(tmp_path, monkeypatch, capsys):
    out = tmp_path / "not_started"
    monkeypatch.setattr(sys, "argv", ["three_case", "--out", str(out)])
    def forbidden(*a, **kw):
        raise AssertionError("Default CLI must not execute a stage")
    monkeypatch.setattr(suite, "execute_plan", forbidden)
    suite.main()
    assert json.loads(capsys.readouterr().out)["execution_started"] is False
    assert not out.exists()


def test_backbone_only_can_reuse_prior_models_energy_observations(tmp_path):
    common = tmp_path / "prior_eval_obs.pt"
    plan = suite.build_plan(tmp_path / "backbone", cases=("backbone_only",), common_obs=common)
    assert plan["external_common_obs"] == str(common)
    energies = [s for s in plan["stages"] if s["kind"] == "energy"]
    assert len(energies) == 1 and energies[0]["obs"] == str(common)
    cmd = energies[0]["cmd"]
    assert cmd[cmd.index("--obs") + 1] == str(common)
    assert not (tmp_path / "backbone").exists()


def test_failed_third_overfit_gate_blocks_all_main_training(tmp_path, monkeypatch):
    plan = suite.build_plan(tmp_path / "suite")
    commands = []
    def simulate(cmd, **kw):
        commands.append(cmd)
        folder = Path(cmd[cmd.index("--out") + 1])
        folder.mkdir(parents=True, exist_ok=True)
        if "--steps" in cmd:
            steps = int(cmd[cmd.index("--steps") + 1])
            assert steps == 10000, "No main training may start after a gate failure"
            torch.save({"step": steps}, folder / "last.pt")
        else:
            ok = "backbone_only" not in str(folder)
            (folder / "results.json").write_text(json.dumps(dict(seeds=[0], summary=dict(episodes=1,num_success=int(ok)))))
    monkeypatch.setattr(suite.subprocess, "run", simulate)
    with pytest.raises(RuntimeError, match="Overfit seed-0 rollout failed"):
        suite.execute_plan(plan)
    assert len(commands) == 6
    assert not (Path(plan["out"]) / "encoder_only").exists()
