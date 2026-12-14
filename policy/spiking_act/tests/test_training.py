from contextlib import nullcontext
import copy
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn
import yaml

from policy.common import masked_l1
from policy.spiking_act.train import StepBatches, backward_microbatches
from policy.spiking_act.select import selection_key
from policy.common import REPO_ROOT


def test_microbatch_gradients_equal_full_batch_with_unequal_padding():
    class Toy(nn.Module):
        kl_weight = 10.0

        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 8)

        def loss_terms(self, batch):
            pred = self.linear(batch["qpos"])[:, None].expand_as(batch["action"])
            return masked_l1(pred, batch["action"], batch["is_pad"]), pred[:, 0].square().mean()

        def reset(self):
            pass

    torch.manual_seed(9)
    full = Toy()
    micro = copy.deepcopy(full)
    batch = dict(qpos=torch.randn(3, 8), action=torch.randn(3, 40, 8),
                 is_pad=torch.arange(40)[None] >= torch.tensor([40, 1, 13])[:, None])
    l1, kl = full.loss_terms(batch)
    (l1 + full.kl_weight * kl).backward()
    metrics = backward_microbatches(micro, batch, 1, nullcontext, lambda loss: loss.backward())
    for full_p, micro_p in zip(full.parameters(), micro.parameters()):
        torch.testing.assert_close(full_p.grad, micro_p.grad)
    assert metrics["l1"] == pytest.approx(float(l1.detach()), rel=1e-6)
    assert metrics["kl"] == pytest.approx(float(kl.detach()), rel=1e-6)


def test_sampler_resume_preserves_remaining_batches_across_epochs():
    all_batches = list(StepBatches(19, 8, 3, 0, 10))
    assert list(StepBatches(19, 8, 3, 4, 10)) == all_batches[4:]
    assert len(set(all_batches[0] + all_batches[1])) == 16


def test_checkpoint_selection_uses_success_then_distance():
    candidates = [
        dict(step=1000, summary=dict(success_rate=0.7, final_xy_dist_median=0.001)),
        dict(step=2000, summary=dict(success_rate=0.8, final_xy_dist_median=0.03)),
        dict(step=3000, summary=dict(success_rate=0.8, final_xy_dist_median=0.02)),
    ]
    assert min(candidates, key=selection_key)["step"] == 3000


@pytest.mark.skipif(not (REPO_ROOT / "data/episodes/episode_000000.hdf5").exists(), reason="needs supplied episodes")
def test_training_cli_config_and_exact_resume(tmp_path):
    cfg = yaml.safe_load((REPO_ROOT / "policy/spiking_act/configs/encoder.yaml").read_text())
    cfg["policy"].update(hidden_dim=32, nheads=4, dim_feedforward=64, enc_layers=1, latent_dim=4,
                         pretrained_backbone=False, dropout=0.1)
    cfg["policy"]["encoder"]["T"] = 2
    cfg["train"].update(batch_size=1, val_batches=1, val_every=10, ckpt_every=10, log_every=1)
    cfg_file = tmp_path / "tiny.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg))
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    def train(out, steps, resume=False):
        cmd = [sys.executable, "-m", "policy.spiking_act.train", "--config", str(cfg_file), "--out", str(out),
               "--steps", str(steps), "--num-episodes", "1", "--workers", "0", "--threads", "2", "--device", "cpu"]
        if resume:
            cmd += ["--resume"]
        result = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        return torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    resumed_dir, full_dir = tmp_path / "resumed", tmp_path / "full"
    first = train(resumed_dir, 1)
    assert first["config"]["meta"]["torch_version"] == str(torch.__version__)
    del first
    resumed = train(resumed_dir, 2, resume=True)
    full = train(full_dir, 2)
    assert resumed["step"] == full["step"] == 2
    for key in full["model"]:
        assert torch.equal(resumed["model"][key], full["model"][key]), key
