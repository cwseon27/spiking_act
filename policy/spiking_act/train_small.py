"""작은 backbone-only SNN 학습기 (B1/B2). policy/spiking_act/train.py(박사님 저사양 학습기)와 같은 절차에 세 가지를 더했다.

python -m policy.spiking_act.train_small --config CFG --out runs/small/b1 --init-ann ANN.pt --micro-batch-size 2 \
    [--gpu-mem-gb 3.2] [--distill]

같은 점: effective batch(config batch_size 8) = microbatch 누적, L1은 유효 action 수, KL은 표본 수로 가중,
  FP16 autocast + GradScaler(init 1024), AdamW(param_groups), step 인덱스 기반 epoch 순열, val/ckpt 주기, best/last 저장.
더한 것
  --gpu-mem-gb   torch.cuda.set_per_process_memory_fraction 상한 (다른 사용자와 GPU 공유)
  --init-ann     ANN 체크포인트를 strict load (LIF/affine BN은 같은 state_dict 키)
  --distill      ANN backbone(--init-ann의 trunk, 고정, eval)의 layer1~4 출력과 SNN 같은 단계의 T 평균(ANN 단위:
                 theta x 발화율) 사이 MSE(단계마다 원소 평균, 4단계 평균)를 lambda 가중으로 더한다.
                 lambda: 처음 --distill-calib-steps(100) step은 0으로 학습하며 L1과 MSE 평균을 재고,
                 그 뒤 lambda = mean(L1) / mean(MSE)로 고정한다 (out/distill_weight.json, metrics.jsonl에 기록).
--resume은 지원하지 않는다 (30k 학습을 한 번에 돌린다).
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Subset

from data.dataset import Normalizer, load_stats, make_datasets
from policy.act.backbone import ResNet18Trunk
from policy.checkpoint import interface_version, save_checkpoint
from policy.common import resolve_path
from policy.registry import build_policy
from policy.spiking_act.small_backbone import STAGES
from policy.spiking_act.train import StepBatches
from train import evaluate, git_commit, load_config, seed_everything


class Teacher(torch.nn.Module):
    def __init__(self, ann_state):
        super().__init__()
        self.trunk = ResNet18Trunk()
        sd = {k[len("backbone.trunk."):]: v for k, v in ann_state.items() if k.startswith("backbone.trunk.")}
        self.trunk.load_state_dict(sd, strict=True)
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, images):
        t = self.trunk
        f = t.maxpool(t.act1(t.bn1(t.conv1(images.flatten(0, 1)))))
        out = {}
        for s in STAGES:
            f = getattr(t, s)(f)
            out[s] = f
        return out


def distill_mse(student, teacher):
    return sum(F.mse_loss(student[s].float(), teacher[s].float()) for s in STAGES) / len(STAGES)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-ann", required=True)
    ap.add_argument("--micro-batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gpu-mem-gb", type=float, default=3.2)
    ap.add_argument("--distill", action="store_true")
    ap.add_argument("--distill-calib-steps", type=int, default=100)
    ap.add_argument("--steps", type=int)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.steps is not None:
        cfg["train"]["num_steps"] = args.steps
    tc, dc = cfg["train"], cfg["data"]
    out = Path(args.out)
    if (out / "last.pt").exists():
        ap.error("Output already has last.pt; use a new --out")
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda", 0)
    total = torch.cuda.get_device_properties(dev).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_gb * 1e9 / total), dev)
    torch.set_num_threads(args.threads)
    seed_everything(int(cfg["seed"]))
    amp = True
    cfg["train"].update(micro_batch_size=args.micro_batch_size, precision="fp16", num_workers=args.workers,
                        sampler="epoch permutations indexed by update step",
                        distill=dict(enabled=args.distill, stages=list(STAGES), calib_steps=args.distill_calib_steps)
                        if args.distill else dict(enabled=False))
    cfg["meta"] = dict(interface_version=interface_version(), git_commit=git_commit(), config_file=args.config,
                       trainer="policy.spiking_act.train_small", device=str(dev), gpu_mem_cap_gb=args.gpu_mem_gb,
                       lif_cuda_implementation=os.environ.get("SJ_LIF_CUDA_IMPLEMENTATION", "auto"),
                       torch_version=str(torch.__version__), spikingjelly_version=importlib.metadata.version("spikingjelly"),
                       gpu=torch.cuda.get_device_name(dev))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg["policy"]["pretrained_backbone"] = False      # 가중치는 --init-ann에서 strict load
    policy = build_policy(cfg).to(dev)
    ann = torch.load(args.init_ann, map_location="cpu", weights_only=False)
    if str(ann["interface_version"]) != interface_version():
        ap.error("ANN checkpoint interface_version differs")
    policy.load_state_dict(ann["model"], strict=True)
    cfg["meta"]["init_ann"] = dict(path=str(Path(args.init_ann).resolve()), step=ann["step"])
    teacher = Teacher(ann["model"]).to(dev) if args.distill else None
    del ann
    opt = torch.optim.AdamW(policy.param_groups(tc["lr"], tc["lr_backbone"], tc["weight_decay"]), foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024.0)
    step, best = 0, math.inf
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    train_ds, val_ds = make_datasets(policy.chunk_size, dc["num_episodes"], dc["episodes_dir"], dc["splits"])
    batches = StepBatches(len(train_ds), tc["batch_size"], int(cfg["seed"]), step, tc["num_steps"])
    loader = DataLoader(train_ds, batch_sampler=batches, num_workers=args.workers,
                        persistent_workers=args.workers > 0, pin_memory=True,
                        generator=torch.Generator().manual_seed(int(cfg["seed"])))
    nval = min(len(val_ds), tc["val_batches"] * tc["batch_size"])
    ids = sorted(np.random.default_rng(0).choice(len(val_ds), nval, replace=False).tolist())
    val_loader = DataLoader(Subset(val_ds, ids), batch_size=args.micro_batch_size, num_workers=args.workers,
                            pin_memory=True, generator=torch.Generator().manual_seed(0))
    norm = Normalizer(load_stats(resolve_path(dc["stats"])))
    lam = 0.0
    calib = dict(l1=0.0, mse=0.0, n=0)

    def save(path):
        policy.reset()
        state = dict(scaler=scaler.state_dict(), torch_rng=torch.get_rng_state(),
                     numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                     cuda_rng=torch.cuda.get_rng_state_all())
        save_checkpoint(path, policy, cfg, step, dict(best_val_l1_infer=best, distill_weight=lam, training_state=state),
                        optimizer=opt)

    def autocast():
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    def backward_effective(batch):
        n = len(batch["qpos"])
        valid = (~batch["is_pad"]).sum().item()
        values = dict(l1=0.0, kl=0.0, loss=0.0, distill=0.0)
        for i in range(0, n, args.micro_batch_size):
            part = {k: v[i:i + args.micro_batch_size] for k, v in batch.items()}
            w_l1 = (~part["is_pad"]).sum().item() / valid
            w_s = len(part["qpos"]) / n
            policy.reset()
            with autocast():
                policy.backbone.record_stages = teacher is not None
                l1, kl = policy.loss_terms(part)
                loss = l1 * w_l1 + policy.kl_weight * kl * w_s
                if teacher is not None:
                    d = distill_mse(policy.backbone.stage_means, teacher(policy._prep(part)[1]))
                    loss = loss + lam * d * w_s
                    values["distill"] += float(d.detach()) * w_s
                    policy.backbone.stage_means = None
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite microbatch loss")
            scaler.scale(loss).backward()
            values["l1"] += float(l1.detach()) * w_l1
            values["kl"] += float(kl.detach()) * w_s
            values["loss"] += float(loss.detach())
        policy.backbone.record_stages = False
        return values

    signal.signal(signal.SIGTERM, interrupt)
    log = open(out / "metrics.jsonl", "a", buffering=1)

    def record(rec):
        log.write(json.dumps(rec) + "\n")
        print(rec, flush=True)

    print(f"{out}: train {len(train_ds.ids)} ep; effective batch {tc['batch_size']}; microbatch {args.micro_batch_size}; "
          f"fp16; distill {args.distill}; cap {args.gpu_mem_gb} GB; step {step}/{tc['num_steps']}", flush=True)
    policy.train()
    acc, nacc, t0 = dict(loss=0.0, l1=0.0, kl=0.0, distill=0.0), 0, time.monotonic()
    try:
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            values = backward_effective(batch)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            step += 1
            if teacher is not None and step <= args.distill_calib_steps:
                calib["l1"] += values["l1"]
                calib["mse"] += values["distill"]
                calib["n"] += 1
                if step == args.distill_calib_steps:
                    lam = (calib["l1"] / calib["n"]) / max(calib["mse"] / calib["n"], 1e-12)
                    rec = dict(step=step, split="distill_weight", weight=lam, mean_l1=calib["l1"] / calib["n"],
                               mean_mse=calib["mse"] / calib["n"], steps=calib["n"])
                    record(rec)
                    (out / "distill_weight.json").write_text(json.dumps(rec, indent=2) + "\n")
                    cfg["train"]["distill"]["weight"] = lam
                    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
            for key in acc:
                acc[key] += values[key]
            nacc += 1
            if step % tc["log_every"] == 0 or step == tc["num_steps"]:
                torch.cuda.synchronize(dev)
                record(dict(step=step, split="train", **{k: v / nacc for k, v in acc.items()}, distill_weight=lam,
                            sec_per_step=(time.monotonic() - t0) / nacc, amp_scale=scaler.get_scale(),
                            peak_memory_mb=torch.cuda.max_memory_allocated(dev) / 1e6))
                acc, nacc, t0 = dict(loss=0.0, l1=0.0, kl=0.0, distill=0.0), 0, time.monotonic()
            if scaler.get_scale() < old_scale:
                record(dict(step=step, split="amp", optimizer_update_skipped=True))
            if step % tc["val_every"] == 0 or step == tc["num_steps"]:
                metrics = evaluate(policy, val_loader, norm)
                record(dict(step=step, split="val", **metrics))
                if metrics["l1_infer"] < best:
                    best = metrics["l1_infer"]
                    save(out / "best.pt")
            if step % tc["ckpt_every"] == 0:
                save(out / f"step_{step:06d}.pt")
                save(out / "last.pt")
    except KeyboardInterrupt:
        print(f"Interrupted; saving completed step {step}", flush=True)
    finally:
        save(out / "last.pt")
        log.close()
    print(f"Saved {out / 'last.pt'} (step {step})", flush=True)
    if step >= tc["num_steps"]:
        (out / "TRAIN_DONE").write_text(f"{step}\n")


if __name__ == "__main__":
    main()
