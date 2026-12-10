"""Low-VRAM B trainer; preserves effective batch and the shared ACT loss/eval.

python -m policy.spiking_act.train --config policy/spiking_act/configs/encoder.yaml --out runs/snn_encoder

Use train.py on a sufficiently large GPU. This entrypoint adds FP16 and
microbatch accumulation for 4 GB devices, without changing shared files.
L1 accumulation is weighted by valid action counts; KL by sample counts.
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
import yaml
from torch.utils.data import DataLoader, Sampler, Subset

from data.dataset import Normalizer, load_stats, make_datasets
from policy.checkpoint import interface_version, save_checkpoint
from policy.common import resolve_path
from policy.registry import build_policy
from train import evaluate, git_commit, load_config, seed_everything


class StepBatches(Sampler):
    """Epoch permutations indexed by absolute update step, including on resume."""
    def __init__(self, n, batch_size, seed, start, end):
        self.n, self.batch_size, self.seed, self.start, self.end = n, batch_size, seed, start, end

    def __iter__(self):
        per_epoch = max(1, self.n // self.batch_size)
        cached_epoch, order = None, None
        for step in range(self.start, self.end):
            epoch, offset = divmod(step, per_epoch)
            if epoch != cached_epoch:
                order = torch.randperm(self.n, generator=torch.Generator().manual_seed(self.seed + epoch)).tolist()
                cached_epoch = epoch
            yield order[offset * self.batch_size:(offset + 1) * self.batch_size]

    def __len__(self):
        return self.end - self.start


def backward_microbatches(policy, batch, micro_batch_size, autocast_context, backward):
    """Backward one effective batch; weights exactly match masked_l1's denominator."""
    n = len(batch["qpos"])
    valid = (~batch["is_pad"]).sum().item()
    if valid == 0:
        raise ValueError("Effective batch has no valid action targets")
    values = dict(l1=0.0, kl=0.0, loss=0.0)
    for i in range(0, n, micro_batch_size):
        part = {k: v[i:i + micro_batch_size] for k, v in batch.items()}
        w_l1 = (~part["is_pad"]).sum().item() / valid
        w_kl = len(part["qpos"]) / n
        policy.reset()
        with autocast_context():
            l1, kl = policy.loss_terms(part)
            loss = l1 * w_l1 + policy.kl_weight * kl * w_kl
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite microbatch loss")
        backward(loss)
        values["l1"] += float(l1.detach()) * w_l1
        values["kl"] += float(kl.detach()) * w_kl
        values["loss"] += float(loss.detach())
    return values


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--num-episodes", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--micro-batch-size", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-ann", help="Optional ANN checkpoint; strict same-shaped weight initialization")
    ap.add_argument("--val-batches", type=int, help="400 fixed validation samples by default; reduce only for smoke runs")
    ap.add_argument("--log-every", type=int)
    ap.add_argument("--val-every", type=int)
    ap.add_argument("--ckpt-every", type=int)
    args = ap.parse_args()
    if args.micro_batch_size < 1 or args.workers < 0 or args.threads < 1:
        ap.error("micro-batch-size/threads must be positive; workers must be nonnegative")
    cfg = load_config(args.config)
    if args.steps is not None:
        cfg["train"]["num_steps"] = args.steps
    if args.num_episodes is not None:
        cfg["data"]["num_episodes"] = args.num_episodes
    if args.seed is not None:
        cfg["seed"] = args.seed
    for key in ("val_batches", "log_every", "val_every", "ckpt_every"):
        value = getattr(args, key)
        if value is not None:
            cfg["train"][key] = value
    tc, dc = cfg["train"], cfg["data"]
    if min(tc[k] for k in ("num_steps", "batch_size", "log_every", "val_every", "ckpt_every", "val_batches")) < 1:
        ap.error("Training counts and intervals must be positive")
    out = Path(args.out)
    if (out / "last.pt").exists() and not args.resume:
        ap.error("Output already has last.pt; use --resume or a new --out")
    if args.resume and not (out / "last.pt").exists():
        ap.error("--resume requires out/last.pt")
    if args.resume and args.init_ann:
        ap.error("Use either --resume or --init-ann")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    seed_everything(int(cfg["seed"]))
    dev = torch.device(args.device)
    amp = args.precision == "fp16" and dev.type == "cuda"
    cfg["train"].update(micro_batch_size=args.micro_batch_size, precision="fp16" if amp else "fp32",
                        num_workers=args.workers, sampler="epoch permutations indexed by update step")
    cfg["meta"] = dict(interface_version=interface_version(), git_commit=git_commit(), config_file=args.config,
                       trainer="policy.spiking_act.train", device=str(dev),
                       lif_cuda_implementation=os.environ.get("SJ_LIF_CUDA_IMPLEMENTATION", "auto"),
                       torch_version=str(torch.__version__), spikingjelly_version=importlib.metadata.version("spikingjelly"),
                       gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else None)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    policy = build_policy(cfg).to(dev)
    if args.init_ann:
        ann = torch.load(args.init_ann, map_location="cpu", weights_only=False)
        if str(ann["interface_version"]) != interface_version():
            ap.error("ANN checkpoint interface_version differs")
        policy.load_state_dict(ann["model"], strict=True)
        cfg["meta"]["init_ann"] = dict(path=str(Path(args.init_ann).resolve()), step=ann["step"])
        del ann
    opt = torch.optim.AdamW(policy.param_groups(tc["lr"], tc["lr_backbone"], tc["weight_decay"]), foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024.0)
    step, best = 0, math.inf
    if args.resume:
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        # Refuse silently changing the experiment architecture/data/seed on resume.
        for key in ("policy", "data", "seed"):
            if cfg[key] != ck["config"][key]:
                ap.error(f"--resume {key} differs from checkpoint")
        for key in ("lr", "lr_backbone", "weight_decay", "batch_size", "kl_weight", "micro_batch_size",
                    "precision", "sampler", "grad_clip"):
            if tc.get(key) != ck["config"]["train"].get(key):
                ap.error(f"--resume train.{key} differs from checkpoint")
        policy.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step = ck["step"]
        best = ck["metrics"].get("best_val_l1_infer", math.inf)
        state = ck["metrics"].get("training_state", {})
        if state:
            scaler.load_state_dict(state["scaler"])
            torch.set_rng_state(state["torch_rng"])
            np.random.set_state(state["numpy_rng"])
            random.setstate(state["python_rng"])
            if dev.type == "cuda":
                torch.cuda.set_rng_state_all(state["cuda_rng"])
        del ck
    if step >= tc["num_steps"]:
        ap.error("Checkpoint already reached requested steps")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    train_ds, val_ds = make_datasets(policy.chunk_size, dc["num_episodes"], dc["episodes_dir"], dc["splits"])
    batches = StepBatches(len(train_ds), tc["batch_size"], int(cfg["seed"]), step, tc["num_steps"])
    loader = DataLoader(train_ds, batch_sampler=batches, num_workers=args.workers,
                        persistent_workers=args.workers > 0, pin_memory=dev.type == "cuda",
                        generator=torch.Generator().manual_seed(int(cfg["seed"])))
    nval = min(len(val_ds), tc["val_batches"] * tc["batch_size"])
    ids = sorted(np.random.default_rng(0).choice(len(val_ds), nval, replace=False).tolist())
    val_loader = DataLoader(Subset(val_ds, ids), batch_size=args.micro_batch_size, num_workers=args.workers,
                            pin_memory=dev.type == "cuda", generator=torch.Generator().manual_seed(0))
    norm = Normalizer(load_stats(resolve_path(dc["stats"])))

    def save(path):
        policy.reset()
        state = dict(scaler=scaler.state_dict(), torch_rng=torch.get_rng_state(),
                     numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                     cuda_rng=torch.cuda.get_rng_state_all() if dev.type == "cuda" else [])
        save_checkpoint(path, policy, cfg, step, dict(best_val_l1_infer=best, training_state=state), optimizer=opt)

    def autocast():
        return torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    log = open(out / "metrics.jsonl", "a", buffering=1)
    def record(rec):
        log.write(json.dumps(rec) + "\n")
        print(rec, flush=True)

    print(f"{out}: train {len(train_ds.ids)} ep; effective batch {tc['batch_size']}; microbatch {args.micro_batch_size}; "
          f"{cfg['train']['precision']}; {dev}; step {step}/{tc['num_steps']}", flush=True)
    policy.train()
    acc, nacc, t0 = dict(loss=0.0, l1=0.0, kl=0.0), 0, time.monotonic()
    try:
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            values = backward_microbatches(policy, batch, args.micro_batch_size, autocast,
                                            lambda loss: scaler.scale(loss).backward())
            if tc.get("grad_clip"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(policy.parameters(), tc["grad_clip"])
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            step += 1
            for key in acc:
                acc[key] += values[key]
            nacc += 1
            if step % tc["log_every"] == 0 or step == tc["num_steps"]:
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                record(dict(step=step, split="train", **{k: v / nacc for k, v in acc.items()},
                            sec_per_step=(time.monotonic() - t0) / nacc, amp_scale=scaler.get_scale(),
                            peak_memory_mb=torch.cuda.max_memory_allocated(dev) / 1e6 if dev.type == "cuda" else None))
                acc, nacc, t0 = dict(loss=0.0, l1=0.0, kl=0.0), 0, time.monotonic()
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


if __name__ == "__main__":
    main()
