"""정책 학습 (Phase 4). ANN/SNN 공용: 정책은 config의 policy.name으로 registry에서 만든다.

python train.py --config configs/act.yaml [--num-episodes 50] [--steps 30000] [--out runs/act]

- 데이터: data.dataset.make_datasets(K, N) = (splits train[:N], val 20개 고정). 통계는 data/dataset_stats.json.
- 기록 (out/):
    config.yaml      CLI 덮어쓰기를 반영한 전체 config
    metrics.jsonl    {"step", "split": "train"|"val", ...}. train: loss/l1/kl (log_every 평균),
                     val: loss/l1/kl (정책 forward, CVAE z = 평균) + l1_infer (predict_chunk, z = 0; 추론과 같은 경로)
    step_XXXXXX.pt   ckpt_every마다 (가중치 + config + interface_version)
    best.pt          val l1_infer가 가장 낮은 시점
    last.pt          마지막 (optimizer 포함, --resume용)
- val은 고정된 표본 val_batches x batch_size개 (seed 고정)로 계산한다.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from data.dataset import Normalizer, load_stats, make_datasets
from policy.base import Policy
from policy.checkpoint import interface_version, save_checkpoint
from policy.common import masked_l1, resolve_path
from policy.registry import build_policy

TRAIN_DEFAULTS = {"log_every": 100, "val_every": 1000, "val_batches": 50, "num_workers": 8, "grad_clip": None}


def load_config(path: str | Path, args=None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["train"] = {**TRAIN_DEFAULTS, **cfg.get("train", {})}
    if args is not None:
        if args.num_episodes is not None:
            cfg["data"]["num_episodes"] = args.num_episodes
        if args.steps is not None:
            cfg["train"]["num_steps"] = args.steps
        for k in ("ckpt_every", "val_every", "log_every", "num_workers", "batch_size"):
            if getattr(args, k, None) is not None:
                cfg["train"][k] = getattr(args, k)
        if args.seed is not None:
            cfg["seed"] = args.seed
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def infinite(loader):
    while True:
        yield from loader


@torch.no_grad()
def evaluate(policy: Policy, loader, norm: Normalizer) -> dict:
    """val: forward의 loss 항목들 + predict_chunk 경로(추론과 같음)의 정규화 L1 (l1_infer, 정책 종류와 무관하게 같은 계산)."""
    was_training = policy.training
    policy.eval()
    sums, n = {}, 0
    for b in loader:
        policy.reset()
        out = policy(b)
        policy.reset()
        pred = policy.predict_chunk({"qpos": b["qpos"], "images": b["images"]})
        act, is_pad = b["action"].to(pred.device), b["is_pad"].to(pred.device)
        out["l1_infer"] = masked_l1(norm.normalize("action", pred), norm.normalize("action", act), is_pad)
        out["l1_infer_rad"] = masked_l1(pred[..., :7], act[..., :7], is_pad)   # 팔 관절 원시 단위 (rad)
        for k, v in out.items():
            sums[k] = sums.get(k, 0.0) + float(v) * len(b["qpos"])
        n += len(b["qpos"])
    policy.train(was_training)
    return {k: v / n for k, v in sums.items()}


def git_commit() -> str | None:
    import subprocess

    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--num-episodes", type=int, default=None, help="train[:N] (기본: config data.num_episodes)")
    ap.add_argument("--steps", type=int, default=None, help="학습 step 수 (기본: config train.num_steps)")
    ap.add_argument("--out", default=None, help="기본 runs/<config 이름>_n<N>")
    ap.add_argument("--ckpt-every", dest="ckpt_every", type=int, default=None)
    ap.add_argument("--val-every", dest="val_every", type=int, default=None)
    ap.add_argument("--log-every", dest="log_every", type=int, default=None)
    ap.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    ap.add_argument("--workers", dest="num_workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true", help="out/last.pt에서 이어서 학습")
    args = ap.parse_args()

    cfg = load_config(args.config, args)
    tc, dc = cfg["train"], cfg["data"]
    out = Path(args.out or f"runs/{Path(args.config).stem}_n{dc['num_episodes']}")
    out.mkdir(parents=True, exist_ok=True)
    cfg["meta"] = {"interface_version": interface_version(), "git_commit": git_commit(), "config_file": str(args.config)}
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    seed_everything(int(cfg["seed"]))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    K = int(cfg["policy"]["chunk_size"])
    train_ds, val_ds = make_datasets(K, dc["num_episodes"], dc["episodes_dir"], dc["splits"])
    rng = np.random.default_rng(0)
    nval = min(len(val_ds), tc["val_batches"] * tc["batch_size"])
    val_sub = Subset(val_ds, sorted(rng.choice(len(val_ds), nval, replace=False).tolist()))
    nw = int(tc["num_workers"])
    train_dl = DataLoader(train_ds, batch_size=tc["batch_size"], shuffle=True, drop_last=len(train_ds) >= tc["batch_size"],
                          num_workers=nw, persistent_workers=nw > 0, pin_memory=True,
                          generator=torch.Generator().manual_seed(int(cfg["seed"])))
    val_dl = DataLoader(val_sub, batch_size=tc["batch_size"], shuffle=False, num_workers=min(nw, 4), pin_memory=True)
    print(f"train {len(train_ds.ids)} 에피소드 / {len(train_ds)} 샘플, val {len(val_ds.ids)} 에피소드 (표본 {nval})")

    policy = build_policy(cfg).to(args.device)
    norm = Normalizer(load_stats(resolve_path(dc["stats"])))
    groups = policy.param_groups(tc["lr"], tc["lr_backbone"], tc["weight_decay"]) if hasattr(policy, "param_groups") \
        else [{"params": [p for p in policy.parameters() if p.requires_grad], "lr": tc["lr"], "weight_decay": tc["weight_decay"]}]
    opt = torch.optim.AdamW(groups, lr=tc["lr"], weight_decay=tc["weight_decay"])
    nparam = sum(p.numel() for p in policy.parameters())
    print(f"정책 {cfg['policy']['name']}: 파라미터 {nparam / 1e6:.2f} M, device {args.device}")

    step, best = 0, math.inf
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step, best = ck["step"], ck["metrics"].get("best_val_l1_infer", math.inf)
        print(f"재개: step {step}")

    log = open(out / "metrics.jsonl", "a")

    def write(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()

    it = infinite(train_dl)
    policy.train()
    acc, nacc, t0 = {}, 0, time.time()
    total = int(tc["num_steps"])
    while step < total:
        b = next(it)
        policy.reset()
        o = policy(b)
        opt.zero_grad(set_to_none=True)
        o["loss"].backward()
        if tc.get("grad_clip"):
            torch.nn.utils.clip_grad_norm_(policy.parameters(), tc["grad_clip"])
        opt.step()
        step += 1
        for k, v in o.items():
            acc[k] = acc.get(k, 0.0) + float(v)
        nacc += 1
        if step % tc["log_every"] == 0 or step == total:
            rec = {"step": step, "split": "train", **{k: v / nacc for k, v in acc.items()},
                   "sec_per_step": (time.time() - t0) / nacc}
            write(rec)
            print(f"[{step:6d}] train " + " ".join(f"{k} {v:.4f}" for k, v in rec.items() if k not in ("step", "split")))
            acc, nacc, t0 = {}, 0, time.time()
        if step % tc["val_every"] == 0 or step == total:
            v = evaluate(policy, val_dl, norm)
            write({"step": step, "split": "val", **v})
            if v["l1_infer"] < best:
                best = v["l1_infer"]
                save_checkpoint(out / "best.pt", policy, cfg, step, {"val": v, "best_val_l1_infer": best})
            print(f"[{step:6d}] val   " + " ".join(f"{k} {x:.4f}" for k, x in v.items()) + f"  (best l1_infer {best:.4f})")
        if step % tc["ckpt_every"] == 0:
            save_checkpoint(out / f"step_{step:06d}.pt", policy, cfg, step)
    save_checkpoint(out / "last.pt", policy, cfg, step, {"best_val_l1_infer": best}, optimizer=opt)
    log.close()
    print(f"완료: {out}")


if __name__ == "__main__":
    main()
