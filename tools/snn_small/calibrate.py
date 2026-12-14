"""A단계 준비: 작은 ANN 체크포인트에서 backbone LIF 17곳의 임계값을 ANN 활성값 분포로 정하고, A2/A3 설정과 체크포인트를 만든다.

python tools/snn_small/calibrate.py --ann runs/v12/ref/.../act_small_n200_s0_step080000.pt \
    --obs runs/v12/ref/.../small_ann/obs_dump.pt --out runs/small

보정 (A3): 각 ReLU 출력(= LIF가 대신할 값)에서 양수 값만 모아 99 분위수 -> theta.
  obs_dump 200개 x 카메라 2개, 배치마다 위치별 양수 값에서 고정 시드로 최대 200,000개를 뽑아 모은 표본으로 계산.
  (snntoolbox의 robust normalization과 같은 '0이 아닌 활성값의 분위수')
출력
  <out>/calibration.json          층별 양수 비율, 분위수 (p50/p90/p95/p99/p99.9), max, 사용한 theta
  <out>/configs/a2.yaml, a3.yaml  spiking_act (backbone만 SNN), hidden 256
  <out>/a2/step_000000.pt, <out>/a3/step_000000.pt   작은 ANN 가중치 그대로 (strict load), 학습 없음
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from data.dataset import images_to_float  # noqa: E402
from policy.checkpoint import interface_version, load_policy, save_checkpoint  # noqa: E402
from policy.registry import build_policy  # noqa: E402
from policy.spiking_act.small_backbone import lif_sites  # noqa: E402

QS = (0.5, 0.9, 0.95, 0.99, 0.999)
NEURON = {"name": "spiking_lif", "tau": 2.0, "threshold": 1.0, "decay_input": False, "detach_reset": True}


def snn_config(ann_cfg, thresholds=None):
    cfg = copy.deepcopy(ann_cfg)
    cfg.pop("meta", None)
    p = cfg["policy"]
    p["name"] = "spiking_act"
    if thresholds is None:     # A2: 박사님 spiking_resnet18 그대로 (임계값 1.0)
        p["backbone"] = {"name": "spiking_resnet18", "T": 4, "neuron": dict(NEURON)}
    else:
        p["backbone"] = {"name": "spiking_resnet18_cal", "T": 4, "neuron": dict(NEURON),
                         "thresholds": {k: float(v) for k, v in thresholds.items()}}
    cfg["train"].update(num_steps=30000, ckpt_every=5000, val_every=1000, log_every=100, val_batches=50,
                        batch_size=8, lr=1e-5, lr_backbone=1e-5, weight_decay=1e-4, kl_weight=10.0, grad_clip=None)
    return cfg


def make_ckpt(cfg, ann_ck, out, note):
    c = copy.deepcopy(cfg)
    c["policy"]["pretrained_backbone"] = False          # 가중치는 아래에서 ANN 것을 strict load
    pol = build_policy(c)
    pol.load_state_dict(ann_ck["model"], strict=True)
    cfg = copy.deepcopy(cfg)
    cfg["meta"] = {"interface_version": interface_version(), "init_ann": dict(path=str(ann_ck["_path"]), step=ann_ck["step"]),
                   "note": note}
    out.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out, pol, cfg, 0, {"note": note})


def collect_thresholds(pol, images, q=0.99, per_batch=200_000, batch=8, dev="cpu", verbose=True):
    """images: uint8 (N, 2, 3, H, W). 반환 (theta dict, 층별 통계 dict). 양수 ReLU 출력의 q 분위수."""
    sites = lif_sites(pol.backbone.trunk)
    g = torch.Generator().manual_seed(0)
    pos = {n: [] for n, _, _ in sites}
    stat = {n: dict(pos=0, tot=0, max=0.0) for n, _, _ in sites}

    def hook(name):
        def f(m, i, o):
            o = o.detach().float().flatten()
            p = o[o > 0].cpu()
            s = stat[name]
            s["pos"] += p.numel()
            s["tot"] += o.numel()
            if p.numel():
                s["max"] = max(s["max"], float(p.max()))
                k = min(per_batch, p.numel())
                pos[name].append(p[torch.randperm(p.numel(), generator=g)[:k]])
        return f

    hs = [getattr(parent, attr).register_forward_hook(hook(n)) for n, parent, attr in sites]
    with torch.no_grad():
        for i in range(0, len(images), batch):
            pol.backbone(images_to_float(images[i:i + batch].to(dev)))
    for h in hs:
        h.remove()
    rows, thr = {}, {}
    for n, _, _ in sites:
        v = torch.cat(pos[n])
        qs = torch.quantile(v[torch.randperm(v.numel(), generator=g)[:16_000_000]], torch.tensor(QS))
        rows[n] = dict(positive_fraction=stat[n]["pos"] / stat[n]["tot"], max=stat[n]["max"], samples=int(v.numel()),
                       **{f"p{x * 100:g}": float(y) for x, y in zip(QS, qs)})
        thr[n] = rows[n][f"p{q * 100:g}"]
        if verbose:
            print(f"{n:24s} pos {rows[n]['positive_fraction']:.3f}  p50 {rows[n]['p50']:.3f}  p99 {rows[n]['p99']:.3f}  max {rows[n]['max']:.2f}")
    return thr, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--obs", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--q", type=float, default=0.99)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--per-batch", type=int, default=200_000)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    pol, ck = load_policy(args.ann, dev)
    ck["_path"] = Path(args.ann).resolve()
    obs = torch.load(args.obs, map_location="cpu", weights_only=True)
    thr, rows = collect_thresholds(pol, obs["images"], args.q, args.per_batch, args.batch, dev)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration.json").write_text(json.dumps(dict(
        ann=str(ck["_path"]), ann_step=ck["step"], obs=str(Path(args.obs).resolve()), images=2 * len(obs["images"]),
        method=f"theta = {args.q * 100:g} percentile of positive ReLU outputs (ANN), per LIF site; "
               f"<= {args.per_batch} positive values sampled per batch (seed 0)",
        thresholds=thr, stats=rows), indent=2) + "\n")
    ann_cfg = ck["config"]
    (args.out / "configs").mkdir(exist_ok=True)
    for name, t, note in (("a2", None, "small ANN weights, backbone ReLU -> LIF (threshold 1.0), no training"),
                          ("a3", thr, f"small ANN weights, backbone LIF thresholds = p{args.q * 100:g} of ANN activations, no training")):
        cfg = snn_config(ann_cfg, t)
        (args.out / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
        make_ckpt(cfg, ck, args.out / name / "step_000000.pt", note)
        print("wrote", args.out / name / "step_000000.pt")


if __name__ == "__main__":
    main()
