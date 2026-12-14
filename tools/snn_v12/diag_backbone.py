"""backbone 출력 비교: SNN backbone vs ANN backbone, 같은 obs_dump 입력, ResNet 단계별.

python tools/snn_v12/diag_backbone.py --ref ann=PATH --model snn_bb=PATH [--model ...] --obs OBS --out runs/v12/diag/backbone.json

단계: stem (maxpool 뒤), layer1~4 (각 단계 출력), tokens (input_proj 뒤, backbone 출력).
SNN은 단계 출력이 매 타임스텝 스파이크이므로 T개 평균(발화율)을 쓴다. tokens는 모듈 출력 그대로 (T 평균).
지표 (표본마다 계산 후 평균, 기준 = ref ANN)
  cos         : 펼친 특징의 코사인 유사도 (크기 무관, 같은 축이라고 가정)
  rel_err     : ||x - y|| / ||y|| (원래 크기 그대로)
  rel_err_fit : 최적 스칼라 a로 맞춘 뒤 ||a x - y|| / ||y|| (발화율 [0,1]과 ReLU 크기 차이를 뺀 값)
  cka         : 위치를 표본으로 본 linear CKA (채널 축 회전, 등방 크기에 무관. 서로 다른 input_proj의 tokens 비교용)
또 각 모델 trunk conv 가중치가 ImageNet 초기값에서 얼마나 바뀌었는지(상대 L2)를 적는다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from policy.act.backbone import ResNet18Trunk  # noqa: E402
from policy.checkpoint import load_policy  # noqa: E402
from data.dataset import images_to_float  # noqa: E402

STAGES = ["stem", "layer1", "layer2", "layer3", "layer4", "tokens"]


class Taps:
    def __init__(self, bb):
        self.bb, self.buf, self.cnt, self.h = bb, {}, {}, []
        t = bb.trunk
        mods = {"stem": t.maxpool, "layer1": t.layer1, "layer2": t.layer2, "layer3": t.layer3, "layer4": t.layer4}
        for n, m in mods.items():
            self.h.append(m.register_forward_hook(lambda mod, i, o, n=n: self._add(n, o)))

    def _add(self, n, o):
        o = o.detach().float()
        self.buf[n] = self.buf.get(n, 0) + o
        self.cnt[n] = self.cnt.get(n, 0) + 1

    @torch.no_grad()
    def run(self, images):
        self.buf, self.cnt = {}, {}
        tok, _ = self.bb(images)
        out = {n: self.buf[n] / self.cnt[n] for n in self.buf}   # SNN: T 평균, ANN: 1번
        out["tokens"] = tok.detach().float()
        return out, dict(self.cnt)


def gram_update(acc, n, x, y):
    """x, y: (B, C, H, W) 또는 (B, L, D) -> 위치별 표본 (M, C)로 펼쳐 CKA용 합 누적."""
    if x.dim() == 4:
        x = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
        y = y.permute(0, 2, 3, 1).reshape(-1, y.shape[1])
    else:
        x, y = x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1])
    x, y = x.double(), y.double()
    a = acc.setdefault(n, dict(m=0, sx=0, sy=0, xx=0, yy=0, xy=0))
    a["m"] += x.shape[0]
    a["sx"] = a["sx"] + x.sum(0)
    a["sy"] = a["sy"] + y.sum(0)
    a["xx"] = a["xx"] + x.T @ x
    a["yy"] = a["yy"] + y.T @ y
    a["xy"] = a["xy"] + x.T @ y


def cka(a):
    m = a["m"]
    mx, my = a["sx"] / m, a["sy"] / m
    cxx = a["xx"] - m * torch.outer(mx, mx)
    cyy = a["yy"] - m * torch.outer(my, my)
    cxy = a["xy"] - m * torch.outer(mx, my)
    return float((cxy ** 2).sum() / torch.sqrt((cxx ** 2).sum() * (cyy ** 2).sum()))


def weight_drift(trunk, init):
    num = den = 0.0
    per = {}
    ref = dict(init.named_parameters())       # 이름으로 짝 (affine BN이 파라미터가 되면 순서가 달라진다)
    for n, p in trunk.named_parameters():
        q = ref.get(n)
        if p.dim() == 4 and q is not None:
            d, r = float((p.detach().float().cpu() - q.detach()).norm() ** 2), float(q.norm() ** 2)
            num, den = num + d, den + r
            stage = n.split(".")[0] if n.startswith("layer") else "stem"
            s = per.setdefault(stage, [0.0, 0.0])
            s[0] += d
            s[1] += r
    return dict(total=(num / den) ** 0.5, **{k: (v[0] / v[1]) ** 0.5 for k, v in per.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="이름=ANN 체크포인트 (기준)")
    ap.add_argument("--model", action="append", required=True, help="이름=체크포인트 (SNN 또는 다른 ANN). 'imagenet'이면 사전학습 trunk + ref input_proj")
    ap.add_argument("--obs", required=True)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = torch.device(args.device)
    obs = torch.load(args.obs, map_location="cpu", weights_only=True)
    n = min(args.samples, len(obs["images"]))
    init = ResNet18Trunk()
    init.load_torchvision_pretrained()
    rname, rpath = args.ref.split("=", 1)
    ref, rck = load_policy(rpath, dev)
    ref_taps = Taps(ref.backbone)
    res = {"ref": dict(name=rname, ckpt=rpath, step=rck["step"], weight_drift_from_imagenet=weight_drift(ref.backbone.trunk, init)),
           "samples": n, "stages": STAGES, "models": {}}
    for spec in args.model:
        name, path = spec.split("=", 1)
        if path == "imagenet":
            pol, _ = load_policy(rpath, dev)          # 새로 불러 ref의 hook을 물려받지 않게 한다
            bb = pol.backbone
            bb.trunk.load_state_dict(init.state_dict())
            step, drift = None, {"total": 0.0}
        else:
            pol, ck = load_policy(path, dev)
            bb, step = pol.backbone, ck["step"]
            drift = weight_drift(bb.trunk, init)
        bb.eval()
        taps = Taps(bb)
        sums = {s: dict(cos=0.0, rel=0.0, relfit=0.0, rate_mean=0.0, rows=0) for s in STAGES}
        acc, calls = {}, None
        for i in range(0, n, args.batch):
            imgs = images_to_float(obs["images"][i:i + args.batch].to(dev))
            y, _ = ref_taps.run(imgs)
            x, calls = taps.run(imgs)
            for s in STAGES:
                xs, ys = x[s], y[s]
                xf, yf = xs.flatten(1), ys.flatten(1)
                cos = torch.nn.functional.cosine_similarity(xf, yf, dim=1)
                rel = (xf - yf).norm(dim=1) / yf.norm(dim=1)
                a = (xf * yf).sum(1) / (xf * xf).sum(1).clamp_min(1e-12)
                relfit = (a[:, None] * xf - yf).norm(dim=1) / yf.norm(dim=1)
                sums[s]["cos"] += float(cos.sum())
                sums[s]["rel"] += float(rel.sum())
                sums[s]["relfit"] += float(relfit.sum())
                sums[s]["rate_mean"] += float(xf.mean(1).sum())
                sums[s]["rows"] += xf.shape[0]          # trunk 단계는 표본 x 카메라 2개, tokens는 표본
                gram_update(acc, s, xs, ys)
        res["models"][name] = dict(ckpt=path, step=step, stage_calls_per_forward=calls, weight_drift_from_imagenet=drift,
                                   stages={s: dict(cos=v["cos"] / v["rows"], rel_err=v["rel"] / v["rows"],
                                                   rel_err_fit=v["relfit"] / v["rows"], mean_value=v["rate_mean"] / v["rows"],
                                                   cka=cka(acc[s])) for s, v in sums.items()})
        print(name, {s: (round(r["cos"], 3), round(r["cka"], 3)) for s, r in res["models"][name]["stages"].items()}, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
