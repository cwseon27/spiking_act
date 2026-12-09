"""모듈별 파라미터 수와 연산량 (PLAN.md Phase 4). 팀원이 어느 모듈을 SNN으로 바꿀지 정하는 근거.

python tools/profile_modules.py [--config configs/act.yaml] [--batch 1] [--json out/profile_act.json]
python tools/profile_modules.py --ckpt runs/act/best.pt

- 추론 1회 = predict_chunk(B=1, z = 0) 한 번. cvae_encoder는 학습 forward에서 따로 잰다 (추론 에너지에 안 들어감).
- 연산량은 torch.utils.flop_counter.FlopCounterMode (torch 내장)의 모듈 계층 집계다.
  conv/linear/matmul만 센다 (MAC = FLOPs / 2). 정규화, softmax, 활성화, 덧셈 같은 원소 연산은 세지 않는다.
  - conv   : aten.convolution
  - linear : aten.mm / addmm (nn.Linear, 1x1 conv가 아닌 것)
  - matmul : aten.bmm (attention의 QK^T, AV)
- 활성화 원소 수 = make_activation으로 만든 모듈(기본 ReLU)의 출력 원소 수 합. SNN으로 바꾸면 뉴런 수(타임스텝당)에 해당한다.
- glue = 정책이 직접 갖는 조립용 층 (state_proj, latent_proj 등) = 전체 - 모듈 합.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy.registry import build_policy  # noqa: E402

OPS = {"conv": ("convolution",), "linear": ("mm", "addmm"), "matmul": ("bmm", "baddbmm")}
ACT_TYPES = (nn.ReLU, nn.GELU)


def op_kind(op) -> str:
    name = str(op).split(".")[1] if "." in str(op) else str(op)
    for k, names in OPS.items():
        if name in names:
            return k
    return "other"


def kinds(counts: dict) -> dict:
    d = {k: 0 for k in (*OPS, "other")}
    for op, n in counts.items():
        d[op_kind(op)] += n
    d["total"] = sum(d.values())
    return d


class ModuleMeter:
    """모듈 forward 전후의 FlopCounterMode 전체 카운트 차이 + 활성화 출력 원소 수를 모듈별로 모은다."""

    def __init__(self, mods: dict[str, nn.Module]):
        self.fc = None
        self.flops = {n: {} for n in mods}
        self.acts = {n: 0 for n in mods}
        self._snap = {}
        self.hooks = []
        for name, m in mods.items():
            self.hooks.append(m.register_forward_pre_hook(lambda mod, i, name=name: self._pre(name)))
            self.hooks.append(m.register_forward_hook(lambda mod, i, o, name=name: self._post(name)))
            for sub in m.modules():
                if isinstance(sub, ACT_TYPES):
                    self.hooks.append(sub.register_forward_hook(
                        lambda mod, i, o, name=name: self.acts.__setitem__(name, self.acts[name] + o.numel())))

    def _global(self) -> dict:
        return dict(self.fc.get_flop_counts().get("Global", {}))

    def _pre(self, name):
        self._snap[name] = self._global()

    def _post(self, name):
        now, before = self._global(), self._snap.pop(name)
        for op, n in now.items():
            self.flops[name][op] = self.flops[name].get(op, 0) + n - before.get(op, 0)

    def run(self, fn):
        self.flops = {n: {} for n in self.flops}
        self.acts = {n: 0 for n in self.acts}
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            self.fc = fc
            fn()
        return {n: kinds(f) for n, f in self.flops.items()}, dict(self.acts), kinds(fc.get_flop_counts().get("Global", {}))

    def remove(self):
        for h in self.hooks:
            h.remove()


def profile(policy, batch: int) -> dict:
    policy.eval()
    for prm in policy.parameters():   # FlopCounterMode의 모듈 추적기가 no_grad 안의 파라미터 view에서 실패하는 것을 피함
        prm.requires_grad_(False)
    names = ["backbone", "encoder", "decoder", "head"]
    H, W = 240, 320
    obs = {"qpos": torch.zeros(batch, 8), "images": torch.randint(0, 256, (batch, 2, 3, H, W), dtype=torch.uint8)}
    mods = {n: getattr(policy, n) for n in names + ["cvae_encoder"]}
    nparams = {n: sum(p.numel() for p in m.parameters()) for n, m in mods.items()}
    meter = ModuleMeter(mods)

    flops, acts, total = meter.run(lambda: policy.predict_chunk(obs))
    assert flops["cvae_encoder"]["total"] == 0, "추론 경로에서 cvae_encoder가 불렸다"
    rows = {n: {**flops[n], "params": nparams[n], "activations": acts[n]} for n in names}
    glue = {k: total[k] - sum(rows[n][k] for n in names) for k in total}
    glue["params"] = sum(p.numel() for p in policy.parameters()) - sum(nparams.values())
    glue["activations"] = 0
    rows["glue"] = glue
    rows["inference_total"] = {**total, "params": sum(rows[n]["params"] for n in [*names, "glue"]),
                               "activations": sum(acts[n] for n in names)}

    K = policy.chunk_size
    tb = {**obs, "action": torch.zeros(batch, K, 8), "is_pad": torch.zeros(batch, K, dtype=torch.bool)}
    flops2, acts2, _ = meter.run(lambda: policy(tb))
    rows["cvae_encoder (학습 전용)"] = {**flops2["cvae_encoder"], "params": nparams["cvae_encoder"],
                                     "activations": acts2["cvae_encoder"]}
    meter.remove()
    return rows


def to_markdown(rows: dict, batch: int) -> str:
    inf = rows["inference_total"]["total"]
    lines = [f"추론 1회 (predict_chunk, B={batch}). MAC = FLOPs/2. 비율은 추론 전체 MAC 대비.", "",
             "| 모듈 | 파라미터 (M) | MAC (G) | 비율 | conv | linear | attn matmul | 활성화 원소 수 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for n, r in rows.items():
        mac = r["total"] / 2
        share = f"{100 * r['total'] / inf:.1f}%" if "학습" not in n else "-"
        bold = "**" if n == "inference_total" else ""
        lines.append(f"| {bold}{n}{bold} | {r['params'] / 1e6:.3f} | {mac / 1e9:.4f} | {share} | {r['conv'] / 2e9:.4f} | "
                     f"{r['linear'] / 2e9:.4f} | {r['matmul'] / 2e9:.4f} | {r['activations']:,} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/act.yaml")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if args.ckpt:
        from policy.checkpoint import load_policy

        policy, ck = load_policy(args.ckpt)
        cfg = ck["config"]
    else:
        cfg = yaml.safe_load(Path(args.config).read_text())
        cfg["policy"]["pretrained_backbone"] = False   # 연산량에는 영향 없음
        policy = build_policy(cfg)
    rows = profile(policy, args.batch)
    p = cfg["policy"]
    print(f"정책 {p['name']}: D {p['hidden_dim']}, heads {p['nheads']}, ff {p['dim_feedforward']}, enc {p['enc_layers']}, "
          f"dec {p['dec_layers']}, K {p['chunk_size']}, 토큰 S = 2 + 160 = 162\n")
    print(to_markdown(rows, args.batch))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"config": p, "batch": args.batch, "rows": rows}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
