"""학습 곡선: 세 SNN과 본 ANN의 train L1, val l1_infer (step별), 마지막 20k 감소량.

python tools/snn_v12/plot_curves.py --run ann=../spiking_act/runs/act_n200_s0/metrics.jsonl --run ... --out runs/v12/diag/curves
-> curves.png, curves.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from select_ckpt import set_korean_font  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]     # 범주형 1~4번 (고정 순서)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    tr = {r["step"]: r for r in rows if r["split"] == "train"}
    va = {r["step"]: r for r in rows if r["split"] == "val"}
    return [tr[s] for s in sorted(tr)], [va[s] for s in sorted(va)]


def window(rows, key, lo, hi):
    v = [r[key] for r in rows if lo <= r["step"] <= hi]
    return float(np.mean(v)), len(v)


def slope_per_10k(rows, key, lo, hi):
    s = np.array([r["step"] for r in rows if lo <= r["step"] <= hi], float)
    v = np.array([r[key] for r in rows if lo <= r["step"] <= hi], float)
    return float(np.polyfit(s, v, 1)[0] * 10000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="이름=metrics.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    set_korean_font()
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"hspace": 0.25})
    summary = {}
    for i, spec in enumerate(args.run):
        name, path = spec.split("=", 1)
        tr, va = load(path)
        # train L1은 100 step마다 기록 -> 1k 단위 평균으로 그린다
        steps = np.array([r["step"] for r in tr])
        l1 = np.array([r["l1"] for r in tr])
        bins = (steps - 1) // 1000
        xs = [int((b + 1) * 1000) for b in np.unique(bins)]
        ys = [float(l1[bins == b].mean()) for b in np.unique(bins)]
        axes[0].plot(xs, ys, color=COLORS[i], linewidth=2, label=name)
        axes[1].plot([r["step"] for r in va], [r["l1_infer"] for r in va], color=COLORS[i], linewidth=2, label=name)
        t80, _ = window(tr, "l1", 79001, 80000)
        t100, _ = window(tr, "l1", 99001, 100000)
        v80, _ = window(va, "l1_infer", 78000, 80000)
        v100, _ = window(va, "l1_infer", 98000, 100000)
        summary[name] = dict(
            train_l1_80k=t80, train_l1_100k=t100, train_drop=t80 - t100, train_drop_pct=100 * (t80 - t100) / t80,
            val_l1_infer_80k=v80, val_l1_infer_100k=v100, val_drop=v80 - v100, val_drop_pct=100 * (v80 - v100) / v80,
            val_slope_per_10k_last20k=slope_per_10k(va, "l1_infer", 80000, 100000),
            train_slope_per_10k_last20k=slope_per_10k(tr, "l1", 80001, 100000),
            val_min=min(r["l1_infer"] for r in va), val_min_step=min(va, key=lambda r: r["l1_infer"])["step"],
            val_l1_infer_rad_100k=window(va, "l1_infer_rad", 98000, 100000)[0] if "l1_infer_rad" in va[-1] else None)
    for ax, title, ylab in ((axes[0], "train L1 (정규화, 1k step 평균)", "train L1"),
                            (axes[1], "val l1_infer (정규화, predict_chunk 경로, 1k step마다)", "val l1_infer")):
        ax.set_yscale("log")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.8, which="both")
        ax.set_axisbelow(True)
        ax.axvspan(80000, 100000, color=GRID, alpha=0.5, linewidth=0)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_ylabel(ylab, color=INK)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK)
    axes[1].set_xlabel("학습 step (회색 = 마지막 20k)", color=INK)
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    fig.savefig(out / "curves.png", dpi=130, bbox_inches="tight", facecolor="white")
    (out / "curves.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    for k, v in summary.items():
        print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})


if __name__ == "__main__":
    main()
