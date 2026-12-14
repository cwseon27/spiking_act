"""학습 곡선: 작은 ANN(처음 30k), B1, B2의 train L1 (1k 이동평균)과 val l1_infer를 한 그림에.

python tools/snn_small/plot_curves.py --ann /media/dam2/cw_ws/spiking_act/runs/act_small_n200_s0/metrics.jsonl \
    --run B1=runs/small/b1/metrics.jsonl --run B2=runs/small/b2/metrics.jsonl --out runs/small/curves.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from select_ckpt import set_korean_font  # noqa: E402

COLORS = ["#191919", "#666666", "#aaaaaa", "#257de0", "#f47230", "#2ca02c", "#9467bd"]


def load(path, max_step):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    tr = {r["step"]: r["l1"] for r in rows if r["split"] == "train" and r["step"] <= max_step}
    va = {r["step"]: r["l1_infer"] for r in rows if r["split"] == "val" and r["step"] <= max_step}
    ts = sorted(tr)
    sm = [sum(tr[s] for s in ts[max(0, i - 9):i + 1]) / len(ts[max(0, i - 9):i + 1]) for i in range(len(ts))]
    return ts, sm, sorted(va), [va[s] for s in sorted(va)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--ann-label", default="작은 ANN (s0, 같은 30k 구간)")
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--max-step", type=int, default=30000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    set_korean_font()
    series = [(a.ann_label, a.ann)] + [tuple(r.split("=", 1)) for r in a.run]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    summary = {}
    for (name, path), c in zip(series, COLORS):
        ts, sm, vs, vv = load(path, a.max_step)
        axes[0].plot(ts, sm, color=c, linewidth=1.8, label=name)
        axes[1].plot(vs, vv, color=c, linewidth=1.8, marker="o", markersize=3, label=name)
        summary[name] = dict(train_l1_last=sm[-1], val_l1_infer_last=vv[-1], val_l1_infer_min=min(vv),
                             val_min_step=vs[vv.index(min(vv))])
    for ax, t in zip(axes, ("train L1 (정규화, 1k 이동평균)", "val l1_infer (정규화, 1k마다)")):
        ax.set_title(t, loc="left", fontsize=11)
        ax.set_xlabel("학습 step")
        ax.set_yscale("log")
        ax.grid(axis="y", color="#e6e6e6")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    axes[1].legend(frameon=False, fontsize=9)
    fig.savefig(a.out, dpi=130, bbox_inches="tight", facecolor="white")
    Path(a.out).with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
