"""최종 정리: 대조군 ANN(30k 추가 학습), 같은 seed 짝 비교, 지연 시간, 그림 2개.

python tools/snn_small/final_summary.py [--out runs/small/final]

입력 (모두 이미 있는 결과 파일. 새로 평가하지 않는다)
- 대조군: runs/small/ctrl_s{0,1,2}/ (ckpt_selection.json, eval_official*, control_init.json), runs/small/energy/ctrl_s*.json
- SNN C0~C2, B1, B2: runs/small/tables_c.json, runs/small/tables.json
- 박사님 SNN 3종: reports/assets/20261213_snn_eval_v12/{results_table,energy_table,backbone}.json
- 본/작은 ANN seed 3개: 원본 저장소 out/phase5/summary_runs_v1.2.json (읽기만)
- LIF 교체만(A2): runs/small/a2/eval_official/results.json (없으면 dev), runs/small/diag/backbone_A.json
- 지연: runs/small/latency_{cuda,cpu}.json
출력: <out>/final_summary.json, final_summary.md, scatter_energy_success.png, stages_success_cka.png
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from select_ckpt import set_korean_font  # noqa: E402

R = Path("runs/small")
A12 = Path("reports/assets/20261213_snn_eval_v12")
ORIG = Path("/media/dam2/cw_ws/spiking_act")
TH_3CM, TH_MJ = 91.0, 287.9
C_ANN = "#4a4a4a"    # ANN
C_JAY = "#e0702a"    # 박사님 SNN (D 512)
C_OURS = "#2a6fd6"   # 이번 SNN (작은 ANN 기반)


def j(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def agg(xs):
    return {"mean": sum(xs) / len(xs), "min": min(xs), "max": max(xs), "values": xs}


def control_rows():
    rows = []
    for s in (0, 1, 2):
        d = R / f"ctrl_s{s}"
        sel, off, rep = j(d / "ckpt_selection.json"), j(d / "eval_official/results.json"), j(d / "eval_official_repeat/results.json")
        en, init = j(R / f"energy/ctrl_s{s}.json"), j(d / "control_init.json")
        if not (sel and off and en and init):
            raise SystemExit(f"{d}: 결과가 아직 없다")
        so, ro = off["summary"], (rep or {}).get("summary")
        flips = None
        if rep:
            a = {e["seed"]: e["success"] for e in off["episodes"]}
            flips = sum(a[e["seed"]] != e["success"] for e in rep["episodes"])
        ck = Path(sel["selected_ckpt"])
        rows.append({
            "name": f"대조군 s{s}", "seed": s, "init": init, "selected_step": sel["selected_step"],
            "selected_ckpt": str(ck), "selected_sha256": sha256(d / ck.name if not ck.is_absolute() else ck),
            "dev": [[c["step"], c["success_rate"], c["success_rate_ref_1p5cm"], c.get("candidate")]
                    for c in sel["checkpoints"]],
            "off_3cm": so["success_rate"], "off_1p5": so["success_rate_ref_1p5cm"],
            "rep_3cm": ro["success_rate"] if ro else None, "flips": flips,
            "hard": so["region_hard"]["success_rate"], "easy": so["region_easy"]["success_rate"],
            "hard_1p5": so["region_hard"]["success_rate_ref_1p5cm"], "easy_1p5": so["region_easy"]["success_rate_ref_1p5cm"],
            "xy_median_mm": 1e3 * so["final_xy_dist_median"], "failures": so["failure_counts"], "fwd": so["num_forward_mean"],
            "mj_fwd": en["total"]["energy_mj"], "mj_ep": en["energy_per_episode_mj"],
            "failed_seeds": [e["seed"] for e in off["episodes"] if not e["success"]],
        })
    return rows


def ann_runs():
    """원본 저장소 v1.2 요약: 작은 ANN / 본 ANN seed별 공식 결과."""
    d = j(ORIG / "out/phase5/summary_runs_v1.2.json")
    runs = d["runs"]
    items = runs.items() if isinstance(runs, dict) else [(r.get("run") or r.get("name"), r) for r in runs]
    out = {}
    for name, r in items:
        out[str(name)] = r
    return d, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=R / "final")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    set_korean_font()

    ctrl = control_rows()
    tc = j(R / "tables_c.json")
    snn = {r["name"]: r for r in tc["runs"]}                      # C0, C1, C2
    tb = {r["name"]: r for r in j(R / "tables.json")["C"]}       # B1, B2, ...
    summ, aruns = ann_runs()
    ga = summ["group_aggregates"]
    small = [aruns[f"runs/act_small_n200_s{s}"] for s in (0, 1, 2)]

    def g(r, k):
        return r[k] if k in r else r["summary"][k]

    small_rows = [{"seed": s, "off_3cm": g(r, "success_rate"), "off_1p5": g(r, "success_rate_ref_1p5cm"),
                   "mj_ep": r.get("energy_mj_per_episode")} for s, r in zip((0, 1, 2), small)]

    # 같은 seed 짝
    pairs = []
    for s in (0, 1, 2):
        c, sn, an = ctrl[s], snn[f"C{s}"], small_rows[s]
        pairs.append({"seed": s, "ann_3cm": an["off_3cm"], "ctrl_3cm": c["off_3cm"], "snn_3cm": sn["off_3cm"],
                      "ann_1p5": an["off_1p5"], "ctrl_1p5": c["off_1p5"], "snn_1p5": sn["off_1p5"],
                      "ctrl_minus_ann_3cm": c["off_3cm"] - an["off_3cm"], "snn_minus_ctrl_3cm": sn["off_3cm"] - c["off_3cm"],
                      "ctrl_minus_ann_1p5": c["off_1p5"] - an["off_1p5"], "snn_minus_ctrl_1p5": sn["off_1p5"] - c["off_1p5"],
                      "ctrl_mj_ep": c["mj_ep"], "snn_mj_ep": sn["mj_ep"]})
    keys = ["ctrl_minus_ann_3cm", "snn_minus_ctrl_3cm", "ctrl_minus_ann_1p5", "snn_minus_ctrl_1p5"]
    pair_agg = {k: agg([p[k] for p in pairs]) for k in keys}

    # A2 (LIF 교체만)
    a2off = j(R / "a2/eval_official/results.json")
    a2dev = j(R / "a2/eval_step_000000_dev/results.json")
    a2cka = j(R / "diag/backbone_A.json")["models"]["a2"]["stages"]["tokens"]["cka"]
    jay_bb = j(A12 / "backbone.json")["models"]["snn_backbone_only"]["stages"]["tokens"]["cka"]
    rt, et = j(A12 / "results_table.json"), j(A12 / "energy_table.json")
    jay = [("encoder-only", rt["encoder"]["v12"]["sr"], et["SNN encoder-only (100k)"]["mj_per_episode"]),
           ("encoder+backbone", rt["encoder_backbone"]["v12"]["sr"], et["SNN encoder+backbone (100k)"]["mj_per_episode"]),
           ("backbone-only", rt["backbone_only"]["v12"]["sr"], et["SNN backbone-only (90k)"]["mj_per_episode"])]

    groups = {
        "본 ANN (D 512)": {"3cm": agg([x / 1 for x in [aruns[f"runs/act_n200_s{s}"]["success_rate"] if "success_rate" in aruns[f"runs/act_n200_s{s}"] else aruns[f"runs/act_n200_s{s}"]["summary"]["success_rate"] for s in (0, 1, 2)]]),
                           "mj_ep": ga["main"]["energy_mj_per_episode"]},
        "작은 ANN (D 256)": {"3cm": agg([r["off_3cm"] for r in small_rows]), "mj_ep": ga["small"]["energy_mj_per_episode"]},
        "대조군 ANN (+30k)": {"3cm": agg([c["off_3cm"] for c in ctrl]), "1p5": agg([c["off_1p5"] for c in ctrl]),
                            "mj_ep": agg([c["mj_ep"] for c in ctrl])},
        "SNN C0~C2": {"3cm": agg([snn[f"C{s}"]["off_3cm"] for s in (0, 1, 2)]),
                      "1p5": agg([snn[f"C{s}"]["off_1p5"] for s in (0, 1, 2)]),
                      "mj_ep": agg([snn[f"C{s}"]["mj_ep"] for s in (0, 1, 2)])},
    }
    lat = {d: j(R / f"latency_{d}.json") for d in ("cuda", "cpu")}

    res = {"control": ctrl, "small_ann": small_rows, "pairs": pairs, "pair_agg": pair_agg, "groups": groups,
           "jay": [{"name": n, "off_3cm": s, "mj_ep": m} for n, s, m in jay],
           "b1": {"off_3cm": tb["B1"]["off"]["success_rate"], "mj_ep": tb["B1"]["mj_episode"], "tokens_cka": tb["B1"]["cka"]["tokens"]},
           "a2": {"off_3cm": a2off["summary"]["success_rate"] if a2off else None,
                  "dev_3cm": a2dev["summary"]["success_rate"], "tokens_cka": a2cka,
                  "fwd": (a2off or a2dev)["summary"]["num_forward_mean"]},
           "jay_backbone_only_tokens_cka": jay_bb,
           "latency": {d: (None if v is None else {"device": v.get("cuda_device") or v.get("cpu"), "threads": v["threads"],
                                                    "models": {m: {"first_round": x["first_round"]["mean_ms"],
                                                                   "round_means_ms": x["round_means_ms"],
                                                                   "all_mean_ms": x["all"]["mean_ms"], "all_median_ms": x["all"]["median_ms"]}
                                                               for m, x in v["models"].items()},
                                                    "gpu_before": v.get("gpu_before"), "gpu_after": v.get("gpu_after"),
                                                    "loadavg": [v["loadavg_before"], v["loadavg_after"]]})
                        for d, v in lat.items()}}
    (a.out / "final_summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    # ---------- 표 (md) ----------
    P = lambda x: "-" if x is None else f"{100 * x:.0f}"  # noqa: E731
    L = ["## 대조군 ANN (작은 ANN 선택 체크포인트 + train.py 30k)", "",
         "| 실행 | 시작 ANN | dev 3 cm / 1.5 cm (5k..30k, *후보) | 선택 | 공식 3 cm | 1.5 cm | 반복 3 cm (뒤집힘) | hard / easy 3 cm | 실패 | forward/ep | mJ/ep |",
         "|---|---|---|---|---:|---:|---|---|---|---:|---:|"]
    for c in ctrl:
        dv = " · ".join(f"{P(x[1])}/{P(x[2])}{'*' if x[3] else ''}" for x in c["dev"])
        fl = ", ".join(f"{k} {v}" for k, v in c["failures"].items() if v) or "-"
        L.append(f"| {c['name']} | step {c['init']['ann_step'] // 1000}k | {dv} | {c['selected_step'] // 1000}k | {P(c['off_3cm'])} | {P(c['off_1p5'])} | "
                 f"{P(c['rep_3cm'])} ({c['flips']}) | {P(c['hard'])} / {P(c['easy'])} | {fl} | {c['fwd']:.2f} | {c['mj_ep']:.1f} |")
    L += ["", "## 같은 seed 짝 (공식, %p)", "",
          "| seed | 작은 ANN 3 cm | 대조군 3 cm | SNN 3 cm | 대조군 − ANN | SNN − 대조군 | 작은 ANN 1.5 | 대조군 1.5 | SNN 1.5 | SNN − 대조군 1.5 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in pairs:
        L.append(f"| {p['seed']} | {P(p['ann_3cm'])} | {P(p['ctrl_3cm'])} | {P(p['snn_3cm'])} | {100 * p['ctrl_minus_ann_3cm']:+.0f} | "
                 f"{100 * p['snn_minus_ctrl_3cm']:+.0f} | {P(p['ann_1p5'])} | {P(p['ctrl_1p5'])} | {P(p['snn_1p5'])} | {100 * p['snn_minus_ctrl_1p5']:+.0f} |")
    for k, v in pair_agg.items():
        L.append(f"- {k}: 평균 {100 * v['mean']:+.1f} [{100 * v['min']:+.0f}, {100 * v['max']:+.0f}]")
    for k, v in groups.items():
        L.append(f"- {k}: 3 cm {100 * v['3cm']['mean']:.1f} [{100 * v['3cm']['min']:.0f}, {100 * v['3cm']['max']:.0f}], "
                 f"mJ/ep {v['mj_ep']['mean']:.1f} [{v['mj_ep']['min']:.1f}, {v['mj_ep']['max']:.1f}]")
    (a.out / "final_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    scatter(res, a.out / "scatter_energy_success.png")
    stages(res, a.out / "stages_success_cka.png")


def scatter(res, path):
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    YMAX = 105
    ax.fill_between([0, TH_MJ], TH_3CM, YMAX, color=C_OURS, alpha=0.06, lw=0)
    ax.axhline(TH_3CM, color="#888888", ls="--", lw=1)
    ax.axvline(TH_MJ, color="#888888", ls="--", lw=1)
    ax.text(4, TH_3CM - 0.6, "성공률 기준 91.0%", ha="left", va="top", fontsize=8.5, color="#555555")
    ax.text(TH_MJ + 3, 41, "에너지 기준 288 mJ (작은 ANN 평균 287.9)", ha="left", va="bottom", fontsize=8.5, color="#555555")
    ax.text(4, YMAX - 0.5, "판정 통과 영역", ha="left", va="top", fontsize=8.5, color=C_OURS)
    arrow = dict(arrowstyle="-", color="#999999", lw=0.8, shrinkA=2, shrinkB=5)

    def rng_point(name, gr, color, marker, fill, txy, ha="left"):
        y, x = gr["3cm"], gr["mj_ep"]
        ym, xm = 100 * y["mean"], x["mean"]
        ax.errorbar(xm, ym, yerr=[[ym - 100 * y["min"]], [100 * y["max"] - ym]], xerr=[[xm - x["min"]], [x["max"] - xm]],
                    fmt="none", ecolor=color, elinewidth=1.4, capsize=3, zorder=3)
        ax.scatter([xm], [ym], s=70, marker=marker, facecolor=color if fill else "white", edgecolor=color, lw=1.8, zorder=4)
        ax.annotate(f"{name}\n{ym:.1f}% [{100 * y['min']:.0f}, {100 * y['max']:.0f}], {xm:.0f} mJ", (xm, ym),
                    xytext=txy, textcoords="data", ha=ha, va="center", fontsize=8.5, color="#222222", arrowprops=arrow)

    G = res["groups"]
    rng_point("본 ANN (D 512)", G["본 ANN (D 512)"], C_ANN, "s", True, (436, 87), "right")
    rng_point("작은 ANN (D 256)", G["작은 ANN (D 256)"], C_ANN, "s", True, (300, 85))
    rng_point("대조군 ANN (작은 ANN + 30k, 같은 학습량)", G["대조군 ANN (+30k)"], C_ANN, "s", False, (272, 85), "right")
    rng_point("SNN C0~C2 (작은 ANN + 30k)", G["SNN C0~C2"], C_OURS, "o", True, (95, 96.5))
    for v, m in zip(G["SNN C0~C2"]["3cm"]["values"], G["SNN C0~C2"]["mj_ep"]["values"]):
        ax.scatter([m], [100 * v], s=18, marker="o", facecolor="white", edgecolor=C_OURS, lw=1, zorder=5)
    b1 = res["b1"]
    ax.scatter([b1["mj_ep"]], [100 * b1["off_3cm"]], s=70, marker="o", facecolor=C_OURS, edgecolor=C_OURS, zorder=4)
    ax.annotate(f"B1 (보정 + BN affine, 증류 없음)\n{100 * b1['off_3cm']:.0f}%, {b1['mj_ep']:.0f} mJ", (b1["mj_ep"], 100 * b1["off_3cm"]),
                xytext=(20, 53), textcoords="data", va="center", fontsize=8.5, arrowprops=arrow)
    pos = {"encoder-only": ((342, 102.6), "left"), "encoder+backbone": ((150, 46), "left"), "backbone-only": ((207, 76), "left")}
    for r in res["jay"]:
        x, y = r["mj_ep"], 100 * r["off_3cm"]
        ax.scatter([x], [y], s=80, marker="^", facecolor=C_JAY, edgecolor=C_JAY, zorder=4)
        txy, ha = pos[r["name"]]
        ax.annotate(f"박사님 {r['name']} (D 512)\n{y:.0f}%, {x:.0f} mJ", (x, y), xytext=txy, textcoords="data",
                    ha=ha, va="center", fontsize=8.5, arrowprops=arrow)
    ax.set_xlim(0, 440)
    ax.set_ylim(40, YMAX)
    ax.set_yticks(range(40, 101, 10))
    ax.set_xlabel("에피소드당 추정 에너지 (mJ, 45 nm 이론값: 4.6 pJ/MAC, 0.9 pJ/AC)")
    ax.set_ylabel("공식 100 시드 3 cm 성공률 (%)")
    ax.grid(alpha=0.25, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="s", ls="", color=C_ANN, label="ANN (seed 3개 평균, 막대 = 최소~최대, 빈 칸 = 대조군)"),
          Line2D([], [], marker="^", ls="", color=C_JAY, label="박사님 SNN (D 512 기반, 학습 1회)"),
          Line2D([], [], marker="o", ls="", color=C_OURS, label="작은 backbone-only SNN (이번 실험, 작은 점 = seed별)")]
    ax.legend(handles=hs, loc="upper left", fontsize=8.5, frameon=False, bbox_to_anchor=(0.0, 0.70))
    ax.set_title("성공률 대 에피소드당 추정 에너지 (B2는 보정 데이터 오염으로 제외)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def stages(res, path):
    a2, c = res["a2"], res["groups"]["SNN C0~C2"]
    tc = json.loads((R / "tables_c.json").read_text())
    ck = [r["cka"]["tokens"] for r in tc["runs"] if r["name"] in ("C0", "C1", "C2")]
    a2_sr = a2["off_3cm"] if a2["off_3cm"] is not None else a2["dev_3cm"]
    labels = ["① LIF 교체만\n(A2, 학습 없음)", "② 박사님\nbackbone-only\n(D 512, 90k 학습)",
              "③ B1\n작은 ANN 초기값 + 보정\n+ BN affine 30k", "④ C0~C2\n③ + backbone 증류\n(seed 3개)"]
    sr = [100 * a2_sr, 100 * res["jay"][2]["off_3cm"], 100 * res["b1"]["off_3cm"], 100 * c["3cm"]["mean"]]
    cka = [a2["tokens_cka"], res["jay_backbone_only_tokens_cka"], res["b1"]["tokens_cka"], sum(ck) / len(ck)]
    cols = [C_OURS, C_JAY, C_OURS, C_OURS]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    x = list(range(4))
    ax = axes[0]
    ax.bar(x, sr, color=cols, width=0.62)
    ax.errorbar([3], [sr[3]], yerr=[[sr[3] - 100 * c["3cm"]["min"]], [100 * c["3cm"]["max"] - sr[3]]], fmt="none", ecolor="#222222", capsize=4, lw=1.2)
    ax.axhline(TH_3CM, color="#888888", ls="--", lw=1)
    ax.text(-0.45, TH_3CM + 1.2, "판정 기준 91.0%", fontsize=8.5, color="#555555")
    for i, v in enumerate(sr):
        t = f"{v:.0f}%" if i != 3 else f"{v:.1f}%\n[{100 * c['3cm']['min']:.0f}, {100 * c['3cm']['max']:.0f}]"
        if i == 0 and a2["off_3cm"] is None:
            t += " (dev)"
        ax.text(i, v + (9 if i == 3 else 1.5), t, ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("공식 3 cm 성공률 (%)")
    ax.set_title("단계별 성공률", fontsize=11)
    ax2 = axes[1]
    ax2.bar(x, cka, color=cols, width=0.62)
    ax2.errorbar([3], [cka[3]], yerr=[[cka[3] - min(ck)], [max(ck) - cka[3]]], fmt="none", ecolor="#222222", capsize=4, lw=1.2)
    for i, v in enumerate(cka):
        t = f"{v:.2f}" if i != 3 else f"{v:.2f}\n[{min(ck):.2f}, {max(ck):.2f}]"
        ax2.text(i, v + (0.07 if i == 3 else 0.015), t, ha="center", va="bottom", fontsize=9)
    ax2.set_ylim(0, 1.15)
    ax2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel("tokens linear CKA (교사 ANN 대비)")
    ax2.set_title("단계별 backbone 출력 유사도 (obs_dump 200개)", fontsize=11)
    for a_ in axes:
        a_.set_xticks(x, labels, fontsize=8.5)
        a_.grid(axis="y", alpha=0.25, lw=0.6)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    fig.text(0.5, 0.005, "CKA 기준: ①③ 작은 ANN s0 80k, ④ 각 seed의 교사 ANN, ② 본 ANN s0 90k (기반 크기가 다름). "
             "주황 = 박사님 모델, 파랑 = 이번 실험.", ha="center", fontsize=8.5, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
