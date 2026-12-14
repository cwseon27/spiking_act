"""C0~C2 최종 표: 실행별 결과, 평균 [최소, 최대] 판정, ANN 같은 seed 짝 차이, B2(오염) 대 C0(깨끗). runs/small/tables_c.{md,json}

python tools/snn_small/collect_c.py
"""
import hashlib
import json
from pathlib import Path

R = Path("runs/small")
V = Path("runs/v12")
O = Path("/media/dam2/cw_ws/spiking_act/runs")
ANN = {0: O / "act_small_n200_s0", 1: O / "act_small_n200_s1", 2: O / "act_small_n200_s2"}
ANN_MJ_FWD = json.loads((V / "energy/small_ann.json").read_text())["total"]["energy_mj"]   # ANN은 구조가 같아 seed와 무관
STAGES = ["stem", "layer1", "layer2", "layer3", "layer4", "tokens"]
TH_3CM, TH_MJ = 0.91, 287.9


def j(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def pct(x):
    return "-" if x is None else f"{100 * x:.0f}"


def mmm(xs, f="{:.1f}"):
    return f"{f.format(sum(xs) / len(xs))} [{f.format(min(xs))}, {f.format(max(xs))}]"


def run_row(name, d, e, diag_key):
    sel = j(d / "ckpt_selection.json")
    off = j(d / "eval_official/results.json")
    rep = j(d / "eval_official_repeat/results.json")
    en = j(e)
    dg = j(R / f"diag/backbone_{diag_key}.json")
    met = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()]
    lam = next((m for m in met if m["split"] == "distill_weight"), None)
    s = off["summary"]
    return dict(name=name, selected_step=sel["selected_step"],
                dev=[(c["step"], c["success_rate"], c["success_rate_ref_1p5cm"], c["candidate"]) for c in sel["checkpoints"]],
                off_3cm=s["success_rate"], off_1p5=s["success_rate_ref_1p5cm"], rep_3cm=rep["summary"]["success_rate"],
                flips=sum(a["success"] != b["success"] for a, b in zip(off["episodes"], rep["episodes"])),
                hard=s["region_hard"]["success_rate"], easy=s["region_easy"]["success_rate"], failures=s["failure_counts"],
                fwd=s["num_forward_mean"], mj_fwd=en["total"]["energy_mj"], mj_ep=en["energy_per_episode_mj"],
                mj_modules={k: v["energy_mj"] for k, v in en["modules"].items()},
                rates={k.replace("backbone.trunk.", ""): v["event_rate"] for k, v in en["firing_rates"].items()},
                cka={st: dg["models"][diag_key]["stages"][st]["cka"] for st in STAGES},
                lam=lam and lam["weight"], lam_l1=lam and lam["mean_l1"], lam_mse=lam and lam["mean_mse"],
                amp_skips=sum(m["split"] == "amp" for m in met),
                val_last=[m for m in met if m["split"] == "val"][-1]["l1_infer"],
                fail_seeds=[(ep["seed"], ep["failure_type"], ep["region"]) for ep in off["episodes"] if not ep["success"]])


def main():
    md, out = [], {}
    rows = []
    for i in range(3):
        n = f"c{i}"
        if not (R / f"{n}_DONE").exists():
            continue
        r = run_row(n.upper(), R / n, R / f"energy/{n}.json", n)
        cfg = j(R / f"{n}_calibration.json")
        r.update(ann=cfg["ann"], ann_sha256=cfg["ann_sha256"], ann_step=cfg["ann_step"], thresholds=cfg["thresholds"])
        a = j(ANN[i] / "eval_official/results.json")["summary"]
        r["ann_off_3cm"], r["ann_off_1p5"], r["ann_fwd"] = a["success_rate"], a["success_rate_ref_1p5cm"], a["num_forward_mean"]
        r["ann_mj_ep"] = ANN_MJ_FWD * a["num_forward_mean"]
        r["ann_hard"], r["ann_easy"], r["ann_failures"] = a["region_hard"]["success_rate"], a["region_easy"]["success_rate"], a["failure_counts"]
        rows.append(r)
    out["runs"] = rows
    md.append("## 실행별\n\n| 실행 | 초기값/교사 ANN | λ | 선택 step | 공식 3 cm | 1.5 cm | 반복 3 cm (뒤집힘) | hard / easy | 실패 | forward/ep | mJ/forward | mJ/ep |")
    md.append("|---|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|")
    for r in rows:
        md.append(f"| {r['name']} | {Path(r['ann']).parent.name}/{Path(r['ann']).name} | {r['lam']:.4f} | {r['selected_step'] // 1000}k | "
                  f"{pct(r['off_3cm'])} | {pct(r['off_1p5'])} | {pct(r['rep_3cm'])} ({r['flips']}) | {pct(r['hard'])} / {pct(r['easy'])} | "
                  f"{r['failures']} | {r['fwd']:.2f} | {r['mj_fwd']:.2f} | {r['mj_ep']:.1f} |")
    md.append("\n| 실행 | dev 3 cm / 1.5 cm (5k, 10k, ..., 30k; * 후보) |\n|---|---|")
    for r in rows:
        md.append(f"| {r['name']} | " + ", ".join(f"{s // 1000}k {pct(a)}/{pct(b)}{'*' if c else ''}" for s, a, b, c in r["dev"]) + " |")
    if len(rows) == 3:
        s3 = [100 * r["off_3cm"] for r in rows]
        s15 = [100 * r["off_1p5"] for r in rows]
        ep = [r["mj_ep"] for r in rows]
        a3 = [100 * r["ann_off_3cm"] for r in rows]
        aep = [r["ann_mj_ep"] for r in rows]
        mean3, meanep = sum(s3) / 3, sum(ep) / 3
        out["aggregate"] = dict(snn_3cm=s3, snn_1p5=s15, snn_mj_ep=ep, ann_3cm=a3, ann_mj_ep=aep,
                                pass_3cm=mean3 >= 100 * TH_3CM - 1e-9, pass_energy=meanep < TH_MJ)
        md.append("\n## 판정 (seed 3개 평균 [최소, 최대])\n\n| | 3 cm % | 1.5 cm % | mJ/에피소드 | 판정 |\n|---|---|---|---|---|")
        md.append(f"| 작은 ANN s0~s2 | {mmm(a3)} | {mmm([100 * r['ann_off_1p5'] for r in rows])} | {mmm(aep)} | 기준 (96.0%, 287.9 mJ) |")
        md.append(f"| SNN C0~C2 | {mmm(s3)} | {mmm(s15)} | {mmm(ep)} | 3 cm ≥ 91.0%: {'통과' if mean3 >= 91 - 1e-9 else '실패'}, "
                  f"< 288 mJ: {'통과' if meanep < TH_MJ else '실패'} |")
        md.append("\n## 같은 seed 짝 (공식 3 cm, %p)\n\n| 짝 | ANN 3 cm | SNN 3 cm | 차이 | ANN 1.5 cm | SNN 1.5 cm | 차이 | ANN mJ/ep | SNN mJ/ep |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for i, r in enumerate(rows):
            md.append(f"| ANN s{i} 대 C{i} | {pct(r['ann_off_3cm'])} | {pct(r['off_3cm'])} | {100 * (r['off_3cm'] - r['ann_off_3cm']):+.0f} | "
                      f"{pct(r['ann_off_1p5'])} | {pct(r['off_1p5'])} | {100 * (r['off_1p5'] - r['ann_off_1p5']):+.0f} | {r['ann_mj_ep']:.1f} | {r['mj_ep']:.1f} |")
        d3 = [100 * (r["off_3cm"] - r["ann_off_3cm"]) for r in rows]
        md.append(f"| 평균 [최소, 최대] | | | {mmm(d3, '{:+.1f}')} | | | | | |")
    md.append("\n## 단계별 CKA (각자의 교사 ANN 기준)\n\n| 실행 | " + " | ".join(STAGES) + " |\n|---|" + "---:|" * 6)
    for r in rows:
        md.append(f"| {r['name']} | " + " | ".join(f"{r['cka'][s]:.2f}" for s in STAGES) + " |")
    if rows:
        sites = list(rows[0]["rates"])
        md.append("\n## 층별 발화율 (%)\n\n| LIF | " + " | ".join(r["name"] for r in rows) + " |\n|---|" + "---:|" * len(rows))
        for s in sites:
            md.append(f"| {s} | " + " | ".join(f"{100 * r['rates'][s]:.1f}" for r in rows) + " |")
    # B2 vs C0
    b2 = run_row("B2 (오염)", R / "b2", R / "energy/b2.json", "b2")
    b2["thresholds"] = j(R / "calibration.json")["thresholds"]
    out["b2"] = b2
    c0 = next((r for r in rows if r["name"] == "C0"), None)
    if c0:
        md.append("\n## B2 (보정: 공식 obs_dump) 대 C0 (보정: 학습 분할) — 그 밖의 설정, 초기값, 학습 seed는 같음\n")
        md.append("| | 선택 step | 공식 3 cm | 1.5 cm | 반복 3 cm (뒤집힘) | hard / easy | 실패 | mJ/ep | CKA layer4 / tokens | val l1_infer (30k) |\n|---|---:|---:|---:|---|---|---|---:|---|---:|")
        for r in (b2, c0):
            md.append(f"| {r['name']} | {r['selected_step'] // 1000}k | {pct(r['off_3cm'])} | {pct(r['off_1p5'])} | {pct(r['rep_3cm'])} ({r['flips']}) | "
                      f"{pct(r['hard'])} / {pct(r['easy'])} | {r['failures']} | {r['mj_ep']:.1f} | {r['cka']['layer4']:.2f} / {r['cka']['tokens']:.2f} | {r['val_last']:.4f} |")
        md.append(f"| 차이 (C0 − B2) | | {100 * (c0['off_3cm'] - b2['off_3cm']):+.0f} | {100 * (c0['off_1p5'] - b2['off_1p5']):+.0f} | | | | "
                  f"{c0['mj_ep'] - b2['mj_ep']:+.1f} | | |")
        md.append("\n| dev | " + " | ".join(f"{s // 1000}k" for s, *_ in b2["dev"]) + " |\n|---|" + "---|" * len(b2["dev"]))
        for r in (b2, c0):
            md.append(f"| {r['name']} | " + " | ".join(f"{pct(a)}/{pct(b)}{'*' if c else ''}" for _, a, b, c in r["dev"]) + " |")
        diffs = {k: c0["thresholds"][k] / b2["thresholds"][k] - 1 for k in b2["thresholds"]}
        md.append("\n임계값 차이 (C0/B2 − 1): " + ", ".join(f"{k.replace('trunk.', '')} {100 * v:+.1f}%" for k, v in diffs.items()))
        out["b2_vs_c0_threshold_rel_diff"] = diffs
    (R / "tables_c.md").write_text("\n".join(md) + "\n")
    (R / "tables_c.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
