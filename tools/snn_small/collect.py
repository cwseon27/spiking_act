"""보고서 표: A (출발점), C (B1/B2 vs 박사님 backbone-only, 작은 ANN). runs/small/tables.{md,json}

python tools/snn_small/collect.py
"""
import json
from pathlib import Path

R = Path("runs/small")
V = Path("runs/v12")
REF = V / "ref/snn-act_act_baseline_v1.2/small_ann"
STAGES = ["stem", "layer1", "layer2", "layer3", "layer4", "tokens"]
TH_3CM, TH_MJ = 0.91, 287.9


def j(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def pct(x):
    return "-" if x is None else f"{100 * x:.0f}"


def main():
    out, md = {}, []
    # ---------------- A
    diag = j(R / "diag/backbone_A.json")
    val = j(R / "diag/val_A.json") or {}
    calib = j(R / "calibration.json")
    rowsA = []
    for a, ck, name in (("a1", "a1/step_080000.pt", "A1 작은 ANN"), ("a2", "a2/step_000000.pt", "A2 LIF 임계값 1.0"),
                        ("a3", "a3/step_000000.pt", "A3 LIF 임계값 p99 보정")):
        dev = j(R / a / ("eval_step_080000_dev" if a == "a1" else "eval_step_000000_dev") / "results.json")["summary"]
        e = j(R / f"energy/{a}.json")
        v = val.get(str(R / ck), {})
        cka = {s: None for s in STAGES} if a == "a1" else {s: diag["models"][a]["stages"][s]["cka"] for s in STAGES}
        rowsA.append(dict(name=name, dev_3cm=dev["success_rate"], dev_1p5cm=dev["success_rate_ref_1p5cm"],
                          failures=dev["failure_counts"], fwd=dev["num_forward_mean"], val_l1_infer=v.get("l1_infer"),
                          mj_forward=e["total"]["energy_mj"], mj_modules={k: m["energy_mj"] for k, m in e["modules"].items()},
                          cka=cka, rates={k.replace("backbone.trunk.", ""): r["event_rate"] for k, r in e["firing_rates"].items()}))
    out["A"] = dict(rows=rowsA, calibration=calib)
    md.append("## A\n\n| 설정 | dev 3 cm | dev 1.5 cm | 실패 | val l1_infer | mJ/forward (backbone) | CKA stem / l1 / l2 / l3 / l4 / tokens |")
    md.append("|---|---:|---:|---|---:|---:|---|")
    for r in rowsA:
        c = " / ".join("-" if r["cka"][s] is None else ("nan" if r["cka"][s] != r["cka"][s] else f"{r['cka'][s]:.2f}") for s in STAGES)
        md.append(f"| {r['name']} | {pct(r['dev_3cm'])} | {pct(r['dev_1p5cm'])} | {r['failures']} | {r['val_l1_infer']:.3f} | "
                  f"{r['mj_forward']:.2f} ({r['mj_modules']['backbone']:.2f}) | {c} |")
    sites = list(rowsA[1]["rates"])
    md.append("\n| LIF 위치 | p99 theta | A2 발화율 % | A3 발화율 % |\n|---|---:|---:|---:|")
    for s in sites:
        md.append(f"| {s} | {calib['thresholds']['backbone.trunk.' + s if 'backbone.trunk.' + s in calib['thresholds'] else 'trunk.' + s]:.3f} | "
                  f"{100 * rowsA[1]['rates'][s]:.1f} | {100 * rowsA[2]['rates'][s]:.1f} |")
    # ---------------- C
    small_off = j(REF / "results_official.json")["summary"]
    rowsC = [dict(name="작은 ANN (v1.2, 80k)", off=small_off, rep=None, e=j(V / "energy/small_ann.json"), cka=None, sel=None)]
    for n in ("b1", "b2"):
        sel = j(R / n / "ckpt_selection.json")
        if not sel:
            continue
        off = j(R / n / "eval_official/results.json")
        rep = j(R / n / "eval_official_repeat/results.json")
        d = j(R / f"diag/backbone_{n}.json")
        rowsC.append(dict(name=n.upper(), off=off and off["summary"], rep=rep and rep["summary"], e=j(R / f"energy/{n}.json"),
                          cka=d and {s: d["models"][n]["stages"][s]["cka"] for s in STAGES}, sel=sel,
                          flips=off and rep and sum(a["success"] != b["success"] for a, b in zip(off["episodes"], rep["episodes"]))))
    bo = j(V / "backbone_only/eval_official/results.json")
    bor = j(V / "backbone_only/eval_official_repeat/results.json")
    dv = j(V / "diag/backbone.json")
    rowsC.append(dict(name="박사님 backbone-only (D512, 90k)", off=bo["summary"], rep=bor["summary"],
                      e=j(V / "energy/backbone_only_step_090000.json"),
                      cka={s: dv["models"]["snn_backbone_only"]["stages"][s]["cka"] for s in STAGES}, sel=None,
                      flips=sum(a["success"] != b["success"] for a, b in zip(bo["episodes"], bor["episodes"]))))
    md.append("\n## C\n\n| 모델 | 선택 step | 공식 3 cm | 1.5 cm | 반복 3 cm (뒤집힌 수) | hard / easy 3 cm | 실패 | forward/ep | mJ/forward | mJ/ep | 판정 |")
    md.append("|---|---:|---:|---:|---|---|---|---:|---:|---:|---|")
    for r in rowsC:
        o = r["off"]
        if o is None:
            continue
        mjf = r["e"]["total"]["energy_mj"]
        mje = mjf * o["num_forward_mean"]
        r["mj_episode"] = mje
        ok3, oke = o["success_rate"] >= TH_3CM - 1e-9, mje < TH_MJ
        rep = "-" if not r.get("rep") else f"{pct(r['rep']['success_rate'])} ({r['flips']})"
        md.append(f"| {r['name']} | {r['sel']['selected_step'] if r['sel'] else '-'} | {pct(o['success_rate'])} | {pct(o['success_rate_ref_1p5cm'])} | "
                  f"{rep} | {pct(o['region_hard']['success_rate'])} / {pct(o['region_easy']['success_rate'])} | {o['failure_counts']} | "
                  f"{o['num_forward_mean']:.2f} | {mjf:.2f} | {mje:.1f} | 3 cm {'O' if ok3 else 'X'}, 에너지 {'O' if oke else 'X'} |")
    md.append("\n| 모델 | CKA stem | layer1 | layer2 | layer3 | layer4 | tokens | 기준 ANN |\n|---|---:|---:|---:|---:|---:|---:|---|")
    for r in rowsC:
        if r["cka"]:
            ref = "D512 ANN s0" if "박사님" in r["name"] else "작은 ANN s0"
            md.append(f"| {r['name']} | " + " | ".join(f"{r['cka'][s]:.2f}" for s in STAGES) + f" | {ref} |")
    for r in rowsC:
        if r["sel"]:
            md.append(f"\n{r['name']} dev: " + ", ".join(
                f"{c['step'] // 1000}k {pct(c['success_rate'])}/{pct(c['success_rate_ref_1p5cm'])}{'*' if c['candidate'] else ''}"
                for c in r["sel"]["checkpoints"]))
    out["C"] = [{k: v for k, v in r.items() if k not in ("e",)} | {"mj_forward": r["e"]["total"]["energy_mj"] if r["e"] else None,
                "firing_rates": {k: v["event_rate"] for k, v in r["e"]["firing_rates"].items()} if r["e"] else None} for r in rowsC]
    (R / "tables.md").write_text("\n".join(md) + "\n")
    (R / "tables.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
