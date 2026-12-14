"""energy/ 결과(JSON)로 모듈별 에너지, 층별 발화율, 에피소드당 에너지 표를 만든다.

python tools/snn_v12/energy_table.py --out runs/v12/energy_table.json
에피소드당 에너지 = forward 1회 에너지 (small_ann/obs_dump.pt 200개 평균) x v1.2 공식 평가의 forward 횟수 평균.
"""
import argparse
import json
from pathlib import Path

E = Path("runs/v12/energy")
REF = Path("runs/v12/ref/snn-act_act_baseline_v1.2")
ROWS = [("본 ANN (D 512, seed 0, 90k)", E / "ann.json", REF / "ann/results_official.json"),
        ("작은 ANN (D 256, seed 0, 80k)", E / "small_ann.json", REF / "small_ann/results_official.json"),
        ("SNN encoder-only (100k)", E / "encoder_step_100000.json", Path("runs/v12/encoder/eval_official/results.json")),
        ("SNN encoder+backbone (100k)", E / "encoder_backbone_step_100000.json",
         Path("runs/v12/encoder_backbone/eval_official/results.json")),
        ("SNN backbone-only (90k)", E / "backbone_only_step_090000.json", Path("runs/v12/backbone_only/eval_official/results.json"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for name, ej, rj in ROWS:
        e, r = json.loads(ej.read_text()), json.loads(rj.read_text())
        fwd = r["summary"]["num_forward_mean"]
        mods = {k: dict(analog_gmac=v["analog_mac"] / 1e9, gsop=v["synaptic_ac"] / 1e9, mj=v["energy_mj"],
                        dense_gmac=v["dense_equivalent_mac"] / 1e9) for k, v in e["modules"].items()}
        rates = {k: v["event_rate"] for k, v in e["firing_rates"].items()}
        out[name] = dict(ckpt_step=e.get("ckpt_step"), samples=e["samples"], mj_per_forward=e["total"]["energy_mj"],
                         dense_gmac=e["total"]["dense_equivalent_mac"] / 1e9, analog_gmac=e["total"]["analog_mac"] / 1e9,
                         gsop=e["total"]["synaptic_ac"] / 1e9, forward_mean=fwd,
                         mj_per_episode=e["total"]["energy_mj"] * fwd, modules=mods, firing_rates=rates,
                         dead_lt_1pct=[k for k, v in rates.items() if v < 0.01],
                         saturated_gt_50pct=[k for k, v in rates.items() if v > 0.5])
        o = out[name]
        print(f"{name:30s} {o['mj_per_forward']:7.3f} mJ/fwd x {fwd:5.2f} = {o['mj_per_episode']:6.1f} mJ/ep | "
              + " ".join(f"{k}:{v['mj']:.2f}" for k, v in mods.items())
              + f" | dead {len(o['dead_lt_1pct'])} sat {len(o['saturated_gt_50pct'])}")
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
