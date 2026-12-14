"""v1.2 재평가 결과와 박사님 보고 결과를 한 표로 모은다 (영역은 시드에서 다시 계산 가능).

python tools/snn_v12/collect_results.py --out runs/v12/results_table.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import summarize_runs as S  # noqa: E402

CASES = {
    "encoder": ("policy/spiking_act/results/1210_jay_100k/encoder/eval_official/results.json", "runs/v12/encoder"),
    "encoder_backbone": ("policy/spiking_act/results/1210_jay_100k/encoder_backbone/eval_official/results.json",
                         "runs/v12/encoder_backbone"),
    "backbone_only": ("policy/spiking_act/results/1210_jay_backbone_only_100k/backbone_only/eval_official/results.json",
                      "runs/v12/backbone_only"),
}


def summ(res):
    s, reg = res["summary"], S.regions(res)
    return dict(step=res.get("ckpt_step"), seed_set=res.get("seed_set"), n=len(res["episodes"]),
                sr=s["success_rate"], sr_ref=s["success_rate_ref_1p5cm"],
                xy_median_mm=s["final_xy_dist_median"] * 1000, xy_mean_mm=s.get("final_xy_dist_mean", float("nan")) * 1000,
                fwd=s["num_forward_mean"], failures=s.get("failure_counts"),
                hard=reg["region_hard"], easy=reg["region_easy"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = {}
    for case, (b_path, run) in CASES.items():
        b = json.loads(Path(b_path).read_text())
        v = json.loads((Path(run) / "eval_official/results.json").read_text())
        sel = json.loads((Path(run) / "ckpt_selection.json").read_text())
        out[case] = dict(reported=summ(b), v12=summ(v), v12_selection=sel["selected_step"],
                         reported_failures_recount=None)
        for k in ("reported", "v12"):
            r = out[case][k]
            print(f"{case:17s} {k:8s} step {r['step']} {r['seed_set']} 3cm {r['sr']*100:.0f}% 1.5cm {r['sr_ref']*100:.0f}% "
                  f"xy med {r['xy_median_mm']:.1f} fwd {r['fwd']:.2f} fail {r['failures']} "
                  f"hard {r['hard']['success_rate']*100:.0f}/{r['hard']['success_rate_ref_1p5cm']*100:.0f} "
                  f"easy {r['easy']['success_rate']*100:.0f}/{r['easy']['success_rate_ref_1p5cm']*100:.0f}")
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
