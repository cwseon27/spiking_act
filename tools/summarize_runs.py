"""실행별 결과 요약 표 (PLAN.md Phase 5/6, HANDOFF.md 13절).

python tools/summarize_runs.py [--json out/summary_runs.json]

각 실행 폴더에서 읽는 것
- ckpt_selection.json        tools/select_ckpt.py (dev 시드로 고른 step)
- eval_official/results.json  고른 체크포인트의 공식 평가 (eval.py 기본 = 공식 시드 100개)
- 고른 체크포인트            tools/profile_modules.py의 profile()로 forward 1회 MAC

추정 에너지/에피소드 = E_MAC (4.6 pJ) x (forward 1회 MAC) x (에피소드당 forward 횟수 평균).
conv/linear/attention matmul만 센다 (HANDOFF.md 10절, README 5절). 실측이 아니다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

E_MAC_PJ = 4.6
RUNS = [  # (그룹, 표시 이름, 폴더)
    ("main", "ANN ACT 200 ep, seed 0 (대표)", "runs/act_n200_s0"),
    ("main", "ANN ACT 200 ep, seed 1", "runs/act_n200_s1"),
    ("main", "ANN ACT 200 ep, seed 2", "runs/act_n200_s2"),
    ("n50", "ANN ACT 50 ep, seed 0", "runs/act_n50_s0"),
    ("n100", "ANN ACT 100 ep, seed 0", "runs/act_n100_s0"),
    ("small", "작은 ANN ACT (D 256, ff 1024) 200 ep, seed 0", "runs/act_small_n200_s0"),
]


def gmac_per_forward(ckpt: Path) -> float:
    from policy.checkpoint import load_policy
    from tools.profile_modules import profile

    policy, _ = load_policy(ckpt, "cpu")
    return profile(policy, 1)["inference_total"]["total"] / 2 / 1e9


def row(name: str, run: Path) -> dict | None:
    sel_p, res_p = run / "ckpt_selection.json", run / "eval_official" / "results.json"
    if not (sel_p.exists() and res_p.exists()):
        return None
    sel, res = json.loads(sel_p.read_text()), json.loads(res_p.read_text())
    assert res["seed_set"] == "official" and res["summary"]["episodes"] == 100, f"{res_p}: 공식 100 에피소드가 아니다"
    assert Path(res["ckpt"]).name == sel["selected_ckpt"], f"{run}: 공식 평가 체크포인트 != 선택된 체크포인트"
    s = res["summary"]
    g = gmac_per_forward(run / sel["selected_ckpt"])
    dev = next(c for c in sel["checkpoints"] if c["step"] == sel["selected_step"])
    return {"name": name, "run": str(run.relative_to(REPO)) if run.is_absolute() else str(run),
            "num_episodes": res["config"]["data"]["num_episodes"], "seed": res["config"]["seed"],
            "hidden_dim": res["config"]["policy"]["hidden_dim"], "dim_feedforward": res["config"]["policy"]["dim_feedforward"],
            "selected_step": sel["selected_step"], "dev_success_rate": dev["success_rate"],
            "success_rate": s["success_rate"], "success_rate_ref_1p5cm": s["success_rate_ref_1p5cm"],
            "final_xy_dist_median_mm": 1000 * s["final_xy_dist_median"], "final_xy_dist_mean_mm": 1000 * s["final_xy_dist_mean"],
            "num_forward_mean": s["num_forward_mean"], "steps_mean": s["steps_mean"], "gmac_per_forward": g,
            "energy_mj_per_episode": E_MAC_PJ * 1e-12 * g * 1e9 * s["num_forward_mean"] * 1e3,
            "failure_counts": s["failure_counts"]}


def fmt(r: dict) -> str:
    fc = r["failure_counts"]
    f = "/".join(str(fc[k]) for k in ("grasp", "drop", "place", "timeout"))
    return (f"| {r['name']} | {r['selected_step'] // 1000}k | {100 * r['success_rate']:.0f}% | "
            f"{100 * r['success_rate_ref_1p5cm']:.0f}% | {r['final_xy_dist_median_mm']:.1f} | {r['num_forward_mean']:.2f} | "
            f"{r['gmac_per_forward']:.3f} | {r['energy_mj_per_episode']:.0f} | {f} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default="out/summary_runs.json")
    args = ap.parse_args()
    rows = {}
    for grp, name, d in RUNS:
        r = row(name, REPO / d)
        if r is None:
            print(f"건너뜀 (결과 없음): {d}")
            continue
        r["group"] = grp
        rows[d] = r
    print("| 실행 | 선택 step | 3 cm | 1.5 cm | xy 거리 중앙값 (mm) | forward/에피소드 | GMAC/forward | 추정 에너지 (mJ/에피소드) "
          "| 실패 파지/낙하/위치/시간 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in rows.values():
        print(fmt(r))
    main_rows = [r for r in rows.values() if r["group"] == "main"]
    agg = None
    if len(main_rows) > 1:
        k = lambda key: np.array([r[key] for r in main_rows])  # noqa: E731
        agg = {key: {"mean": float(k(key).mean()), "min": float(k(key).min()), "max": float(k(key).max())}
               for key in ("success_rate", "success_rate_ref_1p5cm", "final_xy_dist_median_mm", "num_forward_mean",
                           "energy_mj_per_episode")}
        agg["n_seeds"] = len(main_rows)
        a = agg
        print(f"| **ANN ACT 200 ep, seed {len(main_rows)}개 평균 [최소, 최대]** | - | "
              f"**{100 * a['success_rate']['mean']:.1f}%** [{100 * a['success_rate']['min']:.0f}, {100 * a['success_rate']['max']:.0f}] | "
              f"{100 * a['success_rate_ref_1p5cm']['mean']:.1f}% [{100 * a['success_rate_ref_1p5cm']['min']:.0f}, "
              f"{100 * a['success_rate_ref_1p5cm']['max']:.0f}] | "
              f"{a['final_xy_dist_median_mm']['mean']:.1f} [{a['final_xy_dist_median_mm']['min']:.1f}, {a['final_xy_dist_median_mm']['max']:.1f}] | "
              f"{a['num_forward_mean']['mean']:.2f} [{a['num_forward_mean']['min']:.2f}, {a['num_forward_mean']['max']:.2f}] | "
              f"{main_rows[0]['gmac_per_forward']:.3f} | "
              f"{a['energy_mj_per_episode']['mean']:.0f} [{a['energy_mj_per_episode']['min']:.0f}, {a['energy_mj_per_episode']['max']:.0f}] | - |")
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps({"e_mac_pj": E_MAC_PJ, "runs": rows, "main_seed_aggregate": agg}, indent=2,
                                          ensure_ascii=False))
    print(f"-> {args.json}")


if __name__ == "__main__":
    main()
