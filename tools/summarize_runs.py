"""실행별 결과 요약 표 (PLAN.md Phase 5/6, HANDOFF.md 13절).

python tools/summarize_runs.py [--json out/summary_runs.json]

각 실행 폴더에서 읽는 것
- ckpt_selection.json        tools/select_ckpt.py (dev 시드로 고른 step)
- eval_official/results.json  고른 체크포인트의 공식 평가 (eval.py 기본 = 공식 시드 100개)
- 고른 체크포인트            tools/profile_modules.py의 profile()로 forward 1회 MAC

추정 에너지 = E_MAC (4.6 pJ) x MAC. forward당 = 4.6 pJ x (forward 1회 MAC),
에피소드당 = forward당 x (에피소드당 forward 횟수 평균). conv/linear/attention matmul만 센다 (HANDOFF.md 10절).

영역별 성공률 (HANDOFF.md 13절): 파지 yaw(sim.ik.grasp_yaw)가 기준 yaw(-60°)에서 35° 이상 떨어진 시드 = hard, 나머지 = easy.
results.json에 region이 없으면(v1.1 이전 평가) 시드에서 다시 계산한다 (eval.grasp_yaw_offset_deg).
그룹(main = 본 ANN 200 ep, small = 작은 ANN 200 ep)은 seed 여러 개의 평균 [최소, 최대]를 따로 낸다.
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
    ("small", "작은 ANN 200 ep, seed 0 (대표)", "runs/act_small_n200_s0"),
    ("small", "작은 ANN 200 ep, seed 1", "runs/act_small_n200_s1"),
    ("small", "작은 ANN 200 ep, seed 2", "runs/act_small_n200_s2"),
]
GROUPS = {"main": "ANN ACT 200 ep", "small": "작은 ANN 200 ep (SNN 비교 기준)"}
AGG_KEYS = ("success_rate", "success_rate_ref_1p5cm", "final_xy_dist_median_mm", "num_forward_mean",
            "energy_mj_per_episode", "hard_success_rate", "hard_success_rate_ref", "easy_success_rate", "easy_success_rate_ref")

_ENV = None


def gmac_per_forward(ckpt: Path) -> float:
    from policy.checkpoint import load_policy
    from tools.profile_modules import profile

    policy, _ = load_policy(ckpt, "cpu")
    return profile(policy, 1)["inference_total"]["total"] / 2 / 1e9


def regions(res: dict) -> dict:
    """영역별 (에피소드 수, 3 cm, 1.5 cm). results.json에 region이 없으면 시드에서 계산."""
    global _ENV
    import eval as ev

    eps = res["episodes"]
    if any("region" not in e for e in eps):
        if _ENV is None:
            from sim.env import PickPlaceEnv
            _ENV = PickPlaceEnv(render=False)
        ecfg = ev.load_eval_config()
        eps = [{**e, "region": ev.region_of(ev.grasp_yaw_offset_deg(_ENV, e["seed"]), ecfg)} for e in eps]
    return ev.region_summary(eps)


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
    reg = regions(res)
    e_fwd = E_MAC_PJ * 1e-12 * g * 1e9 * 1e3                           # mJ / forward
    return {"name": name, "run": str(run.relative_to(REPO)) if run.is_absolute() else str(run),
            "num_episodes": res["config"]["data"]["num_episodes"], "seed": res["config"]["seed"],
            "hidden_dim": res["config"]["policy"]["hidden_dim"], "dim_feedforward": res["config"]["policy"]["dim_feedforward"],
            "selection_rule": sel["rule"], "num_dev_seeds": len(sel["dev_seeds"]),
            "selected_step": sel["selected_step"], "dev_success_rate": dev["success_rate"],
            "dev_success_rate_ref_1p5cm": dev["success_rate_ref_1p5cm"],
            "success_rate": s["success_rate"], "success_rate_ref_1p5cm": s["success_rate_ref_1p5cm"],
            "final_xy_dist_median_mm": 1000 * s["final_xy_dist_median"], "final_xy_dist_mean_mm": 1000 * s["final_xy_dist_mean"],
            "num_forward_mean": s["num_forward_mean"], "steps_mean": s["steps_mean"], "gmac_per_forward": g,
            "energy_mj_per_forward": e_fwd, "energy_mj_per_episode": e_fwd * s["num_forward_mean"],
            "hard_episodes": reg["region_hard"]["episodes"], "hard_success_rate": reg["region_hard"]["success_rate"],
            "hard_success_rate_ref": reg["region_hard"]["success_rate_ref_1p5cm"],
            "easy_episodes": reg["region_easy"]["episodes"], "easy_success_rate": reg["region_easy"]["success_rate"],
            "easy_success_rate_ref": reg["region_easy"]["success_rate_ref_1p5cm"],
            "failure_counts": s["failure_counts"]}


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def fmt(r: dict) -> str:
    fc = r["failure_counts"]
    f = "/".join(str(fc[k]) for k in ("grasp", "drop", "place", "timeout"))
    return (f"| {r['name']} | {r['selected_step'] // 1000}k | {pct(r['success_rate'])} | {pct(r['success_rate_ref_1p5cm'])} | "
            f"{r['final_xy_dist_median_mm']:.1f} | {pct(r['hard_success_rate'])} / {pct(r['hard_success_rate_ref'])} | "
            f"{pct(r['easy_success_rate'])} / {pct(r['easy_success_rate_ref'])} | {r['num_forward_mean']:.2f} | "
            f"{r['gmac_per_forward']:.3f} | {r['energy_mj_per_forward']:.1f} | {r['energy_mj_per_episode']:.0f} | {f} |")


def aggregate(rows: list[dict]) -> dict:
    agg = {k: {"mean": float(np.mean([r[k] for r in rows])), "min": float(np.min([r[k] for r in rows])),
               "max": float(np.max([r[k] for r in rows]))} for k in AGG_KEYS}
    agg["n_seeds"] = len(rows)
    agg["seeds"] = [r["seed"] for r in rows]
    agg["gmac_per_forward"] = rows[0]["gmac_per_forward"]
    agg["energy_mj_per_forward"] = rows[0]["energy_mj_per_forward"]
    return agg


def fmt_agg(label: str, a: dict) -> str:
    def m(k, scale=100.0, d=1, unit="%"):
        x = a[k]
        lo, hi = scale * x["min"], scale * x["max"]
        return f"{scale * x['mean']:.{d}f}{unit} [{lo:.{0 if unit == '%' else d}f}, {hi:.{0 if unit == '%' else d}f}]"

    return (f"| **{label}, seed {a['n_seeds']}개 평균 [최소, 최대]** | - | **{m('success_rate')}** | {m('success_rate_ref_1p5cm')} | "
            f"{m('final_xy_dist_median_mm', 1, 1, '')} | {m('hard_success_rate')} / {m('hard_success_rate_ref')} | "
            f"{m('easy_success_rate')} / {m('easy_success_rate_ref')} | {m('num_forward_mean', 1, 2, '')} | "
            f"{a['gmac_per_forward']:.3f} | {a['energy_mj_per_forward']:.1f} | {m('energy_mj_per_episode', 1, 0, '')} | - |")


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
    print("| 실행 | 선택 step | 3 cm | 1.5 cm | xy 중앙값 (mm) | hard 3 cm / 1.5 cm | easy 3 cm / 1.5 cm | forward/에피소드 "
          "| GMAC/forward | mJ/forward | mJ/에피소드 | 실패 파지/낙하/위치/시간 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    aggs = {}
    for grp, label in GROUPS.items():
        g = [r for r in rows.values() if r["group"] == grp]
        for r in g:
            print(fmt(r))
        if len(g) > 1:
            aggs[grp] = aggregate(g)
            print(fmt_agg(label, aggs[grp]))
    for r in rows.values():
        if r["group"] not in GROUPS:
            print(fmt(r))
    hard = next(iter(rows.values()))["hard_episodes"] if rows else None
    print(f"(hard = 파지 yaw가 기준에서 35° 이상, 공식 시드 중 {hard}개)")
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps({"e_mac_pj": E_MAC_PJ, "runs": rows, "group_aggregates": aggs}, indent=2,
                                          ensure_ascii=False))
    print(f"-> {args.json}")


if __name__ == "__main__":
    main()
