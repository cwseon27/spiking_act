"""체크포인트 선택 (PLAN.md Phase 5): 학습 폴더의 step_*.pt를 전부 dev 시드로 평가해 하나를 고른다.

python tools/select_ckpt.py runs/act_n200_s0 [--jobs 5] [--every 10000]

- 각 체크포인트: `eval.py --seed-set dev` (dev 시드 200000~200099 100개, 공식 시드는 쓰지 않음) -> <run>/eval_step_XXXXXX_dev/
  이미 results.json이 있고 시드가 현재 dev 시드와 같으면 다시 돌리지 않는다. 시드가 다르면(예: v1.0의 dev 20개) 멈춘다:
  옛 결과를 옮긴 뒤 다시 실행한다.
- 선택 기준 (v1.2, 고정. SNN 결과를 본 뒤에는 바꾸지 않는다):
    후보 = dev 3 cm 성공률이 그 실행의 최고값에서 2%p 이내(포함)인 체크포인트 (최고값 기준 한 번만, 쌍 비교 아님)
    후보 중 1.5 cm 성공률 최대 -> 최종 xy 거리 중앙값 최소 -> 앞 step.
  (v1.0: 3 cm -> xy 중앙값 -> 앞 step, dev 20개. v1.1: 3 cm -> 1.5 cm -> xy 중앙값 -> 앞 step, dev 100개.)
- 출력
    <run>/ckpt_selection.json   step별 dev 결과, val l1_infer, 선택된 step
    <run>/ckpt_selection.png    step별 dev 성공률 (3 cm, 1.5 cm)과 val l1_infer 곡선 (그림 2개, 같은 x축)
    <run>/selected.pt           선택된 step_XXXXXX.pt로의 심볼릭 링크
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


RULE_VERSION = "v1.2"
TOL_3CM = 0.02   # 2%p
RULE = ("후보: dev 3 cm 성공률 >= (실행 최고값 - 2%p) (최고값 기준 한 번만) -> "
        "후보 중 1.5 cm 성공률 최대 -> 최종 xy 거리 중앙값 최소 -> 앞 step")


def rank_key(r: dict) -> tuple:
    """후보 안에서의 순위 (작을수록 좋음)."""
    return (-r["success_rate_ref_1p5cm"], r["final_xy_dist_median"], r["step"])


def candidates(rows: list[dict], tol: float = TOL_3CM) -> list[dict]:
    """3 cm 성공률이 최고값 - tol 이상인 체크포인트. 부동소수 오차(0.98 vs 1.00 - 0.02)는 1e-9로 흡수."""
    top = max(r["success_rate"] for r in rows)
    return [r for r in rows if r["success_rate"] >= top - tol - 1e-9]


def select(rows: list[dict], tol: float = TOL_3CM) -> dict:
    return min(candidates(rows, tol), key=rank_key)


def dev_eval(run: Path, ckpt: Path, policy: str, dev_seeds: list[int]) -> dict:
    out = run / f"eval_{ckpt.stem}_dev"
    res = out / "results.json"
    if res.exists() and json.loads(res.read_text())["seeds"] != dev_seeds:
        raise SystemExit(f"{res}: 현재 dev 시드와 다른 결과 (옛 규칙?). 폴더를 옮긴 뒤 다시 실행한다")
    if not res.exists():
        log = run / f"eval_{ckpt.stem}_dev.log"
        cmd = [sys.executable, str(REPO / "eval.py"), "--policy", policy, "--ckpt", str(ckpt), "--seed-set", "dev",
               "--out", str(out)]
        with open(log, "w") as f:
            subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT, cwd=REPO)
    return json.loads(res.read_text())


def val_curve(run: Path) -> list[dict]:
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    val = {r["step"]: r for r in rows if r["split"] == "val"}     # 재개 시 중복 step은 마지막 값
    return [val[s] for s in sorted(val)]


def plot(run: Path, sel: dict, val: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, ink, ink2, grid = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    steps = [r["step"] for r in sel["checkpoints"]]
    s3 = [100 * r["success_rate"] for r in sel["checkpoints"]]
    s15 = [100 * r["success_rate_ref_1p5cm"] for r in sel["checkpoints"]]
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.4), sharex=True, gridspec_kw={"hspace": 0.28})
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(ink2)
        ax.tick_params(colors=ink2, labelsize=9)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axvline(sel["selected_step"], color=ink2, linewidth=1, linestyle=(0, (3, 3)))
    ax = axes[0]
    top = max(s3)
    ax.axhspan(top - 100 * TOL_3CM, top, color=blue, alpha=0.10, linewidth=0, label="후보 범위 (3 cm 최고 - 2%p)")
    ax.plot(steps, s3, color=blue, linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5,
            label="3 cm (공식 기준)")
    ax.plot(steps, s15, color=orange, linewidth=2, marker="s", markersize=7, markeredgecolor="white", markeredgewidth=1.5,
            label="1.5 cm (참고 기준)")
    ax.set_ylim(-3, 103)
    ax.set_ylabel("dev 성공률 (%)", color=ink)
    ax.set_title(f"{run.name}: dev 시드 {len(sel['dev_seeds'])}개 성공률 (선택 step {sel['selected_step']:,})", color=ink, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=ink)
    i = steps.index(sel["selected_step"])
    ax.annotate(f"{s3[i]:.0f}%", (steps[i], s3[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9,
                color=ink)
    ax = axes[1]
    ax.plot([r["step"] for r in val], [r["l1_infer"] for r in val], color=blue, linewidth=2)
    ax.set_ylabel("val l1_infer (정규화)", color=ink)
    ax.set_xlabel("학습 step", color=ink)
    ax.set_title("val l1_infer (predict_chunk 경로, 1k step마다)", color=ink, fontsize=11, loc="left")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def set_korean_font() -> None:
    import matplotlib
    from matplotlib import font_manager

    for name in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "UnDotum", "Baekmuk Gulim"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            matplotlib.rcParams["font.family"] = name
            break
    matplotlib.rcParams["axes.unicode_minus"] = False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--policy", default=None, help="기본: run/config.yaml의 policy.name")
    ap.add_argument("--jobs", type=int, default=5, help="동시에 돌리는 eval.py 프로세스 수")
    ap.add_argument("--every", type=int, default=10000, help="이 간격의 step 체크포인트만 평가")
    args = ap.parse_args()
    import yaml

    run = args.run
    policy = args.policy or yaml.safe_load((run / "config.yaml").read_text())["policy"]["name"]
    ckpts = sorted(p for p in run.glob("step_*.pt") if int(p.stem.split("_")[1]) % args.every == 0)
    if not ckpts:
        raise SystemExit(f"{run}에 step_*.pt가 없다")
    sys.path.insert(0, str(REPO))
    from eval import eval_seeds, load_eval_config

    dev_seeds = eval_seeds(load_eval_config(), seed_set="dev")
    with ThreadPoolExecutor(args.jobs) as ex:
        results = list(ex.map(lambda c: dev_eval(run, c, policy, dev_seeds), ckpts))
    val = val_curve(run)
    val_at = {r["step"]: r["l1_infer"] for r in val}
    rows = []
    for c, r in zip(ckpts, results):
        s = r["summary"]
        assert r["seed_set"] == "dev", "체크포인트 선택은 dev 시드로만"
        rows.append({"step": int(c.stem.split("_")[1]), "ckpt": c.name, "success_rate": s["success_rate"],
                     "success_rate_ref_1p5cm": s["success_rate_ref_1p5cm"],
                     "final_xy_dist_median": s["final_xy_dist_median"], "num_forward_mean": s["num_forward_mean"],
                     "failure_counts": s.get("failure_counts"), "region_hard": s.get("region_hard"),
                     "region_easy": s.get("region_easy"), "val_l1_infer": val_at.get(int(c.stem.split("_")[1]))})
    best = select(rows)
    cand = {r["step"] for r in candidates(rows)}
    for r in rows:
        r["candidate"] = r["step"] in cand
    sel = {"run": str(run), "rule": RULE, "rule_version": RULE_VERSION, "tol_3cm": TOL_3CM,
           "dev_seeds": results[0]["seeds"], "selected_step": best["step"], "selected_ckpt": best["ckpt"],
           "checkpoints": rows}
    (run / "ckpt_selection.json").write_text(json.dumps(sel, indent=2, ensure_ascii=False))
    link = run / "selected.pt"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(best["ckpt"])
    set_korean_font()
    plot(run, sel, val, run / "ckpt_selection.png")
    for r in rows:
        mark = "  <- 선택" if r is best else ("  (후보)" if r["candidate"] else "")
        print(f"step {r['step']:6d}: dev {r['success_rate'] * 100:5.1f}% (1.5 cm {r['success_rate_ref_1p5cm'] * 100:5.1f}%) "
              f"xy 중앙 {r['final_xy_dist_median'] * 1000:6.1f} mm  val l1_infer {r['val_l1_infer'] or float('nan'):.4f}"
              f"  실패 {r['failure_counts']}{mark}")
    print(f"선택: {best['ckpt']} -> {run / 'selected.pt'}, 그림 {run / 'ckpt_selection.png'}")


if __name__ == "__main__":
    main()
