"""Run both B experiments through overfit, full training, dev selection and final reporting.

python -m policy.spiking_act.run --out runs/b_t4 --micro-batch-size 2

Every rollout is delegated to the unchanged eval.py. Stages run sequentially
on one GPU. Interrupted training resumes from last.pt, including optimizer,
scaler, RNG and batch order. Failed overfit checks stop before official seeds.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from energy.__main__ import sha256
from policy.checkpoint import save_checkpoint
from policy.common import REPO_ROOT
from policy.registry import build_policy

CASES = ("encoder", "encoder_backbone")
CONFIGS = REPO_ROOT / "policy" / "spiking_act" / "configs"


def checkpoint_step(path):
    if not path.exists():
        return 0
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return int(ck["step"])


def write_report(root, ann_reference):
    reference = json.loads(ann_reference.read_text())
    report = dict(ann_energy_reference=reference, cases={})
    lines = ["# 담당 B: T=4 실험 결과", "",
             "train 200 / val 20, 학습 seed 0. dev 20개로 체크포인트를 고정한 후 공식 100개로 평가했다.",
             "exec_horizon=20, temporal ensembling=false. 두 SNN과 ANN에 같은 obs_dump를 사용했다.", "",
             "| 케이스 | 성공률 3 cm | 성공률 1.5 cm | xy 중앙값 (mm) | forward/ep | 에너지/forward (mJ) | 에너지/ep (mJ) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for case in CASES:
        run = root / case
        res = json.loads((run / "eval_official" / "results.json").read_text())
        energy = json.loads((run / "energy.json").read_text())
        selection = json.loads((run / "selection.json").read_text())
        if energy["obs_sha256"] != reference["obs_sha256"]:
            raise ValueError("All energy rows must use exactly the same observation dump")
        s = res["summary"]
        report["cases"][case] = dict(summary=s, energy=energy, selection=selection,
                                    energy_forward_reduction_vs_ann=1 - energy["total"]["energy_mj"] / reference["total"]["energy_mj"])
        lines.append(f"| {case} | {s['success_rate']:.1%} | {s['success_rate_ref_1p5cm']:.1%} | "
                     f"{s['final_xy_dist_median'] * 1000:.2f} | {s['num_forward_mean']:.2f} | "
                     f"{energy['total']['energy_mj']:.3f} | {energy['energy_per_episode_mj']:.3f} |")
    lines += ["", f"ANN 연산량 기준 에너지: {reference['total']['energy_mj']:.3f} mJ/forward.",
              "ANN 학습 체크포인트가 제공되지 않은 경우 이 값은 미학습 ANN 구조의 연산량 기준이며 ANN 성공률은 보고하지 않는다.", "",
              "에너지는 45 nm 산술 연산 추정값이다 (MAC 4.6 pJ, AC 0.9 pJ). 실제 GPU 전력이 아니다.",
              "analog attention matmul과 RGB 입력 첫 convolution은 MAC으로 남는다. 실제 T회 호출과 층별 이벤트를 센다.",
              "정규화·softmax·뉴런 갱신·메모리 접근·CVAE는 집계에서 제외한다.", "",
              "설정, 시드, 체크포인트 선택 이력, 입력 SHA-256, 층별 발화율은 summary.json과 각 energy.json에 있다."]
    (root / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for case in CASES:
        records = [json.loads(line) for line in (root / case / "metrics.jsonl").read_text().splitlines()]
        for split, key, style in (("train", "l1", "-"), ("val", "l1_infer", "--")):
            rows = [r for r in records if r["split"] == split]
            axes[0].plot([r["step"] for r in rows], [r[key] for r in rows], style, label=f"{case} {split}")
        c = report["cases"][case]
        axes[1].scatter(c["energy"]["energy_per_episode_mj"], c["summary"]["success_rate"] * 100, label=case)
    axes[0].set(xlabel="Training steps", ylabel="Normalized L1")
    axes[1].set(xlabel="Estimated arithmetic energy / episode (mJ)", ylabel="Success (3 cm, %)", ylim=(0, 105))
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(root / "results.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--overfit-steps", type=int, default=10000)
    ap.add_argument("--micro-batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ann-ckpt", help="Optional A-provided trained ANN, used only as the common energy reference")
    args = ap.parse_args()
    if min(args.steps, args.overfit_steps, args.micro_batch_size) < 1:
        ap.error("Step counts and microbatch size must be positive")
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    sources = [p for folder in (REPO_ROOT / "policy", REPO_ROOT / "energy", REPO_ROOT / "configs")
               for p in folder.rglob("*") if p.suffix in (".py", ".yaml", ".json")]
    sources += [REPO_ROOT / name for name in ("train.py", "eval.py", "data/dataset.py", "data/splits.json", "data/dataset_stats.json")]
    files = {str(p.relative_to(REPO_ROOT)): sha256(p) for p in sorted(sources)}
    manifest = root / "manifest.json"
    settings = {k: v for k, v in vars(args).items() if k != "out"}
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old["files"] != files or old["settings"] != settings:
            ap.error("Source/config/settings changed; use a new --out to preserve this experiment")
    else:
        manifest.write_text(json.dumps(dict(files=files, settings=settings,
                                           started_utc=datetime.now(timezone.utc).isoformat()), indent=2))

    def run_stage(name, cmd):
        status = dict(stage=name, state="running", command=cmd, updated_utc=datetime.now(timezone.utc).isoformat())
        (root / "status.json").write_text(json.dumps(status, indent=2))
        log_path = root / f"{name}.log"
        print(f"{name}: {log_path}", flush=True)
        with log_path.open("a", buffering=1) as log:
            result = subprocess.run(cmd, cwd=REPO_ROOT, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT)
        status.update(state="complete" if result.returncode == 0 else "failed", returncode=result.returncode,
                      updated_utc=datetime.now(timezone.utc).isoformat())
        (root / "status.json").write_text(json.dumps(status, indent=2))
        if result.returncode:
            raise RuntimeError(f"{name} failed; inspect {log_path}")

    def train(case, overfit=False):
        out = root / (f"overfit_{case}" if overfit else case)
        steps = args.overfit_steps if overfit else args.steps
        last = out / "last.pt"
        if checkpoint_step(last) >= steps:
            return
        cmd = [sys.executable, "-u", "-m", "policy.spiking_act.train", "--config", str(CONFIGS / f"{case}.yaml"),
               "--out", str(out), "--steps", str(steps), "--micro-batch-size", str(args.micro_batch_size),
               "--workers", str(args.workers), "--device", args.device]
        if last.exists():
            cmd += ["--resume"]
        if overfit:
            cmd += ["--num-episodes", "1", "--val-batches", "1"]
        run_stage(f"train_{out.name}", cmd)
        if checkpoint_step(last) != steps:
            raise RuntimeError("Training was interrupted before requested steps; rerun the same pipeline to resume")

    for case in CASES:
        train(case, overfit=True)
        out = root / f"overfit_{case}"
        if not (out / "eval_seed0" / "results.json").exists():
            run_stage(f"overfit_eval_{case}", [sys.executable, "-u", "eval.py", "--policy", "spiking_act", "--ckpt",
                                               str(out / "last.pt"), "--seeds", "0", "--save-video", "1", "--out",
                                               str(out / "eval_seed0"), "--device", args.device])
        overfit = json.loads((out / "eval_seed0" / "results.json").read_text())
        if overfit["summary"]["num_success"] != 1:
            raise RuntimeError(f"{case} failed the seed-0 overfit rollout; inspect video before full training")
    for case in CASES:
        train(case)
        run_stage(f"select_and_eval_{case}", [sys.executable, "-u", "-m", "policy.spiking_act.select", "--run",
                                              str(root / case), "--final", "--device", args.device])
    common_obs = root / CASES[0] / "eval_official" / "obs_dump.pt"
    for case in CASES:
        run_stage(f"energy_{case}", [sys.executable, "-u", "-m", "energy", "--ckpt", str(root / case / "selected.pt"),
                                     "--obs", str(common_obs), "--results", str(root / case / "eval_official" / "results.json"),
                                     "--out", str(root / case / "energy.json"), "--device", args.device])
    ann_ckpt = Path(args.ann_ckpt).resolve() if args.ann_ckpt else root / "ann_operation_reference.pt"
    if not args.ann_ckpt and not ann_ckpt.exists():
        cfg = yaml.safe_load((REPO_ROOT / "configs" / "act.yaml").read_text())
        cfg["policy"]["pretrained_backbone"] = False
        cfg["meta"] = dict(note="Untrained ANN architecture reference for operation counts; no ANN success claims")
        torch.manual_seed(0)
        policy = build_policy(cfg)
        save_checkpoint(ann_ckpt, policy, cfg, 0)
        del policy
    ann_energy = root / "ann_energy.json"
    run_stage("energy_ann", [sys.executable, "-u", "-m", "energy", "--ckpt", str(ann_ckpt), "--obs", str(common_obs),
                             "--out", str(ann_energy), "--device", args.device])
    write_report(root, ann_energy)
    (root / "status.json").write_text(json.dumps(dict(stage="all", state="complete", report=str(root / "RESULTS.md"))))
    print(f"Completed: {root / 'RESULTS.md'}", flush=True)


if __name__ == "__main__":
    main()
