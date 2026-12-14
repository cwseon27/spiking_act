"""Continue a prepared copy of a completed run, then evaluate and compare.

python -m policy.spiking_act.continue_training --out runs/b_t4_100k

Preparation provenance is stored in continuation.json. Training uses the original
trainer and restores optimizer, scaler, RNG and sampler position. This is a
sequential job runner, with no scheduled monitoring or chat notifications.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

from energy.__main__ import sha256
from policy.common import REPO_ROOT
from policy.spiking_act.run import CASES, write_report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    root = args.out.resolve()
    continuation = json.loads((root / "continuation.json").read_text())
    source = Path(continuation["source_run"])
    target = continuation["target_steps"]
    status_file = root / "continuation_status.json"

    def status(stage, state, **extra):
        status_file.write_text(json.dumps(dict(stage=stage, state=state, pid=os.getpid(),
                                               updated_utc=datetime.now(timezone.utc).isoformat(), **extra), indent=2))

    def run(stage, cmd):
        status(stage, "running", command=cmd)
        print(stage, flush=True)
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    try:
        for name, digest in continuation["source_files"].items():
            if sha256(REPO_ROOT / name) != digest:
                raise RuntimeError(f"Training source/config changed: {name}")
        run("training_and_evaluation", [sys.executable, "-u", "-m", "policy.spiking_act.run", "--out", str(root),
                                         "--steps", str(target), "--micro-batch-size", "2", "--workers", "2",
                                         "--device", args.device])
        # The old 64 actual observations let all four model rows use identical
        # inputs. Preserve the new-policy observation profiles separately.
        common_obs = source / "encoder" / "eval_official" / "obs_dump.pt"
        for case in CASES:
            energy = root / case / "energy.json"
            if not (energy.parent / "energy_new_observations.json").exists():
                shutil.copyfile(energy, energy.parent / "energy_new_observations.json")
            run(f"common_observation_energy_{case}", [sys.executable, "-u", "-m", "energy", "--ckpt",
                str(root / case / "selected.pt"), "--obs", str(common_obs), "--results",
                str(root / case / "eval_official" / "results.json"), "--out", str(energy), "--device", args.device])
        status("comparison_report", "running")
        ann = root / "ann_energy.json"
        if not (root / "ann_energy_new_observations.json").exists():
            shutil.copyfile(ann, root / "ann_energy_new_observations.json")
        shutil.copyfile(source / "ann_energy.json", ann)
        write_report(root, ann)
        current = json.loads((root / "summary.json").read_text())
        previous = json.loads((source / "summary.json").read_text())
        comparison = dict(source_run=str(source), current_run=str(root), target_steps=target,
                          common_obs=str(common_obs), common_obs_sha256=sha256(common_obs), cases={})
        lines = ["", "## 30k → 100k 학습 예산 비교", "",
                 "기존 30k 상태에서 optimizer·AMP scaler·RNG·sampler를 복원해 총 100k까지 학습했다.",
                 "최종 선택은 dev 20개 시드만 사용한다. 선택된 step은 학습 예산과 다를 수 있다.",
                 "에너지는 30k 때의 같은 실제 관측 64개로 다시 측정했다.", "",
                 "| 모델 | 학습 예산 | 선택 step | 성공률 | mJ/forward | mJ/episode |",
                 "|---|---:|---:|---:|---:|---:|"]
        for case in CASES:
            a, b = previous["cases"][case], current["cases"][case]
            assert a["energy"]["obs_sha256"] == b["energy"]["obs_sha256"] == comparison["common_obs_sha256"]
            rows = [json.loads(s) for s in (root / case / "metrics.jsonl").read_text().splitlines()]
            final_train = next(r for r in reversed(rows) if r["split"] == "train")
            final_val = next(r for r in reversed(rows) if r["split"] == "val")
            assert final_train["step"] == final_val["step"] == target
            comparison["cases"][case] = dict(baseline=a, extended=b, final_train=final_train, final_val=final_val,
                success_change_percentage_points=100 * (b["summary"]["success_rate"] - a["summary"]["success_rate"]),
                optimizer_updates=target - sum(r["split"] == "amp" and r.get("optimizer_update_skipped", False) for r in rows))
            for budget, item in ((30000, a), (target, b)):
                lines.append(f"| {case} | {budget} | {item['selection']['selected_step']} | "
                             f"{item['summary']['success_rate']:.1%} | {item['energy']['total']['energy_mj']:.3f} | "
                             f"{item['energy']['energy_per_episode_mj']:.3f} |")
        (root / "comparison_30k_100k.json").write_text(json.dumps(comparison, indent=2, ensure_ascii=False))
        with (root / "RESULTS.md").open("a") as f:
            f.write("\n".join(lines) + "\n")
        run("dataset_initial_state_demonstrations", [sys.executable, "-u", "-m", "policy.spiking_act.dataset_rollout",
            "--checkpoint-root", str(root), "--out", str(root / "dataset_rollout"), "--episodes", "200", "201", "202",
            "--device", args.device])
        status("all", "complete", report=str(root / "RESULTS.md"))
        print(f"Completed: {root / 'RESULTS.md'}", flush=True)
    except BaseException as exc:
        status("pipeline", "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
