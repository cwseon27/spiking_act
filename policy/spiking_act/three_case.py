"""Prepare the three-case 10k/100k suite; execution requires --execute.

python -m policy.spiking_act.three_case --dry-run
python -m policy.spiking_act.three_case --execute
python -m policy.spiking_act.three_case --execute --resume

Existing two-case runners and model implementations are deliberately separate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIGS = Path(__file__).resolve().parent / "configs" / "three_case_100k"
CASES = ("encoder_only", "encoder_backbone", "backbone_only")
OVERFIT_STEPS, MAIN_STEPS = 10000, 100000


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def build_plan(out, device="cuda", cases=CASES, common_obs=None):
    cases = tuple(cases)
    if not cases or len(set(cases)) != len(cases) or any(c not in CASES for c in cases):
        raise ValueError("Choose unique cases from the three-case suite")
    out = Path(out)
    stages = []
    py = sys.executable
    for case in cases:
        cfg = yaml.safe_load((CONFIGS / f"{case}.yaml").read_text())
        assert cfg["train"]["num_steps"] == MAIN_STEPS
        run = out / f"overfit_{case}"
        cmd = [py, "-u", "-m", "policy.spiking_act.train", "--config", str(CONFIGS / f"{case}.yaml"),
               "--out", str(run), "--steps", str(OVERFIT_STEPS), "--num-episodes", "1", "--val-batches", "1",
               "--micro-batch-size", "2", "--workers", "2", "--precision", "fp16", "--device", device]
        stages += [dict(id=f"overfit_train_{case}", kind="train", case=case, cmd=cmd,
                        checkpoint=str(run / "last.pt"), steps=OVERFIT_STEPS),
                   dict(id=f"overfit_eval_{case}", kind="overfit_eval", case=case,
                        checkpoint=str(run / "last.pt"), results=str(run / "eval_seed0" / "results.json"),
                        cmd=[py, "-u", str(REPO / "eval.py"), "--policy", "spiking_act", "--ckpt", str(run / "last.pt"),
                             "--seeds", "0", "--save-video", "1", "--out", str(run / "eval_seed0"), "--device", device]),
                   dict(id=f"overfit_gate_{case}", kind="gate", case=case,
                        results=str(run / "eval_seed0" / "results.json"))]
    # Every case must pass its gate before any main training can start.
    for case in cases:
        run = out / case
        stages.append(dict(id=f"main_train_{case}", kind="train", case=case, steps=MAIN_STEPS,
            checkpoint=str(run / "last.pt"),
            cmd=[py, "-u", "-m", "policy.spiking_act.train", "--config", str(CONFIGS / f"{case}.yaml"),
                 "--out", str(run), "--steps", str(MAIN_STEPS), "--num-episodes", "200",
                 "--micro-batch-size", "2", "--workers", "2", "--precision", "fp16", "--device", device]))
    for case in cases:
        stages.append(dict(id=f"select_and_eval_{case}", kind="select", case=case,
            cmd=[py, "-u", "-m", "policy.spiking_act.select", "--run", str(out / case), "--final", "--device", device]))
    external_common_obs = str(common_obs) if common_obs is not None else None
    common_obs = Path(common_obs) if common_obs is not None else out / cases[0] / "eval_official" / "obs_dump.pt"
    for case in cases:
        run = out / case
        stages.append(dict(id=f"energy_{case}", kind="energy", case=case,
            checkpoint=str(run / "selected.pt"), obs=str(common_obs), results=str(run / "energy.json"),
            cmd=[py, "-u", "-m", "energy", "--ckpt", str(run / "selected.pt"), "--obs", str(common_obs),
                 "--results", str(run / "eval_official" / "results.json"), "--out", str(run / "energy.json"),
                 "--device", device]))
    stages.append(dict(id="report", kind="report"))
    return dict(cases=list(cases), out=str(out), device=device, overfit_steps=OVERFIT_STEPS, main_steps=MAIN_STEPS,
                main_initialization="independent ImageNet-backbone initialization; not the 1-episode overfit weights",
                backbone_readout="mean_t(input_proj(spikes_t)); real-valued (B,N,D) tokens",
                encoder_readout="mean_t(hidden_t); real-valued (B,S,D) memory",
                exec_horizon=20, temporal_ensembling=False, automatic_monitoring=False,
                external_common_obs=external_common_obs, stages=stages)


def check_gate(path):
    result = json.loads(Path(path).read_text())
    if result["seeds"] != [0] or result["summary"]["episodes"] != 1 or result["summary"]["num_success"] != 1:
        raise RuntimeError(f"Overfit seed-0 rollout failed; inspect {path} before main training")


def write_report(plan):
    root = Path(plan["out"])
    report = dict(plan=plan, cases={})
    lines = ["# Three-case T=4 results", "", "10k single-episode overfit gates → independent 100k main training.",
             "Dev 20 seeds select checkpoints; the shared evaluator runs 100 official seeds.",
             "Decoder/head/CVAE remain ANN. All energy rows use the same actual observation dump.", "",
             "| Case | Selected step | Success | xy median (mm) | mJ/forward | mJ/episode |",
             "|---|---:|---:|---:|---:|---:|"]
    hashes = set()
    for case in plan["cases"]:
        run = root / case
        selection = json.loads((run / "selection.json").read_text())
        evaluation = json.loads((run / "eval_official" / "results.json").read_text())
        energy = json.loads((run / "energy.json").read_text())
        assert energy["ckpt_sha256"] == selection["selected_sha256"]
        assert evaluation["seeds"] == list(range(100000, 100100))
        hashes.add(energy["obs_sha256"])
        report["cases"][case] = dict(selection=selection, evaluation=evaluation, energy=energy)
        s = evaluation["summary"]
        lines.append(f"| {case} | {selection['selected_step']} | {s['success_rate']:.1%} | "
                     f"{s['final_xy_dist_median'] * 1000:.2f} | {energy['total']['energy_mj']:.3f} | "
                     f"{energy['energy_per_episode_mj']:.3f} |")
    if len(hashes) != 1:
        raise ValueError("Energy comparisons require identical observation inputs")
    lines += ["", "Energy is a 45 nm arithmetic estimate (MAC 4.6 pJ, AC 0.9 pJ), not measured GPU power.",
              "Normalization, softmax, neuron updates, elementwise additions, memory and CVAE are excluded."]
    (root / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for case in plan["cases"]:
        rows = [json.loads(s) for s in (root / case / "metrics.jsonl").read_text().splitlines()]
        for split, key, style in (("train", "l1", "-"), ("val", "l1_infer", "--")):
            points = [r for r in rows if r["split"] == split]
            axes[0].plot([r["step"] for r in points], [r[key] for r in points], style, label=f"{case} {split}")
        item = report["cases"][case]
        axes[1].scatter(item["energy"]["energy_per_episode_mj"], item["evaluation"]["summary"]["success_rate"] * 100,
                        label=case)
    axes[0].set(xlabel="Training iteration", ylabel="Normalized L1", xlim=(0, MAIN_STEPS))
    axes[1].set(xlabel="Estimated arithmetic energy / episode (mJ)", ylabel="Success (%)", ylim=(0, 105))
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(root / "results.png", dpi=180)
    plt.close(fig)


def execute_plan(plan, resume=False):
    # This function is reachable only through explicit --execute.
    import torch
    root = Path(plan["out"])
    sources = {p for folder in ("policy", "energy", "sim") for p in (REPO / folder).rglob("*.py")
               if "tests" not in p.parts}
    sources.update(CONFIGS.glob("*.yaml"))
    sources.update((REPO / "configs").glob("*.yaml"))
    sources.update(REPO / p for p in ("configs/eval_seeds.json", "data/dataset.py", "data/splits.json",
                                     "data/dataset_stats.json", "train.py", "eval.py"))
    fingerprint = dict(plan=plan, files={str(p.relative_to(REPO)): digest(p) for p in sorted(sources)})
    if plan.get("external_common_obs") is not None:
        fingerprint["common_observation_sha256"] = digest(plan["external_common_obs"])
    manifest = root / "suite_manifest.json"
    if resume:
        if not manifest.exists() or json.loads(manifest.read_text()) != fingerprint:
            raise ValueError("Resume requires the same suite plan and source/config hashes")
    else:
        root.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps(fingerprint, indent=2))

    def status(stage, state, **extra):
        (root / "status.json").write_text(json.dumps(dict(stage=stage, state=state,
            updated_utc=datetime.now(timezone.utc).isoformat(), **extra), indent=2))

    try:
        for stage in plan["stages"]:
            status(stage["id"], "running")
            if stage["kind"] == "gate":
                check_gate(stage["results"])
            elif stage["kind"] == "report":
                write_report(plan)
            else:
                cmd = list(stage["cmd"])
                skip = False
                if stage["kind"] == "train" and Path(stage["checkpoint"]).exists():
                    ck = torch.load(stage["checkpoint"], map_location="cpu", weights_only=False)
                    step = ck["step"]
                    del ck
                    if step > stage["steps"]:
                        raise ValueError("Checkpoint exceeds planned iteration budget")
                    skip = step == stage["steps"]
                    cmd += ["--resume"]
                elif stage["kind"] == "overfit_eval":
                    meta = Path(stage["results"]).with_name("input.json")
                    skip = (meta.exists() and Path(stage["results"]).exists()
                            and json.loads(meta.read_text()).get("sha256") == digest(stage["checkpoint"]))
                elif stage["kind"] == "energy" and Path(stage["results"]).exists():
                    saved = json.loads(Path(stage["results"]).read_text())
                    skip = (saved.get("ckpt_sha256") == digest(stage["checkpoint"])
                            and saved.get("obs_sha256") == digest(stage["obs"]))
                if not skip:
                    with (root / f"{stage['id']}.log").open("a", buffering=1) as log:
                        subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
                if stage["kind"] == "train":
                    ck = torch.load(stage["checkpoint"], map_location="cpu", weights_only=False)
                    step = ck["step"]
                    del ck
                    if step != stage["steps"]:
                        raise RuntimeError("Training interrupted before the planned iteration; resume the suite")
                if stage["kind"] == "overfit_eval":
                    Path(stage["results"]).with_name("input.json").write_text(json.dumps(dict(sha256=digest(stage["checkpoint"]))))
            status(stage["id"], "complete")
        status("all", "complete", report=str(root / "RESULTS.md"))
    except BaseException as exc:
        status(stage["id"], "failed", error=repr(exc))
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/b_t4_three_case_100k", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    ap.add_argument("--common-obs", type=Path, help="Existing eval.py observation dump shared with earlier models")
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true", help="Explicitly start experiments")
    action.add_argument("--dry-run", action="store_true", help="Print the plan only (also the default)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.resume and not args.execute:
        ap.error("--resume requires --execute")
    plan = build_plan(args.out, args.device, args.cases, args.common_obs)
    if args.execute:
        execute_plan(plan, args.resume)
    else:
        print(json.dumps(dict(execution_started=False, **plan), indent=2))


if __name__ == "__main__":
    main()
