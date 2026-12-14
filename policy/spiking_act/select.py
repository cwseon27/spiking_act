"""Freeze checkpoint selection on 20 dev seeds, then optionally evaluate 100 official seeds.

python -m policy.spiking_act.select --run runs/snn_encoder --final

All rollouts use the shared eval.py and configs/eval.yaml. A saved selection
is immutable: rerunning verifies and reuses it, never selects using official
outcomes. Official evaluation saves three videos and 64 actual observations.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from energy.__main__ import sha256
from policy.common import REPO_ROOT


def selection_key(candidate):
    s = candidate["summary"]
    return -s["success_rate"], s["final_xy_dist_median"], candidate["step"]


def evaluate(ckpt, out, seed_set, device, final=False):
    cmd = [sys.executable, str(REPO_ROOT / "eval.py"), "--policy", "spiking_act", "--ckpt", str(ckpt),
           "--seed-set", seed_set, "--out", str(out), "--device", device]
    if final:
        cmd += ["--save-video", "3", "--dump-obs", "64"]
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    return json.loads((out / "results.json").read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--final", action="store_true", help="After freezing dev selection, run official final evaluation")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    frozen, selected, official = run / "selection.json", run / "selected.pt", run / "eval_official"
    if frozen.exists():
        selection = json.loads(frozen.read_text())
        if not selected.exists() or sha256(selected) != selection["selected_sha256"]:
            ap.error("Frozen selected.pt has changed or is missing")
        print(f"Reusing frozen dev selection: step {selection['selected_step']}", flush=True)
    else:
        if (official / "results.json").exists():
            ap.error("Official results already exist without a frozen selection")
        by_step = {}
        reference = None
        for ckpt in sorted(run.glob("step_*.pt")) + [run / "best.pt", run / "last.pt"]:
            if not ckpt.exists():
                continue
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            if ck["step"] < 1:
                continue
            identity = {k: ck["config"][k] for k in ("policy", "data", "seed")}
            if reference is not None and reference != identity:
                ap.error(f"Mixed experiments in {run}: {ckpt.name}")
            reference = identity
            by_step.setdefault(ck["step"], ckpt)
            del ck
        if not by_step:
            ap.error("No trained checkpoints found")
        candidates = []
        for step, ckpt in sorted(by_step.items()):
            out = run / "dev_selection" / f"step_{step:06d}"
            digest = sha256(ckpt)
            meta = out / "input.json"
            if meta.exists() and json.loads(meta.read_text()).get("sha256") == digest and (out / "results.json").exists():
                res = json.loads((out / "results.json").read_text())
            else:
                res = evaluate(ckpt, out, "dev", args.device)
                meta.write_text(json.dumps(dict(ckpt=str(ckpt), sha256=digest)))
            if res["seed_set"] != "dev" or res["seeds"] != list(range(200000, 200020)):
                ap.error("Selection requires exactly the shared 20 dev seeds")
            candidates.append(dict(ckpt=str(ckpt), step=step, sha256=digest, summary=res["summary"]))
        winner = min(candidates, key=selection_key)
        shutil.copyfile(winner["ckpt"], selected)
        selection = dict(selected_step=winner["step"], selected_sha256=sha256(selected), candidates=candidates,
                         rule="dev success rate descending, final xy median ascending, step ascending",
                         official_used_for_selection=False)
        frozen.write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n")
        print(f"Frozen dev selection: step {winner['step']} -> {selected}", flush=True)
    if args.final:
        if (official / "results.json").exists():
            res = json.loads((official / "results.json").read_text())
            meta = official / "input.json"
            if not meta.exists() or json.loads(meta.read_text()).get("sha256") != selection["selected_sha256"]:
                ap.error("Existing official results do not verify the frozen checkpoint")
        else:
            res = evaluate(selected, official, "official", args.device, final=True)
            (official / "input.json").write_text(json.dumps(dict(sha256=selection["selected_sha256"])))
        if res["seeds"] != list(range(100000, 100100)) or res["seed_set"] != "official":
            ap.error("Final report requires exactly the shared 100 official seeds")
        print(json.dumps(res["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
