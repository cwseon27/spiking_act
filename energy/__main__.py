"""python -m energy --ckpt MODEL.pt --obs COMMON_OBS.pt --results results.json --out energy.json"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from energy.profile import profile_policy
from policy.checkpoint import interface_version, load_policy


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--obs", required=True, help="Same eval.py --dump-obs file for ALL compared policies")
    ap.add_argument("--results", help="This checkpoint's eval.py results, for episode energy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=None, help="Default: all dumped observations")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--e-mac-pj", type=float, default=4.6)
    ap.add_argument("--e-ac-pj", type=float, default=0.9)
    args = ap.parse_args()
    obs = torch.load(args.obs, map_location="cpu", weights_only=True)
    if str(obs.get("interface_version")) != interface_version():
        ap.error("Observation dump interface_version differs from the current interface")
    if not {"qpos", "images", "seed", "step", "note"} <= obs.keys() or "eval.py" not in obs["note"]:
        ap.error("Use actual observations saved by eval.py --dump-obs")
    if obs["qpos"].shape[1:] != (8,) or obs["images"].shape[1:] != (2, 3, 240, 320):
        ap.error("Observation dump does not match the raw Policy interface")
    policy, ck = load_policy(args.ckpt, args.device)
    report = profile_policy(policy, obs, args.samples, args.e_mac_pj, args.e_ac_pj)
    report.update(ckpt=str(Path(args.ckpt).resolve()), ckpt_sha256=sha256(args.ckpt),
                  ckpt_step=ck["step"], policy=ck["config"]["policy"], interface_version=interface_version(),
                  obs=str(Path(args.obs).resolve()), obs_sha256=sha256(args.obs),
                  obs_source_policy=obs.get("policy"), obs_source_ckpt=obs.get("ckpt"))
    if args.results:
        results = json.loads(Path(args.results).read_text())
        if (Path(results.get("ckpt") or "").resolve() != Path(args.ckpt).resolve()
                or results.get("ckpt_step") != ck["step"]):
            ap.error("--results must come from evaluating this exact checkpoint and step")
        mean_forward = float(results["summary"]["num_forward_mean"])
        report.update(results=str(Path(args.results).resolve()), seed_set=results["seed_set"],
                      eval_summary=results["summary"], energy_per_episode_mj=report["total"]["energy_mj"] * mean_forward)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"{report['total']['energy_mj']:.4f} mJ/forward, {report['samples']} observations -> {out}")


if __name__ == "__main__":
    main()
