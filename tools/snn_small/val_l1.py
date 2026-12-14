"""학습기와 같은 val 표본(400개, rng 0)으로 체크포인트의 val l1_infer를 잰다 (학습 없음).

python tools/snn_small/val_l1.py --ckpt A.pt [--ckpt B.pt ...] --out runs/small/diag/val_A.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.dataset import Normalizer, load_stats, make_datasets  # noqa: E402
from policy.checkpoint import load_policy  # noqa: E402
from policy.common import resolve_path  # noqa: E402
from train import evaluate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", action="append", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
res = {}
for path in a.ckpt:
    pol, ck = load_policy(path, "cuda")
    dc, tc = ck["config"]["data"], ck["config"]["train"]
    _, val_ds = make_datasets(pol.chunk_size, dc["num_episodes"], dc["episodes_dir"], dc["splits"])
    n = min(len(val_ds), tc["val_batches"] * tc["batch_size"])
    ids = sorted(np.random.default_rng(0).choice(len(val_ds), n, replace=False).tolist())
    loader = DataLoader(Subset(val_ds, ids), batch_size=2, num_workers=2)
    with torch.no_grad():
        m = evaluate(pol, loader, Normalizer(load_stats(resolve_path(dc["stats"]))))
    res[path] = dict(step=ck["step"], samples=n, **m)
    print(path, {k: round(v, 5) for k, v in m.items()})
Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
