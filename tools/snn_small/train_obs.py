"""학습 에피소드에서 보정용 관측 200개를 뽑는다 (공식 시드 관측을 쓰지 않는 임계값 보정 확인용).

python tools/snn_small/train_obs.py --out runs/small/train_obs.pt
splits.json train 200개 에피소드마다 프레임 1개 (rng seed 0, 균등). 형식은 eval.py --dump-obs와 같다 (qpos, images [wrist, third] CHW).
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from policy.checkpoint import interface_version  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
rng = np.random.default_rng(0)
ids = json.loads(Path("data/splits.json").read_text())["train"]
qpos, imgs, meta = [], [], []
for i in ids:
    with h5py.File(f"data/episodes/episode_{i:06d}.hdf5") as h:
        t = int(rng.integers(len(h["action"])))
        qpos.append(h["observations/qpos"][t])
        imgs.append(np.stack([h[f"observations/images/{c}"][t].transpose(2, 0, 1) for c in ("wrist", "third")]))
        meta.append((i, t))
torch.save(dict(qpos=torch.from_numpy(np.stack(qpos)), images=torch.from_numpy(np.stack(imgs)),
                seed=torch.tensor([m[0] for m in meta]), step=torch.tensor([m[1] for m in meta]), policy=None, ckpt=None,
                interface_version=interface_version(),
                note="train episodes, 1 random frame each (tools/snn_small/train_obs.py); not eval.py --dump-obs"), a.out)
print("wrote", a.out, len(meta))
