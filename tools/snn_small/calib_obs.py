"""임계값 보정 입력: splits.json train 에피소드에서만 프레임 200개 (C0~C2).

python tools/snn_small/calib_obs.py --out runs/small/calib_obs_train.pt
선택 (고정 seed 0): numpy default_rng(0)으로 train 에피소드 200개 중 --frames개를 비복원 추출(200이면 전부, 순서는 섞임),
각 에피소드에서 프레임 1개를 균등 추출. 목록(episode, HDF5 seed, frame)은 파일 안 "frames"와 --list JSON에 기록.
policy.spiking_act.data_guard.check_calibration_obs로 평가 시드가 없음을 검사한 뒤 저장한다.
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
from policy.spiking_act.data_guard import CLEAN_SOURCE, check_calibration_obs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--list", default=None, help="프레임 목록 JSON (기본: --out과 같은 이름 .json)")
ap.add_argument("--frames", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
train = json.loads(Path("data/splits.json").read_text())["train"]
eps = [int(e) for e in rng.choice(train, size=a.frames, replace=a.frames > len(train))]
qpos, imgs, frames = [], [], []
for e in eps:
    with h5py.File(f"data/episodes/episode_{e:06d}.hdf5") as h:
        t = int(rng.integers(len(h["action"])))
        qpos.append(h["observations/qpos"][t])
        imgs.append(np.stack([h[f"observations/images/{c}"][t].transpose(2, 0, 1) for c in ("wrist", "third")]))
        frames.append(dict(episode=e, seed=int(h.attrs["seed"]), frame=t, num_steps=len(h["action"])))
obs = dict(qpos=torch.from_numpy(np.stack(qpos)), images=torch.from_numpy(np.stack(imgs)), frames=frames,
           source=CLEAN_SOURCE, selection=f"numpy default_rng({a.seed}): episodes = choice(splits.train, {a.frames}, "
           f"replace={a.frames > len(train)}); frame = integers(num_steps) per episode", interface_version=interface_version(),
           note="calibration input from train split only (tools/snn_small/calib_obs.py)")
summary = check_calibration_obs(obs)
torch.save(obs, a.out)
lst = Path(a.list or Path(a.out).with_suffix(".json"))
lst.write_text(json.dumps(dict(selection=obs["selection"], check=summary, frames=frames), indent=1) + "\n")
print("wrote", a.out, lst, summary)
