"""C0~C2 설정: 실행의 ANN으로 임계값을 학습 분할 입력에서 보정하고 B2와 같은 학습 설정(BN affine + 증류)을 만든다.

python tools/snn_small/make_clean_config.py --ann ANN.pt --calib-obs runs/small/calib_obs_train.pt --train-seed 0 --name c0
-> runs/small/configs/c0.yaml (cfg["calibration"]에 출처, 프레임 목록, ANN 경로/sha256, 임계값, 층별 통계)
   runs/small/c0_calibration.json
방법은 B2와 같다: 양수 ReLU 출력의 p99, 배치마다 최대 20만 개 표본(seed 0). 다른 점은 입력(학습 분할 200프레임)뿐.
"""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from policy.checkpoint import load_policy  # noqa: E402
from policy.spiking_act.data_guard import check_calibration_obs, check_config_calibration  # noqa: E402
from tools.snn_small.calibrate import collect_thresholds, snn_config  # noqa: E402


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("--ann", required=True)
ap.add_argument("--calib-obs", required=True)
ap.add_argument("--train-seed", type=int, required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--out", type=Path, default=Path("runs/small"))
ap.add_argument("--q", type=float, default=0.99)
a = ap.parse_args()
obs = torch.load(a.calib_obs, map_location="cpu", weights_only=False)
check = check_calibration_obs(obs)
pol, ck = load_policy(a.ann, "cpu")
thr, rows = collect_thresholds(pol, obs["images"], a.q, verbose=False)
cfg = snn_config(ck["config"], thr)
cfg["seed"] = int(a.train_seed)
cfg["policy"]["backbone_norm"] = "affine_frozen_batchnorm2d"
cal = dict(source=obs["source"], calib_obs=str(Path(a.calib_obs).resolve()), calib_obs_sha256=sha256(a.calib_obs),
           selection=obs["selection"], frames=obs["frames"], check=check,
           ann=str(Path(a.ann).resolve()), ann_sha256=sha256(a.ann), ann_step=ck["step"],
           method=f"theta = p{a.q * 100:g} of positive ReLU outputs per LIF site; <=200000 values per batch (seed 0)",
           thresholds=thr)
cfg["calibration"] = cal
cfg["note"] = f"{a.name}: clean calibration (train split), BN affine trainable, distill layer1-4, train seed {a.train_seed}"
check_config_calibration(cfg)
(a.out / "configs").mkdir(parents=True, exist_ok=True)
(a.out / "configs" / f"{a.name}.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
(a.out / f"{a.name}_calibration.json").write_text(json.dumps({**{k: v for k, v in cal.items() if k != "frames"},
                                                             "stats": rows}, indent=1) + "\n")
print(a.name, "theta", {k.replace("trunk.", ""): round(v, 3) for k, v in thr.items()})
