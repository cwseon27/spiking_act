"""평가 시드 관측이 보정, λ 결정, 학습에 들어가지 않았는지 검사한다 (C0~C2, 2026-12-14).

평가 시드: configs/eval_seeds.json의 official(100000~)과 dev(200000~), 그리고 100000 이상 전부.
수집(학습/val) 에피소드의 seed는 HDF5 attrs["seed"]이며 0 ~ 99999이다 (CLAUDE.md 규칙).

check_calibration_obs(obs)        보정 입력이 splits.json train 에피소드에서만 뽑혔는지 (프레임 목록 포함)
check_datasets(train_ds, val_ds)  학습(λ 결정 포함)과 val 데이터의 에피소드가 train/val 분할이고 seed < 100000인지
check_config_calibration(cfg)     config의 임계값이 깨끗한 보정 기록(cfg["calibration"])을 갖는지
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py

from policy.common import resolve_path

EVAL_SEED_MIN = 100000
CLEAN_SOURCE = "train_split"


class EvalDataLeak(RuntimeError):
    pass


def eval_seeds() -> set[int]:
    raw = json.loads(Path(resolve_path("configs/eval_seeds.json")).read_text())
    out = set()
    for v in raw.values():
        if isinstance(v, list):
            out |= {int(s) for s in v}
        elif isinstance(v, dict):
            for w in v.values():
                if isinstance(w, list):
                    out |= {int(s) for s in w}
    return out


def episode_seed(episodes_dir, ep_id: int) -> int:
    with h5py.File(Path(resolve_path(episodes_dir)) / f"episode_{int(ep_id):06d}.hdf5") as h:
        return int(h.attrs["seed"])


def _check_seed(seed: int, what: str, bad: set[int]):
    if seed >= EVAL_SEED_MIN or seed in bad:
        raise EvalDataLeak(f"{what}: seed {seed}는 평가 시드 (공식/dev, >= {EVAL_SEED_MIN})")


def check_calibration_obs(obs: dict, splits="data/splits.json", episodes_dir="data/episodes") -> dict:
    """obs: tools/snn_small/calib_obs.py 형식. 통과하면 요약 dict."""
    if obs.get("source") != CLEAN_SOURCE:
        raise EvalDataLeak(f"보정 입력 source {obs.get('source')!r} != {CLEAN_SOURCE!r} (eval.py --dump-obs는 금지)")
    if "eval.py" in str(obs.get("note", "")):
        raise EvalDataLeak("보정 입력이 eval.py --dump-obs 관측이다")
    train = set(json.loads(Path(resolve_path(splits)).read_text())["train"])
    bad = eval_seeds()
    frames = obs["frames"]
    if len(frames) != len(obs["images"]):
        raise EvalDataLeak("프레임 목록과 영상 수가 다르다")
    for f in frames:
        if int(f["episode"]) not in train:
            raise EvalDataLeak(f"episode {f['episode']}는 splits.json train이 아니다")
        s = episode_seed(episodes_dir, f["episode"])
        if s != int(f["seed"]):
            raise EvalDataLeak(f"episode {f['episode']}: 기록 seed {f['seed']} != HDF5 seed {s}")
        _check_seed(s, f"episode {f['episode']}", bad)
    return dict(source=CLEAN_SOURCE, frames=len(frames), episodes=len({f["episode"] for f in frames}),
                max_seed=max(int(f["seed"]) for f in frames))


def check_datasets(train_ds, val_ds, data_cfg: dict) -> dict:
    sp = json.loads(Path(resolve_path(data_cfg["splits"])).read_text())
    bad = eval_seeds()
    out = {}
    for name, ds, allowed in (("train", train_ds, set(sp["train"])), ("val", val_ds, set(sp["val"]))):
        ids = [int(i) for i in ds.ids]
        if not set(ids) <= allowed:
            raise EvalDataLeak(f"{name} 데이터에 분할 밖 에피소드: {sorted(set(ids) - allowed)[:5]}")
        seeds = [episode_seed(data_cfg["episodes_dir"], i) for i in ids]
        for i, s in zip(ids, seeds):
            _check_seed(s, f"{name} episode {i}", bad)
        out[name] = dict(episodes=len(ids), max_seed=max(seeds))
    return out


def check_config_calibration(cfg: dict) -> dict | None:
    bb = cfg["policy"].get("backbone")
    thr = bb.get("thresholds") if isinstance(bb, dict) else None
    if not thr or all(float(v) == 1.0 for v in thr.values()):
        return None                         # 보정하지 않은 임계값 (전부 1.0)
    cal = cfg.get("calibration")
    if not cal or cal.get("source") != CLEAN_SOURCE:
        raise EvalDataLeak("config 임계값에 깨끗한 보정 기록(calibration.source = train_split)이 없다")
    bad = eval_seeds()
    for f in cal["frames"]:
        _check_seed(int(f["seed"]), f"calibration episode {f['episode']}", bad)
    if {k: float(v) for k, v in cal["thresholds"].items()} != {k: float(v) for k, v in thr.items()}:
        raise EvalDataLeak("config 임계값과 보정 기록의 임계값이 다르다")
    return dict(source=cal["source"], frames=len(cal["frames"]), ann=cal.get("ann_sha256"))
