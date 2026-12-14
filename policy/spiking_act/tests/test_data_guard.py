"""평가 시드 관측이 보정/학습에 들어가지 않는지 검사 (data_guard)."""
import copy
import json
from pathlib import Path

import pytest
import torch

from policy.spiking_act.data_guard import (EvalDataLeak, check_calibration_obs, check_config_calibration,
                                           check_datasets)

REPO = Path(__file__).resolve().parents[3]


def fake_obs(frames):
    return dict(source="train_split", note="x", frames=frames, images=torch.zeros(len(frames), 2, 3, 2, 2))


@pytest.mark.skipif(not (REPO / "data/episodes/episode_000000.hdf5").exists(), reason="episodes 없음")
def test_calibration_obs_rules():
    ok = fake_obs([dict(episode=0, seed=0, frame=1), dict(episode=5, seed=5, frame=2)])
    assert check_calibration_obs(ok)["max_seed"] == 5
    with pytest.raises(EvalDataLeak):                     # eval.py dump
        check_calibration_obs({**ok, "source": None, "note": "eval.py --dump-obs"})
    with pytest.raises(EvalDataLeak):                     # val 분할 에피소드
        check_calibration_obs(fake_obs([dict(episode=200, seed=200, frame=0)]))
    with pytest.raises(EvalDataLeak):                     # 기록 seed 위조
        check_calibration_obs(fake_obs([dict(episode=0, seed=100003, frame=0)]))


def test_config_calibration_rules():
    thr = {"trunk.act1": 1.5}
    cfg = {"policy": {"backbone": {"name": "spiking_resnet18_cal", "thresholds": thr}}}
    with pytest.raises(EvalDataLeak):                     # 보정 기록 없음 (B2 같은 config)
        check_config_calibration(cfg)
    good = copy.deepcopy(cfg)
    good["calibration"] = dict(source="train_split", frames=[dict(episode=0, seed=0)], thresholds=thr)
    assert check_config_calibration(good)["frames"] == 1
    bad = copy.deepcopy(good)
    bad["calibration"]["frames"].append(dict(episode=9, seed=200005))
    with pytest.raises(EvalDataLeak):
        check_config_calibration(bad)
    assert check_config_calibration({"policy": {"backbone": {"name": "x", "thresholds": {"a": 1.0}}}}) is None


@pytest.mark.skipif(not (REPO / "data/episodes/episode_000219.hdf5").exists(), reason="episodes 없음")
def test_datasets_rules():
    class DS:
        def __init__(self, ids):
            self.ids = ids
    dc = {"splits": "data/splits.json", "episodes_dir": "data/episodes"}
    sp = json.loads((REPO / "data/splits.json").read_text())
    assert check_datasets(DS(sp["train"][:3]), DS(sp["val"][:2]), dc)["train"]["episodes"] == 3
    with pytest.raises(EvalDataLeak):
        check_datasets(DS([sp["val"][0]]), DS(sp["val"][:1]), dc)
