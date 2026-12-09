"""Phase 3: Dataset (가변 길이, chunk 패딩 + is_pad), 분할/통계, 정규화 도구."""
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from data.dataset import (EpisodeDataset, Normalizer, compute_stats, episode_file, images_to_float, train_val_ids,
                          DEFAULT_SPLITS, DEFAULT_STATS, DEFAULT_EPISODES)

K = 8


def write_fake(dir_: Path, ep: int, T: int):
    """작은 가짜 에피소드: action[t] = ep*1000 + t (모든 차원), 이미지 픽셀 = t % 256."""
    with h5py.File(episode_file(dir_, ep), "w") as f:
        f.create_dataset("observations/qpos", data=np.full((T, 8), ep, np.float32) + np.arange(T, dtype=np.float32)[:, None])
        a = (ep * 1000 + np.arange(T, dtype=np.float32))[:, None].repeat(8, 1)
        f.create_dataset("action", data=a)
        for c, off in (("wrist", 0), ("third", 1)):
            img = ((np.arange(T)[:, None, None, None] + off) % 256).astype(np.uint8) * np.ones((1, 24, 32, 3), np.uint8)
            f.create_dataset(f"observations/images/{c}", data=img)


@pytest.fixture()
def fake(tmp_path):
    lens = {3: 5, 7: 12, 9: K}   # K보다 짧은 / 긴 / 같은 에피소드
    for ep, T in lens.items():
        write_fake(tmp_path, ep, T)
    return tmp_path, lens


def test_variable_length_padding(fake):
    d, lens = fake
    ds = EpisodeDataset(list(lens), K, d)
    assert len(ds) == sum(lens.values())
    for i in range(len(ds)):
        s = ds[i]
        ep, t = s["episode"], s["t"]
        T = lens[ep]
        n = min(K, T - t)
        assert s["action"].shape == (K, 8) and s["is_pad"].shape == (K,) and s["is_pad"].dtype == torch.bool
        assert not s["is_pad"][:n].any() and s["is_pad"][n:].all()
        exp = ep * 1000 + np.arange(t, t + n)
        assert np.array_equal(s["action"][:n, 0].numpy(), exp)
        assert (s["action"][n:] == ep * 1000 + T - 1).all()          # 패딩 = 마지막 action
        assert np.array_equal(s["qpos"].numpy(), np.full(8, ep + t, np.float32))
        assert s["images"].shape == (2, 3, 24, 32) and s["images"].dtype == torch.uint8
        assert s["images"][0].max() == t % 256 and s["images"][1].max() == (t + 1) % 256   # [wrist, third] 순서
    # 마지막 step: action 1개만 유효
    last = [i for i, (ep, t) in enumerate(ds.index) if ep == 3 and t == 4][0]
    assert ds[last]["is_pad"].sum() == K - 1


def test_dataloader_batch(fake):
    d, lens = fake
    dl = DataLoader(EpisodeDataset(list(lens), K, d), batch_size=4, shuffle=True, num_workers=2,
                    generator=torch.Generator().manual_seed(0))
    n = 0
    for b in dl:
        assert b["images"].shape[1:] == (2, 3, 24, 32) and b["action"].shape[1:] == (K, 8) and b["is_pad"].shape[1:] == (K,)
        n += len(b["qpos"])
    assert n == sum(lens.values())


def test_train_val_prefix():
    splits = {"train": list(range(200)), "val": list(range(200, 220))}
    for n in (50, 100, 200):
        tr, va = train_val_ids(splits, n)
        assert tr == list(range(n)) and va == list(range(200, 220))
    assert train_val_ids(splits)[0] == list(range(200))
    with pytest.raises(ValueError):
        train_val_ids(splits, 201)


def test_normalizer_roundtrip(fake):
    d, lens = fake
    st = compute_stats(list(lens), d)
    assert min(st["action"]["std"]) >= 1e-2 and st["meta"]["num_steps"] == sum(lens.values())
    st = {k: {"mean": list(np.linspace(-1.5, 2.0, 8)), "std": list(np.linspace(0.01, 0.5, 8))} for k in ("qpos", "action")}
    nz = Normalizer(st)
    x = torch.randn(4, K, 8)
    assert torch.allclose(nz.unnormalize("action", nz.normalize("action", x)), x, atol=1e-4)
    a = np.random.randn(8).astype(np.float32)
    assert np.allclose(nz.unnormalize("qpos", nz.normalize("qpos", a)), a, atol=1e-4)
    img = torch.full((2, 3, 4, 4), 255, dtype=torch.uint8)
    out = images_to_float(img)
    assert out.dtype == torch.float32 and torch.allclose(out[0, 0], torch.full((4, 4), (1 - 0.485) / 0.229))


real = pytest.mark.skipif(not Path(DEFAULT_SPLITS).exists() or not Path(DEFAULT_EPISODES).exists(),
                          reason="수집 데이터/분할 파일 없음")


@real
def test_real_splits_and_stats():
    sp = json.loads(Path(DEFAULT_SPLITS).read_text())
    assert len(sp["val"]) == 20 and len(sp["train"]) == 200 and not set(sp["val"]) & set(sp["train"])
    assert sp["train"] == sorted(sp["train"])
    st = json.loads(Path(DEFAULT_STATS).read_text())
    assert st["meta"]["episode_ids"] == sp["train"]
    assert all(episode_file(DEFAULT_EPISODES, e).exists() for e in sp["train"] + sp["val"])


@real
def test_real_episode_sample():
    """실제 에피소드: 마지막 step의 chunk는 대부분 패딩, 첫 step은 패딩 없음, 이미지 모양 = obs와 같음."""
    sp = json.loads(Path(DEFAULT_SPLITS).read_text())
    ds = EpisodeDataset(sp["val"][:2], 40)
    s0, s_last = ds[0], ds[len(ds.action[sp["val"][0]]) - 1]
    assert not s0["is_pad"].any() and s_last["is_pad"].sum() == 39
    assert s0["images"].shape == (2, 3, 240, 320) and s0["images"].dtype == torch.uint8
