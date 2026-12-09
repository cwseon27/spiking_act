"""학습용 Dataset과 정규화 도구 (Phase 3). ANN/SNN 공용.

샘플 i = (에피소드, 시점 t). 모든 (에피소드, t) 쌍을 한 번씩 덮는다 (len = 에피소드 길이 합).
반환 dict (DataLoader로 묶으면 앞에 B 차원):
  qpos     float32 (8,)            state[t] 원시값 (rad, 그리퍼 0~1)              = obs["state"]
  images   uint8   (2, 3, 240, 320) [wrist, third] 원시 RGB, CHW              = obs["images"] (HWC -> CHW)
  action   float32 (K, 8)           action[t : t+K] 원시값. 에피소드 끝을 넘는 부분은 마지막 action으로 채움
  is_pad   bool    (K,)             True = 에피소드 끝을 넘은 패딩 (loss에서 제외)
  episode, t  int                   디버그용

정규화는 하지 않는다: CLAUDE.md 계약 5에 따라 정규화/역정규화는 정책 내부에서 한다. 학습 batch와 평가 obs가
같은 형식(원시값, uint8 이미지)이 되도록 하기 위해서다. 정책은 아래 공용 도구를 쓴다.
  Normalizer(stats)      : qpos/action mean-std 정규화, 역정규화 (dataset_stats.json)
  images_to_float(x)     : uint8 (..., 3, H, W) -> float, /255 후 ImageNet mean/std 정규화

분할과 통계 (data/prepare.py가 한 번 만든다. 모든 실험이 같은 파일을 쓴다)
  data/splits.json        {"val": [20개 고정], "train": [200개]}. --num-episodes N은 train[:N]
  data/dataset_stats.json train 200개 전체로 계산한 qpos/action mean, std

python -m data.dataset bench [--batch 8 --workers 0 4 8]   # DataLoader 초당 샘플 수
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

CAMS = ("wrist", "third")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
STD_MIN = 1e-2   # 거의 변하지 않는 차원의 std 하한 (정규화 폭주 방지)

DEFAULT_EPISODES = "data/episodes"
DEFAULT_SPLITS = "data/splits.json"
DEFAULT_STATS = "data/dataset_stats.json"


def episode_file(episodes_dir: str | Path, ep: int) -> Path:
    return Path(episodes_dir) / f"episode_{ep:06d}.hdf5"


# ---------------------------------------------------------------------- 분할 / 통계
def load_splits(path: str | Path = DEFAULT_SPLITS) -> dict:
    return json.loads(Path(path).read_text())


def train_val_ids(splits: dict, num_episodes: int | None = None) -> tuple[list[int], list[int]]:
    """학습 목록의 앞에서부터 num_episodes개 (None이면 전체), 검증은 항상 splits["val"] 전체."""
    train = list(splits["train"])
    if num_episodes is not None:
        if not 0 < num_episodes <= len(train):
            raise ValueError(f"num_episodes {num_episodes}: 1 ~ {len(train)}")
        train = train[:num_episodes]
    return train, list(splits["val"])


def load_stats(path: str | Path = DEFAULT_STATS) -> dict:
    return json.loads(Path(path).read_text())


class Normalizer:
    """dataset_stats.json의 mean/std로 qpos, action 정규화. numpy와 torch 모두 받는다."""

    def __init__(self, stats: dict):
        self.stats = stats
        self._np = {k: (np.asarray(stats[k]["mean"], np.float32), np.asarray(stats[k]["std"], np.float32))
                    for k in ("qpos", "action")}

    def _ms(self, key, x):
        m, s = self._np[key]
        if isinstance(x, torch.Tensor):
            return torch.as_tensor(m, device=x.device, dtype=x.dtype), torch.as_tensor(s, device=x.device, dtype=x.dtype)
        return m, s

    def normalize(self, key: str, x):
        m, s = self._ms(key, x)
        return (x - m) / s

    def unnormalize(self, key: str, x):
        m, s = self._ms(key, x)
        return x * s + m


def images_to_float(images: torch.Tensor) -> torch.Tensor:
    """uint8 (..., 3, H, W) -> float32, [0, 1] 후 ImageNet 정규화."""
    x = images.float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(3, 1, 1)
    return (x - mean) / std


def compute_stats(episode_ids: list[int], episodes_dir: str | Path = DEFAULT_EPISODES) -> dict:
    import h5py

    q, a = [], []
    for ep in episode_ids:
        with h5py.File(episode_file(episodes_dir, ep), "r") as f:
            q.append(f["observations/qpos"][:])
            a.append(f["action"][:])
    q, a = np.concatenate(q).astype(np.float64), np.concatenate(a).astype(np.float64)
    out = {}
    for k, x in (("qpos", q), ("action", a)):
        std = x.std(0)
        out[k] = {"mean": x.mean(0).tolist(), "std": np.maximum(std, STD_MIN).tolist(), "std_raw": std.tolist(),
                  "min": x.min(0).tolist(), "max": x.max(0).tolist()}
    out["meta"] = {"episode_ids": list(map(int, episode_ids)), "num_episodes": len(episode_ids), "num_steps": int(len(q)),
                   "std_min": STD_MIN, "note": "train 분할 전체(모든 step)로 계산. 모든 실험(--num-episodes, ANN/SNN)이 이 파일을 쓴다."}
    return out


# ---------------------------------------------------------------------- Dataset
class EpisodeDataset(Dataset):
    """가변 길이 에피소드에서 (t, action chunk) 샘플. 저차원 배열은 메모리에, 이미지는 필요할 때 HDF5에서 읽는다."""

    def __init__(self, episode_ids: list[int], chunk_size: int, episodes_dir: str | Path = DEFAULT_EPISODES,
                 cameras: tuple[str, ...] = CAMS):
        import h5py

        self.ids = list(map(int, episode_ids))
        self.K = int(chunk_size)
        self.dir = Path(episodes_dir)
        self.cams = cameras
        self.qpos, self.action, self.index = {}, {}, []
        for ep in self.ids:
            with h5py.File(episode_file(self.dir, ep), "r") as f:
                self.qpos[ep] = f["observations/qpos"][:]
                self.action[ep] = f["action"][:]
            T = len(self.action[ep])
            self.index += [(ep, t) for t in range(T)]
        self._files, self._pid = {}, None

    def __len__(self) -> int:
        return len(self.index)

    def _file(self, ep):
        import h5py

        if self._pid != os.getpid():   # DataLoader 워커마다 따로 연다 (fork 후 h5py 핸들 공유 금지)
            self._files, self._pid = {}, os.getpid()
        if ep not in self._files:
            self._files[ep] = h5py.File(episode_file(self.dir, ep), "r")
        return self._files[ep]

    def __getitem__(self, i: int) -> dict:
        ep, t = self.index[i]
        act = self.action[ep]
        T, K = len(act), self.K
        n = min(K, T - t)
        chunk = np.empty((K, act.shape[1]), np.float32)
        chunk[:n] = act[t:t + n]
        chunk[n:] = act[-1]
        is_pad = np.zeros(K, bool)
        is_pad[n:] = True
        f = self._file(ep)
        imgs = np.stack([f[f"observations/images/{c}"][t] for c in self.cams]).transpose(0, 3, 1, 2)
        return {"qpos": torch.from_numpy(self.qpos[ep][t].copy()), "images": torch.from_numpy(np.ascontiguousarray(imgs)),
                "action": torch.from_numpy(chunk), "is_pad": torch.from_numpy(is_pad), "episode": ep, "t": t}


def make_datasets(chunk_size: int, num_episodes: int | None = None, episodes_dir: str | Path = DEFAULT_EPISODES,
                  splits_path: str | Path = DEFAULT_SPLITS) -> tuple[EpisodeDataset, EpisodeDataset]:
    """학습 스크립트용: (train[:num_episodes], val 20개 고정)."""
    tr, va = train_val_ids(load_splits(splits_path), num_episodes)
    return EpisodeDataset(tr, chunk_size, episodes_dir), EpisodeDataset(va, chunk_size, episodes_dir)


# ---------------------------------------------------------------------- 벤치마크
def bench(batch: int, workers: list[int], n_batches: int, chunk_size: int, num_episodes: int | None) -> None:
    import time

    from torch.utils.data import DataLoader

    tr, _ = make_datasets(chunk_size, num_episodes)
    print(f"train {len(tr.ids)} 에피소드, {len(tr)} 샘플, batch {batch}, chunk {chunk_size}")
    for w in workers:
        dl = DataLoader(tr, batch_size=batch, shuffle=True, num_workers=w, persistent_workers=w > 0,
                        generator=torch.Generator().manual_seed(0))
        it = iter(dl)
        for _ in range(min(5, n_batches)):   # 워커 시작 / 캐시 워밍업
            next(it)
        t0 = time.time()
        for _ in range(n_batches):
            b = next(it)
        dt = time.time() - t0
        print(f"  num_workers {w:2d}: {n_batches * batch / dt:7.1f} 샘플/s ({n_batches / dt:6.1f} batch/s)  "
              f"images {tuple(b['images'].shape)} {b['images'].dtype}")


def main():
    import argparse

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--batch", type=int, default=8)
    b.add_argument("--workers", type=int, nargs="+", default=[0, 4, 8])
    b.add_argument("--batches", type=int, default=200)
    b.add_argument("--chunk", type=int, default=40)
    b.add_argument("--num-episodes", type=int, default=None)
    args = ap.parse_args()
    bench(args.batch, args.workers, args.batches, args.chunk, args.num_episodes)


if __name__ == "__main__":
    main()
