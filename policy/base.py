"""Policy 인터페이스 (CLAUDE.md 계약 5)와 batch 형식 (Phase 4-1). ANN/SNN 공용, 정책 구현 때문에 수정하지 않는다.

batch 형식 (학습과 평가가 같다. 전부 원시값, 정규화는 정책 내부에서)
  qpos     float32 (B, 8)              obs["state"] (rad, 그리퍼 0=열림 ~ 1=닫힘)
  images   uint8   (B, 2, 3, 240, 320) [wrist, third] RGB, CHW
  action   float32 (B, K, 8)           학습만. action[t : t+K] (절대 관절 목표 + 그리퍼 명령)
  is_pad   bool    (B, K)              학습만. True = 에피소드 끝을 넘은 패딩 (loss에서 제외)
  학습 batch = data.dataset.EpisodeDataset을 DataLoader로 묶은 것 (episode, t 키가 더 있음)
  평가 obs batch = obs_to_batch(env obs)  -> {"qpos", "images"}

Policy (nn.Module)
  forward(batch) -> dict               학습용. "loss" 키 필수 (스칼라 텐서). 나머지 키는 기록용 (float 변환 가능한 스칼라)
  predict_chunk(obs_batch) -> (B, K, 8) 원시 단위 action chunk (역정규화까지 정책 내부). 입력은 CPU 텐서여도 된다
  reset()                               에피소드 시작 시 eval.py가 호출. ANN은 no-op, SNN은 뉴런 상태 초기화
  chunk_size: int                       K
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch
from torch import nn

from data.dataset import CAMS

STATE_DIM = 8
ACTION_DIM = 8


class Policy(nn.Module, ABC):
    chunk_size: int

    @abstractmethod
    def forward(self, batch: dict) -> dict:
        """학습 batch -> {"loss": Tensor, ...}."""

    @abstractmethod
    def predict_chunk(self, obs_batch: dict) -> torch.Tensor:
        """{"qpos" (B, 8), "images" (B, 2, 3, H, W) uint8} -> (B, K, 8) 원시 action. no_grad / eval 모드에서 부른다."""

    def reset(self) -> None:
        """에피소드 시작. ANN은 아무것도 하지 않는다."""

    @property
    def device(self) -> torch.device:
        for t in self.parameters():
            return t.device
        for t in self.buffers():
            return t.device
        return torch.device("cpu")


def obs_to_batch(obs: dict | list[dict], device: torch.device | str | None = None) -> dict:
    """env obs (하나 또는 리스트) -> 학습 batch와 같은 형식의 obs batch {"qpos" (B, 8) float32, "images" (B, 2, 3, H, W) uint8}.

    obs["state"] float32 (8,), obs["images"][cam] uint8 (H, W, 3). 카메라 순서는 data.dataset.CAMS = [wrist, third].
    """
    obs_list = [obs] if isinstance(obs, dict) else list(obs)
    qpos = np.stack([np.asarray(o["state"], np.float32) for o in obs_list])
    imgs = np.stack([np.stack([o["images"][c] for c in CAMS]) for o in obs_list])   # (B, 2, H, W, 3)
    if imgs.dtype != np.uint8:
        raise TypeError(f"이미지는 uint8이어야 한다: {imgs.dtype}")
    out = {"qpos": torch.from_numpy(qpos),
           "images": torch.from_numpy(np.ascontiguousarray(imgs.transpose(0, 1, 4, 2, 3)))}
    if device is not None:
        out = {k: v.to(device) for k, v in out.items()}
    return out
