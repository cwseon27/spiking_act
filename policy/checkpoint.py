"""체크포인트 저장/불러오기 (Phase 4-1). ANN/SNN 공용.

체크포인트 dict
  model              state_dict (StatsNormalizer의 mean/std buffer 포함)
  config             학습에 쓴 전체 config (policy/train/data, CLI 덮어쓰기 반영)
  interface_version  configs/task.yaml의 interface_version (불러올 때 현재 값과 다르면 오류)
  step, metrics      학습 step, 저장 시점의 기록
  optimizer          last.pt에만 (재개용)
"""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from policy.registry import build_policy
from sim.config import load_task_config


def interface_version() -> str:
    return str(load_task_config()["interface_version"])


def save_checkpoint(path: str | Path, policy, cfg: dict, step: int, metrics: dict | None = None,
                    optimizer=None) -> None:
    ck = {"model": policy.state_dict(), "config": cfg, "interface_version": interface_version(), "step": int(step),
          "metrics": metrics or {}}
    if optimizer is not None:
        ck["optimizer"] = optimizer.state_dict()
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(ck, tmp)
    tmp.replace(path)


def load_policy(path: str | Path, device: str | torch.device = "cpu", check_version: bool = True):
    """체크포인트 -> (policy (eval 모드), checkpoint dict). 사전학습 backbone 가중치는 다시 받지 않는다."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if check_version and str(ck.get("interface_version")) != interface_version():
        raise RuntimeError(f"{path}: interface_version {ck.get('interface_version')} != 현재 {interface_version()}")
    cfg = copy.deepcopy(ck["config"])
    cfg["policy"]["pretrained_backbone"] = False
    policy = build_policy(cfg)
    policy.load_state_dict(ck["model"])
    return policy.to(device).eval(), ck
