"""configs/task.yaml 로딩과 저장소 경로."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASK_CFG = REPO_ROOT / "configs" / "task.yaml"


def load_task_config(path: str | Path | None = None, overrides: dict | None = None) -> dict[str, Any]:
    """task.yaml을 읽고 overrides(중첩 dict)를 덮어쓴 사본을 반환한다."""
    with open(path or DEFAULT_TASK_CFG) as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
