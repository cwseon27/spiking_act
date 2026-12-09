"""정책 공용 부품 (Phase 4-1). ANN/SNN 공용.

- make_activation(spec)        : 모든 활성화 함수는 이것으로 만든다 (ReLU <-> LIF 교체 지점)
- make_norm(spec, num_features): 모든 정규화 층은 이것으로 만든다 (LayerNorm / BatchNorm 교체 지점)
- sine_pos_1d / sine_pos_2d    : 고정 사인 위치 임베딩
- MultiHeadAttention           : q/k/v nn.Linear + matmul + softmax 직접 구현 (nn.MultiheadAttention 금지)
- FeedForward                  : Linear -> activation -> dropout -> Linear
- StatsNormalizer              : dataset_stats.json의 mean/std를 buffer로 갖는 정규화기 (체크포인트에 같이 저장됨)

spec은 문자열 또는 {"name": ..., 추가 인자} dict다. 새 종류는 registry에 등록한다:
    from policy.registry import register
    @register("activation", "lif")
    def _lif(**kw): return MyLIF(**kw)          # 인자 없이 호출 가능해야 한다 (kw는 spec dict의 나머지)
    @register("norm", "tdbn")
    def _tdbn(num_features, **kw): return MyTDBN(num_features, **kw)
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from policy.registry import get, register, split_spec

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(p: str | Path) -> Path:
    """config의 상대 경로: 현재 디렉터리에 있으면 그대로, 아니면 저장소 루트 기준."""
    p = Path(p)
    return p if p.is_absolute() or p.exists() else REPO_ROOT / p

# ---------------------------------------------------------------------- 활성화 / 정규화 팩토리


def make_activation(spec="relu") -> nn.Module:
    """spec: 'relu' | 'gelu' | 'identity' | {'name': ..., **kw} | 등록된 이름. 매번 새 모듈을 만든다 (상태 공유 금지)."""
    name, kw = split_spec(spec)
    return get("activation", name)(**kw)


def make_norm(spec, num_features: int) -> nn.Module:
    """spec: 'layernorm' | 'batchnorm1d' | 'batchnorm2d' | 'frozen_batchnorm2d' | 'identity' | 등록된 이름."""
    name, kw = split_spec(spec)
    return get("norm", name)(num_features, **kw)


register("activation", "relu")(lambda **kw: nn.ReLU(**kw))
register("activation", "gelu")(lambda **kw: nn.GELU(**kw))
register("activation", "identity")(lambda **kw: nn.Identity())


class FrozenBatchNorm2d(nn.Module):
    """통계와 affine이 고정된 BatchNorm2d (DETR/ACT 방식). torchvision BatchNorm2d state_dict를 그대로 받는다."""

    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        for k, v in (("weight", 1.0), ("bias", 0.0), ("running_mean", 0.0), ("running_var", 1.0)):
            self.register_buffer(k, torch.full((num_features,), v))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict.pop(prefix + "num_batches_tracked", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.weight * (self.running_var + self.eps).rsqrt()
        shift = self.bias - self.running_mean * scale
        return x * scale.view(1, -1, 1, 1) + shift.view(1, -1, 1, 1)

    def extra_repr(self) -> str:
        return f"{self.weight.numel()}, eps={self.eps}"


register("norm", "layernorm")(lambda n, **kw: nn.LayerNorm(n, **kw))
register("norm", "batchnorm1d")(lambda n, **kw: nn.BatchNorm1d(n, **kw))
register("norm", "batchnorm2d")(lambda n, **kw: nn.BatchNorm2d(n, **kw))
register("norm", "frozen_batchnorm2d")(lambda n, **kw: FrozenBatchNorm2d(n, **kw))
register("norm", "identity")(lambda n, **kw: nn.Identity())


# ---------------------------------------------------------------------- 위치 임베딩


def sine_pos_1d(n: int, d: int, temperature: float = 10000.0) -> torch.Tensor:
    """(n, d) 사인 위치 임베딩 (Transformer 원 논문 방식, ACT의 CVAE 인코더)."""
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    i = torch.arange(d, dtype=torch.float32)[None]
    angle = pos / temperature ** (2 * (i // 2) / d)
    out = torch.zeros(n, d)
    out[:, 0::2] = torch.sin(angle[:, 0::2])
    out[:, 1::2] = torch.cos(angle[:, 1::2])
    return out


def sine_pos_2d(h: int, w: int, d: int, temperature: float = 10000.0) -> torch.Tensor:
    """(h, w, d) 2D 사인 위치 임베딩 (DETR PositionEmbeddingSine, normalize=True). 앞 d/2 = y, 뒤 d/2 = x."""
    assert d % 4 == 0, "d는 4의 배수"
    npf = d // 2
    eps, scale = 1e-6, 2 * math.pi
    y = torch.arange(1, h + 1, dtype=torch.float32)[:, None].expand(h, w)
    x = torch.arange(1, w + 1, dtype=torch.float32)[None].expand(h, w)
    y = y / (h + eps) * scale
    x = x / (w + eps) * scale
    dim_t = temperature ** (2 * (torch.arange(npf, dtype=torch.float32) // 2) / npf)
    px, py = x[..., None] / dim_t, y[..., None] / dim_t
    px = torch.stack((px[..., 0::2].sin(), px[..., 1::2].cos()), dim=-1).flatten(-2)
    py = torch.stack((py[..., 0::2].sin(), py[..., 1::2].cos()), dim=-1).flatten(-2)
    return torch.cat((py, px), dim=-1)


# ---------------------------------------------------------------------- attention / FFN


class MultiHeadAttention(nn.Module):
    """q/k/v/out nn.Linear + matmul + softmax. 스파이킹 뉴런을 q/k/v 뒤, attention 뒤 등에 끼워 넣을 수 있게 단계를 나눴다.

    forward(q_in (B, Lq, D), k_in (B, Lk, D), v_in (B, Lk, D), key_padding_mask (B, Lk) bool | None) -> (B, Lq, D)
    key_padding_mask True = 무시할 위치.
    """

    def __init__(self, d_model: int, nheads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % nheads == 0
        self.d, self.h, self.dh = d_model, nheads, d_model // nheads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:   # (B, L, D) -> (B, h, L, dh)
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.dh).transpose(1, 2)

    def forward(self, q_in, k_in, v_in, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        q = self._split(self.q_proj(q_in))
        k = self._split(self.k_proj(k_in))
        v = self._split(self.v_proj(v_in))
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)      # (B, h, Lq, Lk)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v)                                              # (B, h, Lq, dh)
        out = out.transpose(1, 2).reshape(q_in.shape[0], q_in.shape[1], self.d)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, dim_ff: int, dropout: float, activation="relu"):
        super().__init__()
        self.fc1 = nn.Linear(d_model, dim_ff)
        self.act = make_activation(activation)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(self.act(self.fc1(x))))


# ---------------------------------------------------------------------- 정규화 (dataset_stats.json)


class StatsNormalizer(nn.Module):
    """data.dataset.Normalizer와 같은 계산 ((x - mean) / std). mean/std를 buffer로 갖는다.

    체크포인트에 통계가 같이 저장되고, 정책과 같은 device로 움직인다. 통계 파일은 data/dataset_stats.json 하나뿐이다.
    """

    def __init__(self, stats: dict):
        super().__init__()
        for k in ("qpos", "action"):
            self.register_buffer(f"{k}_mean", torch.tensor(stats[k]["mean"], dtype=torch.float32))
            self.register_buffer(f"{k}_std", torch.tensor(stats[k]["std"], dtype=torch.float32))

    def normalize(self, key: str, x: torch.Tensor) -> torch.Tensor:
        return (x - getattr(self, f"{key}_mean")) / getattr(self, f"{key}_std")

    def unnormalize(self, key: str, x: torch.Tensor) -> torch.Tensor:
        return x * getattr(self, f"{key}_std") + getattr(self, f"{key}_mean")


def masked_l1(pred: torch.Tensor, target: torch.Tensor, is_pad: torch.Tensor) -> torch.Tensor:
    """(B, K, A) L1의 평균. is_pad (B, K) True인 위치는 뺀다 (유효 원소 수로 나눔)."""
    valid = (~is_pad).unsqueeze(-1).to(pred.dtype)
    denom = valid.sum() * pred.shape[-1]
    return (F.l1_loss(pred, target, reduction="none") * valid).sum() / denom.clamp_min(1.0)
