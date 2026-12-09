"""encoder / decoder / head / cvae_encoder (DETR/ACT 방식, post-norm). attention은 policy.common.MultiHeadAttention.

encoder       (x (B, S, D), pos (1|B, S, D), key_padding_mask (B, S) | None) -> (B, S, D)     self-attention x enc_layers
decoder       (query_pos (K, D), memory (B, S, D), memory_pos (1|B, S, D)) -> (B, K, D)
              층마다 self-attention + cross-attention + FFN, x dec_layers (기본 1). 쿼리 내용(tgt)은 0에서 시작
head          (B, K, D) -> (B, K, 8)   Linear (정규화된 action)
cvae_encoder  (qpos_n (B, 8), action_n (B, K, 8), is_pad (B, K)) -> mu, logvar (B, latent_dim)   학습 전용
              [CLS, state, action x K] 토큰에 self-attention x enc_layers, CLS 출력 -> Linear(D, 2*latent)
"""
from __future__ import annotations

import torch
from torch import nn

from policy.common import FeedForward, MultiHeadAttention, make_norm, sine_pos_1d
from policy.registry import register


def _with_pos(x, pos):
    return x if pos is None else x + pos


class EncoderLayer(nn.Module):
    def __init__(self, d, nheads, dim_ff, dropout, act, norm):
        super().__init__()
        self.self_attn = MultiHeadAttention(d, nheads, dropout)
        self.ffn = FeedForward(d, dim_ff, dropout, act)
        self.norm1, self.norm2 = make_norm(norm, d), make_norm(norm, d)
        self.drop1, self.drop2 = nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x, pos=None, key_padding_mask=None):
        q = k = _with_pos(x, pos)
        x = self.norm1(x + self.drop1(self.self_attn(q, k, x, key_padding_mask)))
        return self.norm2(x + self.drop2(self.ffn(x)))


class TransformerEncoder(nn.Module):
    def __init__(self, d, nheads, dim_ff, num_layers, dropout, act="relu", norm="layernorm"):
        super().__init__()
        self.layers = nn.ModuleList(EncoderLayer(d, nheads, dim_ff, dropout, act, norm) for _ in range(num_layers))

    def forward(self, x, pos=None, key_padding_mask=None):
        for layer in self.layers:
            x = layer(x, pos, key_padding_mask)
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d, nheads, dim_ff, dropout, act, norm):
        super().__init__()
        self.self_attn = MultiHeadAttention(d, nheads, dropout)
        self.cross_attn = MultiHeadAttention(d, nheads, dropout)
        self.ffn = FeedForward(d, dim_ff, dropout, act)
        self.norm1, self.norm2, self.norm3 = make_norm(norm, d), make_norm(norm, d), make_norm(norm, d)
        self.drop1, self.drop2, self.drop3 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, tgt, query_pos, memory, memory_pos):
        q = k = tgt + query_pos
        tgt = self.norm1(tgt + self.drop1(self.self_attn(q, k, tgt)))
        tgt = self.norm2(tgt + self.drop2(self.cross_attn(tgt + query_pos, _with_pos(memory, memory_pos), memory)))
        return self.norm3(tgt + self.drop3(self.ffn(tgt)))


class TransformerDecoder(nn.Module):
    def __init__(self, d, nheads, dim_ff, num_layers, dropout, act="relu", norm="layernorm"):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer(d, nheads, dim_ff, dropout, act, norm) for _ in range(num_layers))
        self.norm = make_norm(norm, d)

    def forward(self, query_pos, memory, memory_pos=None):
        B = memory.shape[0]
        query_pos = query_pos.unsqueeze(0).expand(B, -1, -1)
        tgt = torch.zeros_like(query_pos)
        for layer in self.layers:
            tgt = layer(tgt, query_pos, memory, memory_pos)
        return self.norm(tgt)


class CVAEEncoder(nn.Module):
    """ACT의 스타일 변수 z 인코더 (학습 전용). 추론 때는 쓰지 않고 z = 0."""

    def __init__(self, d, nheads, dim_ff, num_layers, dropout, latent_dim, chunk_size, state_dim=8, action_dim=8,
                 act="relu", norm="layernorm"):
        super().__init__()
        self.cls = nn.Embedding(1, d)
        self.state_proj = nn.Linear(state_dim, d)
        self.action_proj = nn.Linear(action_dim, d)
        self.encoder = TransformerEncoder(d, nheads, dim_ff, num_layers, dropout, act, norm)
        self.latent_proj = nn.Linear(d, 2 * latent_dim)
        self.register_buffer("pos", sine_pos_1d(2 + chunk_size, d).unsqueeze(0), persistent=False)
        self.latent_dim = latent_dim

    def forward(self, qpos_n, action_n, is_pad):
        B = qpos_n.shape[0]
        x = torch.cat([self.cls.weight.expand(B, 1, -1), self.state_proj(qpos_n)[:, None], self.action_proj(action_n)], 1)
        mask = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=is_pad.device), is_pad], 1)
        h = self.encoder(x, self.pos[:, : x.shape[1]], mask)
        mu, logvar = self.latent_proj(h[:, 0]).chunk(2, dim=-1)
        return mu, logvar


def _common(pcfg, kw, layers_key):
    return dict(d=pcfg["hidden_dim"], nheads=pcfg["nheads"], dim_ff=pcfg["dim_feedforward"],
                num_layers=kw.get("num_layers", pcfg[layers_key]), dropout=pcfg.get("dropout", 0.1),
                act=kw.get("activation", pcfg.get("activation", "relu")), norm=kw.get("norm", pcfg.get("norm", "layernorm")))


@register("encoder", "transformer")
def build_transformer_encoder(pcfg, **kw):
    return TransformerEncoder(**_common(pcfg, kw, "enc_layers"))


@register("decoder", "transformer")
def build_transformer_decoder(pcfg, **kw):
    return TransformerDecoder(**_common(pcfg, kw, "dec_layers"))


@register("cvae_encoder", "transformer")
def build_cvae_encoder(pcfg, **kw):
    return CVAEEncoder(**_common(pcfg, kw, "enc_layers"), latent_dim=pcfg["latent_dim"], chunk_size=pcfg["chunk_size"])


@register("head", "linear")
def build_linear_head(pcfg, **kw):
    return nn.Linear(pcfg["hidden_dim"], kw.get("action_dim", 8))
