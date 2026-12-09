"""ACTPolicy: 교체 가능한 모듈 4개(backbone, encoder, decoder, head) + 학습 전용 cvae_encoder를 조립한다.

흐름 (B = batch, D = hidden_dim, K = chunk_size, N = 2*h*w = 160, S = 2 + N = 162)
  qpos (B, 8) --정규화--> state_proj --> state 토큰 (B, 1, D)
  images uint8 (B, 2, 3, 240, 320) --/255, ImageNet--> backbone --> 이미지 토큰 (B, N, D), pos (1, N, D)
  z (B, latent): 학습 = cvae_encoder(qpos_n, action_n, is_pad)에서 샘플, 추론 = 0 --> latent_proj --> z 토큰 (B, 1, D)
  encoder([z, state, 이미지] (B, S, D), pos = [extra_pos (2, D), 이미지 pos])         -> memory (B, S, D)
  decoder(query_pos = query_embed (K, D), memory, pos)                             -> (B, K, D)
  head                                                                             -> (B, K, 8) 정규화 action
  predict_chunk는 역정규화한 원시 action을 돌려준다.

조립용 작은 층(state_proj, latent_proj, extra_pos, query_embed)과 정규화 통계(StatsNormalizer)는 정책이 갖는다.
loss = masked L1(정규화 action, is_pad 제외) + kl_weight * KL(N(mu, sigma) || N(0, 1)).
"""
from __future__ import annotations

import torch
from torch import nn

from data.dataset import images_to_float, load_stats
from policy.base import ACTION_DIM, STATE_DIM, Policy
from policy.common import StatsNormalizer, masked_l1, resolve_path
from policy.registry import build_backbone, build_cvae_encoder, build_decoder, build_encoder, build_head, register


class ACTPolicy(Policy):
    MODULES = ("backbone", "encoder", "decoder", "head", "cvae_encoder")

    def __init__(self, cfg: dict):
        super().__init__()
        p = cfg["policy"]
        self.cfg = cfg
        D = p["hidden_dim"]
        self.chunk_size = K = int(p["chunk_size"])
        self.latent_dim = int(p["latent_dim"])
        self.kl_weight = float(cfg.get("train", {}).get("kl_weight", 10.0))
        self.normalizer = StatsNormalizer(load_stats(resolve_path(cfg["data"]["stats"])))

        self.backbone = build_backbone(p)
        self.encoder = build_encoder(p)
        self.decoder = build_decoder(p)
        self.head = build_head(p)
        self.cvae_encoder = build_cvae_encoder(p)

        # 조립용 층 (모듈 경계 밖, 크기가 작다)
        self.state_proj = nn.Linear(STATE_DIM, D)
        self.latent_proj = nn.Linear(self.latent_dim, D)
        self.extra_pos = nn.Embedding(2, D)          # [z, state] 토큰 위치
        self.query_embed = nn.Embedding(K, D)        # 디코더 쿼리 (K, D)

    # ------------------------------------------------------------------ 내부
    def _prep(self, batch: dict):
        dev = self.device
        qpos = batch["qpos"].to(dev, non_blocking=True).float()
        images = images_to_float(batch["images"].to(dev, non_blocking=True))
        return self.normalizer.normalize("qpos", qpos), images

    def _act(self, qpos_n: torch.Tensor, images: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        B = qpos_n.shape[0]
        img_tok, img_pos = self.backbone(images)
        x = torch.cat([self.latent_proj(z)[:, None], self.state_proj(qpos_n)[:, None], img_tok], 1)
        pos = torch.cat([self.extra_pos.weight[None].expand(img_pos.shape[0], -1, -1), img_pos], 1)
        memory = self.encoder(x, pos)
        h = self.decoder(self.query_embed.weight, memory, pos)
        out = self.head(h)
        assert out.shape == (B, self.chunk_size, ACTION_DIM), f"head 출력 모양 {tuple(out.shape)}"
        return out

    # ------------------------------------------------------------------ Policy API
    def forward(self, batch: dict) -> dict:
        qpos_n, images = self._prep(batch)
        dev = qpos_n.device
        action_n = self.normalizer.normalize("action", batch["action"].to(dev, non_blocking=True).float())
        is_pad = batch["is_pad"].to(dev, non_blocking=True).bool()
        mu, logvar = self.cvae_encoder(qpos_n, action_n, is_pad)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if self.training else mu
        pred = self._act(qpos_n, images, z)
        l1 = masked_l1(pred, action_n, is_pad)
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
        return {"loss": l1 + self.kl_weight * kl, "l1": l1.detach(), "kl": kl.detach()}

    @torch.no_grad()
    def predict_chunk(self, obs_batch: dict) -> torch.Tensor:
        qpos_n, images = self._prep(obs_batch)
        z = torch.zeros(qpos_n.shape[0], self.latent_dim, device=qpos_n.device)
        return self.normalizer.unnormalize("action", self._act(qpos_n, images, z))

    def reset(self) -> None:
        pass

    def param_groups(self, lr: float, lr_backbone: float, weight_decay: float) -> list[dict]:
        bb = [p for p in self.backbone.parameters() if p.requires_grad]
        ids = {id(p) for p in bb}
        rest = [p for p in self.parameters() if p.requires_grad and id(p) not in ids]
        return [{"params": rest, "lr": lr, "weight_decay": weight_decay},
                {"params": bb, "lr": lr_backbone, "weight_decay": weight_decay}]


@register("policy", "act")
def build_act(cfg: dict, **kw) -> ACTPolicy:
    return ACTPolicy(cfg)
