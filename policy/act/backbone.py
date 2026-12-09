"""backbone: ResNet18 (카메라 간 가중치 공유) + 1x1 conv + 2D 사인 위치 임베딩.

입력  images (B, Ncam, 3, H, W) float (ImageNet 정규화 후)
출력  tokens (B, Ncam*h*w, D), pos (1, Ncam*h*w, D).  240x320 -> h, w = 8, 10 (stride 32)
토큰 순서는 카메라 우선 [wrist h*w개, third h*w개], 각 카메라 안에서는 행 우선.
위치 임베딩은 두 카메라를 가로로 이어 붙인 (h, Ncam*w) 격자에서 계산해 카메라끼리 위치가 겹치지 않는다.

ResNet18은 torchvision과 같은 구조/파라미터 이름으로 직접 구현했다 (사전학습 가중치를 그대로 load).
활성화는 make_activation, BatchNorm은 make_norm으로 만든다 (기본: ReLU, FrozenBatchNorm2d).
torchvision과 달리 ReLU를 사용 위치마다 따로 만들어 상태를 가진 뉴런(LIF)으로 바꿔도 공유되지 않는다.
"""
from __future__ import annotations

import torch
from torch import nn

from policy.common import make_activation, make_norm, sine_pos_2d
from policy.registry import register


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, act, norm):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = make_norm(norm, cout)
        self.act1 = make_activation(act)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = make_norm(norm, cout)
        self.act2 = make_activation(act)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), make_norm(norm, cout))

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act2(out + idt)


class ResNet18Trunk(nn.Module):
    """torchvision resnet18에서 avgpool/fc를 뺀 부분. 출력 (N, 512, H/32, W/32)."""

    out_channels = 512

    def __init__(self, act="relu", norm="frozen_batchnorm2d"):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = make_norm(norm, 64)
        self.act1 = make_activation(act)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        chans = [(64, 64, 1), (64, 128, 2), (128, 256, 2), (256, 512, 2)]
        for i, (cin, cout, s) in enumerate(chans, 1):
            setattr(self, f"layer{i}", nn.Sequential(BasicBlock(cin, cout, s, act, norm), BasicBlock(cout, cout, 1, act, norm)))

    def forward(self, x):
        x = self.maxpool(self.act1(self.bn1(self.conv1(x))))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))

    def load_torchvision_pretrained(self) -> None:
        import torchvision

        sd = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).state_dict()
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        missing, unexpected = self.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.endswith("num_batches_tracked")]
        unexpected = [k for k in unexpected if not k.endswith("num_batches_tracked")]
        if missing or unexpected:
            raise RuntimeError(f"ResNet18 가중치 불일치: missing {missing[:5]}, unexpected {unexpected[:5]}")


class ResNetBackbone(nn.Module):
    def __init__(self, hidden_dim: int, pretrained: bool, act="relu", norm="frozen_batchnorm2d"):
        super().__init__()
        self.trunk = ResNet18Trunk(act, norm)
        if pretrained:
            self.trunk.load_torchvision_pretrained()
        self.input_proj = nn.Conv2d(ResNet18Trunk.out_channels, hidden_dim, 1)
        self.hidden_dim = hidden_dim
        self._pos_cache: dict = {}

    def _pos(self, ncam: int, h: int, w: int, device) -> torch.Tensor:
        key = (ncam, h, w, device)
        if key not in self._pos_cache:
            p = sine_pos_2d(h, ncam * w, self.hidden_dim)                        # (h, ncam*w, D)
            p = p.view(h, ncam, w, -1).permute(1, 0, 2, 3).reshape(1, ncam * h * w, -1)
            self._pos_cache[key] = p.to(device)
        return self._pos_cache[key]

    def forward(self, images: torch.Tensor):
        B, ncam = images.shape[:2]
        f = self.input_proj(self.trunk(images.flatten(0, 1)))                    # (B*ncam, D, h, w)
        D, h, w = f.shape[1:]
        tokens = f.view(B, ncam, D, h, w).permute(0, 1, 3, 4, 2).reshape(B, ncam * h * w, D)
        return tokens, self._pos(ncam, h, w, images.device)


@register("backbone", "resnet18")
def build_resnet18(pcfg: dict, **kw) -> nn.Module:
    return ResNetBackbone(pcfg["hidden_dim"], kw.get("pretrained", pcfg.get("pretrained_backbone", True)),
                          kw.get("activation", pcfg.get("activation", "relu")),
                          kw.get("norm", pcfg.get("backbone_norm", "frozen_batchnorm2d")))
