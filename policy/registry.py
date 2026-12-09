"""모듈/정책 registry (Phase 4-1). 모든 교체 지점은 config의 문자열 하나로 고른다.

종류(kind)
  policy        build_policy(cfg)          cfg = 전체 config (policy/train/data). cfg["policy"]["name"]
  backbone      build_backbone(pcfg)       pcfg = cfg["policy"]. pcfg["backbone"]
  encoder       build_encoder(pcfg)        pcfg["encoder"]
  decoder       build_decoder(pcfg)        pcfg["decoder"]
  head          build_head(pcfg)           pcfg["head"]
  cvae_encoder  build_cvae_encoder(pcfg)   pcfg["cvae_encoder"]   (학습 전용)
  activation    policy.common.make_activation(spec)   ReLU <-> LIF 교체 지점
  norm          policy.common.make_norm(spec, num_features)   LayerNorm / BatchNorm 교체 지점

config 값은 문자열 또는 {"name": ..., 추가 인자} dict다. dict의 나머지 키는 builder에 keyword로 넘어간다.
  encoder: transformer
  encoder: {name: spiking_transformer, T: 4}      -> fn(pcfg, T=4)

새 모듈 등록 (팀원 B: policy/spiking_act/ 안에서)
  from policy.registry import register
  @register("encoder", "spiking_transformer")
  def build_spiking_encoder(pcfg, **kw) -> nn.Module: ...

build_*가 처음 불릴 때 policy.act와 policy.spiking_act(있으면)를 import해서 등록을 채운다.
policy.spiking_act import가 실패하면(예: spikingjelly 미설치) 경고만 내고 ANN은 계속 쓸 수 있다.
그때 찾지 못한 이름의 KeyError 메시지에 import 오류가 같이 나온다.
그 밖의 패키지는 config의 policy.plugins: ["my.module"] 로 import한다 (이쪽 오류는 그대로 올라간다).
"""
from __future__ import annotations

import importlib
import warnings
from typing import Any, Callable

KINDS = ("policy", "backbone", "encoder", "decoder", "head", "cvae_encoder", "activation", "norm")
_REGISTRY: dict[str, dict[str, Callable]] = {k: {} for k in KINDS}
_BUILTIN_PACKAGES = ("policy.act", "policy.spiking_act")
_loaded = False
_import_errors: dict[str, str] = {}


def register(kind: str, name: str, *, override: bool = False) -> Callable[[Callable], Callable]:
    """데코레이터. 같은 이름을 두 번 등록하면 오류 (override=True면 덮어씀; 테스트용)."""
    if kind not in _REGISTRY:
        raise KeyError(f"알 수 없는 kind {kind!r}. 가능한 값: {KINDS}")

    def deco(fn: Callable) -> Callable:
        if name in _REGISTRY[kind] and not override and _REGISTRY[kind][name] is not fn:
            raise KeyError(f"{kind} {name!r}는 이미 등록돼 있다")
        _REGISTRY[kind][name] = fn
        return fn

    return deco


def unregister(kind: str, name: str) -> None:
    _REGISTRY[kind].pop(name, None)


def available(kind: str) -> list[str]:
    load_builtin()
    return sorted(_REGISTRY[kind])


def load_builtin(plugins: list[str] | tuple[str, ...] = ()) -> None:
    """policy.act, policy.spiking_act(있으면), plugins를 import해 등록을 채운다."""
    global _loaded
    if not _loaded:
        _loaded = True
        for mod in _BUILTIN_PACKAGES:
            try:
                importlib.import_module(mod)
            except ModuleNotFoundError as e:
                if e.name == mod:   # 패키지 자체가 없음: 조용히 넘어간다
                    continue
                if mod == "policy.act":
                    raise
                _import_errors[mod] = f"{type(e).__name__}: {e}"
                warnings.warn(f"{mod} import 실패 ({e}). 이 패키지의 모듈은 등록되지 않는다", stacklevel=2)
            except Exception as e:
                if mod == "policy.act":
                    raise
                _import_errors[mod] = f"{type(e).__name__}: {e}"
                warnings.warn(f"{mod} import 실패 ({type(e).__name__}: {e}). 이 패키지의 모듈은 등록되지 않는다", stacklevel=2)
    for mod in plugins:
        importlib.import_module(mod)


def split_spec(spec: Any) -> tuple[str, dict]:
    """'name' 또는 {'name': ..., **kw} -> (name, kw)."""
    if isinstance(spec, str):
        return spec, {}
    if isinstance(spec, dict) and "name" in spec:
        kw = dict(spec)
        return kw.pop("name"), kw
    raise ValueError(f"모듈 지정은 문자열 또는 name 키가 있는 dict여야 한다: {spec!r}")


def get(kind: str, name: str) -> Callable:
    load_builtin()
    try:
        return _REGISTRY[kind][name]
    except KeyError:
        extra = "".join(f"\n  ({m} import 실패: {err})" for m, err in _import_errors.items())
        raise KeyError(f"{kind} {name!r}가 등록돼 있지 않다. 등록된 값: {sorted(_REGISTRY[kind])}{extra}") from None


def _build(kind: str, pcfg: dict):
    load_builtin(pcfg.get("plugins", ()))
    name, kw = split_spec(pcfg[kind])
    return get(kind, name)(pcfg, **kw)


def build_backbone(pcfg: dict):
    """이미지 (B, Ncam, 3, H, W) float(ImageNet 정규화) -> (tokens (B, N, D), pos (1 또는 B, N, D))."""
    return _build("backbone", pcfg)


def build_encoder(pcfg: dict):
    """(x (B, S, D), pos (1|B, S, D), key_padding_mask (B, S) bool | None) -> (B, S, D)."""
    return _build("encoder", pcfg)


def build_decoder(pcfg: dict):
    """(query_pos (K, D), memory (B, S, D), memory_pos (1|B, S, D)) -> (B, K, D)."""
    return _build("decoder", pcfg)


def build_head(pcfg: dict):
    """(B, K, D) -> (B, K, 8) 정규화된 action."""
    return _build("head", pcfg)


def build_cvae_encoder(pcfg: dict):
    """(qpos_n (B, 8), action_n (B, K, 8), is_pad (B, K)) -> (mu, logvar) 각 (B, latent_dim). 학습 전용."""
    return _build("cvae_encoder", pcfg)


def build_policy(cfg: dict):
    """cfg = 전체 config dict (configs/act.yaml 형식). cfg["policy"]["name"]으로 정책 클래스를 고른다."""
    pcfg = cfg["policy"]
    load_builtin(pcfg.get("plugins", ()))
    name, kw = split_spec(pcfg["name"])
    return get("policy", name)(cfg, **kw)
