"""ANN ACT (Phase 4). import하면 registry에 등록된다.

backbone "resnet18", encoder/decoder/cvae_encoder "transformer", head "linear", policy "act".
"""
from policy.act import backbone, policy, transformer  # noqa: F401  (등록)
from policy.act.policy import ACTPolicy  # noqa: F401
