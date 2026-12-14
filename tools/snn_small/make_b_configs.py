"""B1/B2 설정: A2 또는 A3(dev 성공률이 높은 쪽) 설정 + backbone BatchNorm affine 학습 (통계 고정).

python tools/snn_small/make_b_configs.py --start a3 --out runs/small/configs
backbone은 항상 spiking_resnet18_cal (A2에서 시작하면 theta 전부 1.0 = spiking_resnet18과 같은 출력, 테스트로 확인)
이어야 B2의 단계별 T 평균(stage_means)을 쓸 수 있다.
"""
import argparse
import copy
from pathlib import Path

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--start", choices=("a2", "a3"), required=True)
ap.add_argument("--out", type=Path, default=Path("runs/small/configs"))
a = ap.parse_args()
cfg = yaml.safe_load((a.out / f"{a.start}.yaml").read_text())
bb = cfg["policy"]["backbone"]
if bb["name"] == "spiking_resnet18":
    bb["name"] = "spiking_resnet18_cal"
    bb["thresholds"] = {}
cfg["policy"]["backbone_norm"] = "affine_frozen_batchnorm2d"
for name, note in (("b1", f"start {a.start}; BN affine trainable"), ("b2", f"start {a.start}; BN affine trainable; distill layer1-4")):
    c = copy.deepcopy(cfg)
    c["note"] = note
    (a.out / f"{name}.yaml").write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False))
    print("wrote", a.out / f"{name}.yaml", note)
