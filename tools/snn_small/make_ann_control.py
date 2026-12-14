"""대조군: 작은 ANN 선택 체크포인트에서 원본 학습기(train.py)로 30k step 추가 학습할 준비.

python tools/snn_small/make_ann_control.py --ann <원본 runs>/act_small_n200_s0/step_080000.pt --seed 0 --out runs/small/ctrl_s0

train.py는 수정하지 않는다. train.py의 `--resume`은 out/last.pt의 model/optimizer/step을 불러오므로,
여기서 out/last.pt를 "ANN 가중치 + 새로 만든 AdamW(상태 없음) + step 0"으로 만들어 두고
`train.py --config out/control_config.yaml --out out --resume --steps 30000 --ckpt-every 5000 --seed S`로 돌린다.
= SNN(C0~C2)과 같은 시작점(학습이 끝난 ANN 가중치, 새 optimizer), 같은 lr 1e-5, effective batch 8, 30k step.
다른 점: ANN은 FP32, batch 8 한 번에 (SNN은 FP16, micro-batch 2 x 4), 증류 없음, 데이터 순서는 train.py 방식.

출력: out/control_config.yaml, out/last.pt (초기 상태), out/control_init.json (ANN 경로, sha256, step, 설정)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from policy.checkpoint import save_checkpoint  # noqa: E402
from policy.registry import build_policy  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=30000)
    args = ap.parse_args()

    ck = torch.load(args.ann, map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(ck["config"])
    cfg.pop("meta", None)
    cfg["seed"] = args.seed
    cfg["train"]["num_steps"] = args.steps
    cfg["train"]["ckpt_every"] = 5000
    assert cfg["policy"]["name"] == "act" and cfg["policy"]["hidden_dim"] == 256, cfg["policy"]
    assert cfg["train"]["lr"] == 1e-5 and cfg["train"]["lr_backbone"] == 1e-5 and cfg["train"]["batch_size"] == 8

    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.glob("step_*.pt")) or (args.out / "metrics.jsonl").exists():
        raise SystemExit(f"{args.out}: 이미 학습 결과가 있다. 지우고 다시 만든다.")
    (args.out / "control_config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))

    bcfg = copy.deepcopy(cfg)
    bcfg["policy"]["pretrained_backbone"] = False      # 가중치는 아래에서 ANN 것으로 덮는다
    policy = build_policy(bcfg)
    policy.load_state_dict(ck["model"], strict=True)
    tc = cfg["train"]
    opt = torch.optim.AdamW(policy.param_groups(tc["lr"], tc["lr_backbone"], tc["weight_decay"]),
                            lr=tc["lr"], weight_decay=tc["weight_decay"])
    assert not opt.state_dict()["state"]
    save_checkpoint(args.out / "last.pt", policy, cfg, 0, {"init_from": str(args.ann)}, optimizer=opt)

    info = {"ann": str(args.ann), "ann_sha256": sha256(args.ann), "ann_step": int(ck["step"]), "seed": args.seed,
            "steps": args.steps, "optimizer": "AdamW, 새로 만듦 (상태 없음)", "lr": tc["lr"], "lr_backbone": tc["lr_backbone"],
            "weight_decay": tc["weight_decay"], "batch_size": tc["batch_size"], "kl_weight": tc["kl_weight"],
            "trainer": "train.py (수정 없음) --resume", "init_last_sha256": sha256(args.out / "last.pt")}
    (args.out / "control_init.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
