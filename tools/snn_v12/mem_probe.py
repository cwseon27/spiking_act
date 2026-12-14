"""backbone-only 학습 몇 step의 GPU 최대 메모리 측정 (프로세스 메모리 상한을 걸고 실행).

python tools/snn_v12/mem_probe.py --cap-mib 3200 --micro 2 --out runs/v12/memprobe/mb2
박사님 학습기(policy.spiking_act.train)를 그대로 3 step 돌린다 (effective batch 8, val 1 batch, 체크포인트는 out에만).
"""
import argparse
import runpy
import sys

import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ap = argparse.ArgumentParser()
ap.add_argument("--cap-mib", type=int, required=True)
ap.add_argument("--micro", type=int, required=True)
ap.add_argument("--precision", default="fp16")
ap.add_argument("--out", required=True)
a = ap.parse_args()
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(a.cap_mib * 2**20 / total)
sys.argv = ["train", "--config", "runs/v12/backbone_only/config.yaml", "--out", a.out, "--steps", "3",
            "--micro-batch-size", str(a.micro), "--workers", "2", "--precision", a.precision, "--device", "cuda",
            "--log-every", "1", "--val-every", "1000", "--ckpt-every", "1000", "--val-batches", "1"]
runpy.run_module("policy.spiking_act.train", run_name="__main__")
