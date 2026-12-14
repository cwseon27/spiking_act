"""GPU 메모리 상한을 건 채로 스크립트/모듈 실행 (공유 GPU).

python tools/snn_small/capped.py 3.2 eval.py --policy ... | python tools/snn_small/capped.py 3.2 -m energy --ckpt ...
torch.cuda.set_per_process_memory_fraction(GB * 1e9 / 전체)는 PyTorch 할당기 상한이다
(CUDA context, MuJoCo EGL 렌더링 메모리는 포함되지 않는다).
"""
import runpy
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
gb = float(sys.argv[1])
if torch.cuda.is_available():
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, gb * 1e9 / total), 0)
if sys.argv[2] == "-m":
    sys.argv = [sys.argv[3], *sys.argv[4:]]
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
else:
    sys.argv = sys.argv[2:]
    runpy.run_path(sys.argv[0], run_name="__main__")
