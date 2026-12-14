"""정책 forward(predict_chunk) 지연 시간: batch 1, 워밍업 후 N회 평균. GPU와 CPU.

python tools/snn_small/capped.py 3.2 tools/snn_small/latency.py --model ann=<ckpt> --model c0=<ckpt> \
    --obs <obs_dump.pt> --device cuda --out runs/small/latency_cuda.json
python tools/snn_small/latency.py ... --device cpu --threads 4 --out runs/small/latency_cpu.json

- 입력: eval.py --dump-obs 관측(실제 관측) 앞에서부터 하나씩 (batch 1). 반복 i는 관측 i % n을 쓴다.
- 잰 구간: policy.predict_chunk(obs) 한 번 (정규화, backbone, encoder, decoder, head, 역정규화 포함).
  policy.reset()(SNN 막전위 초기화)은 잰 구간 밖에서 매번 부른다. GPU는 앞뒤로 torch.cuda.synchronize().
- 모델을 번갈아 --rounds번 잰다 (공유 GPU/CPU 부하 변화가 한 모델에만 몰리지 않게). 각 round = 워밍업 + N회.
- 기록: round별 평균/중앙값/p90/표준편차(ms), 측정 전후 nvidia-smi(사용률, 사용 메모리, 프로세스 수), CPU load average.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import policy.spiking_act  # noqa: E402,F401  (registry 등록)
from policy.checkpoint import load_policy  # noqa: E402


def gpu_state() -> dict:
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.strip()
        name, util, used, total = [x.strip() for x in q.splitlines()[0].split(",")]
        procs = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        return {"name": name, "util_pct": int(util), "mem_used_mib": int(used), "mem_total_mib": int(total),
                "compute_procs": len([p for p in procs if p.strip()])}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


@torch.no_grad()
def measure(policy, obs, dev, warmup, iters) -> list[float]:
    n = len(obs["qpos"])
    cuda = dev.type == "cuda"
    batches = [{"qpos": obs["qpos"][i:i + 1].to(dev), "images": obs["images"][i:i + 1].to(dev)}
               for i in range(min(n, warmup + iters))]
    times = []
    for i in range(warmup + iters):
        b = batches[i % len(batches)]
        policy.reset()
        if cuda:
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        policy.predict_chunk(b)
        if cuda:
            torch.cuda.synchronize(dev)
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1e3)
    return times


def summary(t: list[float]) -> dict:
    s = sorted(t)
    return {"n": len(t), "mean_ms": statistics.fmean(t), "median_ms": statistics.median(t),
            "p90_ms": s[int(0.9 * (len(s) - 1))], "std_ms": statistics.pstdev(t), "min_ms": s[0], "max_ms": s[-1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="이름=체크포인트")
    ap.add_argument("--obs", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4, help="CPU 스레드 수 (torch.set_num_threads)")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    dev = torch.device("cuda", 0) if a.device == "cuda" else torch.device("cpu")
    obs = torch.load(a.obs, map_location="cpu", weights_only=True)
    models = {}
    for spec in a.model:
        name, ck = spec.split("=", 1)
        pol, c = load_policy(ck, dev)
        models[name] = {"policy": pol, "ckpt": str(Path(ck).resolve()), "step": c["step"],
                        "policy_cfg": {k: c["config"]["policy"].get(k) for k in ("name", "backbone", "hidden_dim", "dim_feedforward", "T")}}
    rec = {"device": str(dev), "torch": torch.__version__, "threads": torch.get_num_threads(),
           "warmup": a.warmup, "iters": a.iters, "rounds": a.rounds, "obs": str(Path(a.obs).resolve()),
           "env": {k: os.environ.get(k) for k in ("SJ_LIF_CUDA_IMPLEMENTATION", "OMP_NUM_THREADS", "MUJOCO_GL")},
           "cpu": cpu_name(), "loadavg_before": os.getloadavg(), "gpu_before": gpu_state() if dev.type == "cuda" else None,
           "rounds_detail": [], "models": {}}
    if dev.type == "cuda":
        rec["cuda_device"] = torch.cuda.get_device_name(dev)
        rec["cudnn_benchmark"] = torch.backends.cudnn.benchmark
    alltimes = {n: [] for n in models}
    for r in range(a.rounds):
        for name, m in models.items():
            g0 = gpu_state() if dev.type == "cuda" else None
            t = measure(m["policy"], obs, dev, a.warmup, a.iters)
            alltimes[name] += t
            row = {"round": r, "model": name, **summary(t), "loadavg": os.getloadavg(), "gpu": g0}
            rec["rounds_detail"].append(row)
            print(f"round {r} {name}: mean {row['mean_ms']:.2f} ms, median {row['median_ms']:.2f}, p90 {row['p90_ms']:.2f}"
                  f" | gpu {g0}", flush=True)
    for name, m in models.items():
        rs = [x["mean_ms"] for x in rec["rounds_detail"] if x["model"] == name]
        rec["models"][name] = {"ckpt": m["ckpt"], "step": m["step"], "policy": m["policy_cfg"],
                               "first_round": next(x for x in rec["rounds_detail"] if x["model"] == name),
                               "round_means_ms": rs, "all": summary(alltimes[name])}
    rec["loadavg_after"] = os.getloadavg()
    rec["gpu_after"] = gpu_state() if dev.type == "cuda" else None
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print("DONE", a.out)


if __name__ == "__main__":
    main()
