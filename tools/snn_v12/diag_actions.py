"""검증 20 에피소드에서 정책 action chunk 오차 (관절별 L1 rad, 그리퍼), 전문가 구간(/extras/phase)별.

python tools/snn_v12/diag_actions.py --model ann=PATH --model snn_bb=PATH ... --out runs/v12/diag/actions.json

- 모든 시점 t에서 데이터셋 관측(qpos, wrist/third 이미지)으로 predict_chunk(K=40)를 한 번 부른다 (B개씩 묶음, 교사 강요).
- 목표는 데이터셋 action[t+k]. 오차는 실행되는 앞부분 k < exec_horizon(20)만 센다 (평가에서 실제로 실행되는 부분).
  k = 0 (다음 한 step)만 본 값도 따로 적는다.
- 구간은 목표 시점 t+k의 phase로 나눈다. 원시 단위: 관절 rad, 그리퍼 action [0, 1].
- 정책 입력에 phase는 쓰지 않는다 (분석 전용 정보).
- TCP 오차: 예측 관절 목표와 데이터 관절 목표를 같은 FK(sim.ik.ArmIK.fk, tcp_r, 장면 초기 자세의 lift 등)에 넣어
  TCP 위치 차이를 수평(xy)과 수직(z)으로 나눠 mm로 적는다. 관절 오차가 손끝 위치로 얼마나 번지는지 보는 용도.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from policy.checkpoint import load_policy  # noqa: E402
from sim.env import PickPlaceEnv  # noqa: E402
from sim.ik import ArmIK  # noqa: E402

PHASES = ["approach", "descend", "close", "lift", "transport", "lower", "open", "retreat"]
DIMS = [f"j{i}" for i in range(1, 8)] + ["gripper"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="이름=체크포인트 경로")
    ap.add_argument("--episodes-dir", default="data/episodes")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    val = json.loads(Path(args.splits).read_text())["val"]
    eps = []
    for e in val:
        with h5py.File(Path(args.episodes_dir) / f"episode_{e:06d}.hdf5", "r") as f:
            eps.append(dict(id=e, qpos=f["observations/qpos"][:], action=f["action"][:],
                            phase=[p.decode() for p in f["extras/phase"][:]],
                            images=np.stack([f["observations/images/wrist"][:], f["observations/images/third"][:]], 1)))
    env = PickPlaceEnv(render=False)
    env.reset(0)
    ik = ArmIK(env.model)
    ik.set_state(env.data.qpos.copy())

    def tcp(q):
        return ik.fk(np.asarray(q[:7], float))[0]

    for ep in eps:   # 데이터 목표의 TCP는 한 번만 계산
        ep["tcp"] = np.stack([tcp(a) for a in ep["action"]])
    res = {"episodes": val, "horizon": args.horizon, "dims": DIMS, "phases": PHASES, "models": {}}
    for spec in args.model:
        name, path = spec.split("=", 1)
        policy, ck = load_policy(path, args.device)
        acc = {p: dict(sum=np.zeros(8), n=0, xy=0.0, z=0.0, xy_list=[]) for p in PHASES + ["all"]}
        first = dict(sum=np.zeros(8), n=0)
        with torch.no_grad():
            for ep in eps:
                N = len(ep["qpos"])
                for s in range(0, N, args.batch):
                    idx = list(range(s, min(N, s + args.batch)))
                    batch = {"qpos": torch.from_numpy(ep["qpos"][idx]),
                             "images": torch.from_numpy(np.ascontiguousarray(ep["images"][idx].transpose(0, 1, 4, 2, 3)))}
                    policy.reset()
                    pred = policy.predict_chunk(batch).float().cpu().numpy()     # (B, K, 8)
                    for b, t in enumerate(idx):
                        for k in range(min(args.horizon, N - t)):
                            err = np.abs(pred[b, k] - ep["action"][t + k])
                            d = (tcp(pred[b, k]) - ep["tcp"][t + k]) * 1000
                            dxy, dz = float(np.hypot(d[0], d[1])), float(abs(d[2]))
                            for key in (ep["phase"][t + k], "all"):
                                acc[key]["sum"] += err
                                acc[key]["n"] += 1
                                acc[key]["xy"] += dxy
                                acc[key]["z"] += dz
                                acc[key]["xy_list"].append(dxy)
                            if k == 0:
                                first["sum"] += err
                                first["n"] += 1
        res["models"][name] = dict(
            ckpt=path, step=ck["step"],
            by_phase={p: dict(n=a["n"], l1=(a["sum"] / max(a["n"], 1)).tolist(), tcp_xy_mm=a["xy"] / max(a["n"], 1),
                              tcp_z_mm=a["z"] / max(a["n"], 1),
                              tcp_xy_mm_p90=float(np.percentile(a["xy_list"], 90)) if a["xy_list"] else None)
                      for p, a in acc.items()},
            first_step=dict(n=first["n"], l1=(first["sum"] / first["n"]).tolist()))
        print(name, ck["step"], "all L1 (rad, j1..j7 / grip):", np.round(acc["all"]["sum"] / acc["all"]["n"], 4), flush=True)
        del policy
        torch.cuda.empty_cache()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
