"""기록된 action 재생으로 action 의미와 결정성 검증 (Phase 3).

python -m data.replay data/episodes [--workers 16]

각 에피소드: attrs.seed로 env.reset(seed) -> /action을 순서대로 env.step에 넣는다 (렌더링 없음).
  - 성공 여부와 성공 step이 기록(T)과 같은지
  - 재생 중 state(= obs["state"])가 기록된 /observations/qpos와 얼마나 다른지 (최대 절대 차)
  - 최종 큐브-목표 xy 거리
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_ENV = None


def replay_one(path: str) -> dict:
    global _ENV
    import h5py

    if _ENV is None:
        from sim.env import PickPlaceEnv
        _ENV = PickPlaceEnv(render=False)
    env = _ENV
    with h5py.File(path, "r") as f:
        seed, T = int(f.attrs["seed"]), int(f.attrs["num_steps"])
        act = f["action"][:]
        qpos = f["observations/qpos"][:]
    obs = env.reset(seed)
    dev = float(np.abs(obs["state"] - qpos[0]).max())
    info, k = {"success": False}, 0
    for t in range(T):
        obs, done, info = env.step(act[t])
        k = t + 1
        if t + 1 < T:
            dev = max(dev, float(np.abs(obs["state"] - qpos[t + 1]).max()))
        if done:
            break
    cp, tp = env.cube_pos(), env.target_pos()
    return {"seed": seed, "T": T, "success": bool(info["success"]), "steps": k, "same_length": k == T,
            "max_state_dev": dev, "final_xy_err": float(np.linalg.norm(cp[:2] - tp[:2]))}


def replay(ep_dir: Path, workers: int) -> list[dict]:
    files = [str(p) for p in sorted(ep_dir.glob("episode_*.hdf5"))]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(replay_one, files, chunksize=4))
    n = len(res)
    ok = sum(r["success"] for r in res)
    same = sum(r["success"] and r["same_length"] for r in res)
    dev = np.array([r["max_state_dev"] for r in res])
    fe = np.array([r["final_xy_err"] for r in res]) * 1000
    print(f"replay {n}개: 성공 {ok}/{n} = {ok / n * 100:.1f}%, 기록과 같은 step에 성공 {same}/{n}")
    print(f"재생 state와 기록 qpos의 최대 절대 차: 최대 {dev.max():.3g}, 0인 에피소드 {(dev == 0).sum()}/{n}")
    print(f"최종 큐브-목표 xy 거리: 중앙 {np.median(fe):.1f} mm, 최대 {fe.max():.1f} mm")
    for r in res:
        if not (r["success"] and r["same_length"]):
            print(f"  seed {r['seed']}: {r}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="?", default="data/episodes")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--min-rate", type=float, default=0.95)
    args = ap.parse_args()
    res = replay(Path(args.episodes), args.workers)
    rate = sum(r["success"] for r in res) / len(res)
    raise SystemExit(0 if rate >= args.min_rate else 1)


if __name__ == "__main__":
    main()
