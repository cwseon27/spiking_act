"""자동 수집: 스크립트 전문가 에피소드를 HDF5로 저장 (Phase 3).

python -m data.collect --num 220 --workers 8 [--start-seed 0] [--out data/episodes]

- seed를 start_seed부터 차례로 시도해 **성공한 에피소드만** 저장한다. 에피소드 id = seed
  (`episode_{seed:06d}.hdf5`). 전문가가 실패한 seed는 파일이 없고 `collect_log.jsonl`에 남는다.
- 결과는 항상 "start_seed부터 성공한 처음 N개 seed"다. 병렬로 조금 더 돌린 seed는 마지막에 지운다.
- 중단 후 같은 명령으로 재개: 이미 있는 파일과 로그의 실패 seed는 건너뛴다. 파일은 `.tmp`에 쓰고 끝나면 rename.
- 워커마다 env를 따로 만든다 (렌더링 포함, MUJOCO_GL=egl).

에피소드 파일 스키마 (PLAN.md Phase 3)
  /observations/qpos           (T, 8)  float32  팔 7 (rad) + 그리퍼 qpos / 1.1 (0 열림 ~ 1 닫힘) = obs["state"]
  /observations/qvel           (T, 8)  float32  팔 7 (rad/s) + 그리퍼 qvel / 1.1. 정책 입력에는 쓰지 않음
  /observations/images/wrist   (T, 240, 320, 3) uint8  gzip, 프레임 단위 chunk
  /observations/images/third   (T, 240, 320, 3) uint8  〃
  /action                      (T, 8)  float32  step t에서 명령한 목표 (env.step에 넣은 값)
  /extras/phase                (T,)    bytes    step t의 전문가 구간 이름 (approach, descend, close, ...)
  /extras/cube_pos             (T, 3)  float32  obs[t] 시점 큐브 중심 world 위치
  ※ /extras/ 는 분석용 부가 정보다. **정책 입력이나 학습 target으로 쓰지 않는다.**
  attrs: seed, success, cube_pos(초기), cube_yaw(초기, rad), target_pos, final_cube_pos, final_xy_err,
         num_steps(T), control_hz, interface_version, menagerie_commit, expert_params(JSON)
  obs[t]를 보고 action[t]를 낸 쌍이 같은 인덱스. T는 성공 판정(terminate_on_success)이 난 step 수.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

CAMS = ("wrist", "third")
GZIP_LEVEL = 4


def episode_path(out: Path, seed: int) -> Path:
    return out / f"episode_{seed:06d}.hdf5"


_ENV = None


def _get_env():
    global _ENV
    if _ENV is None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        from sim.env import PickPlaceEnv
        _ENV = PickPlaceEnv(render=True)
    return _ENV


def run_episode(env, seed: int):
    """전문가 한 에피소드. (기록 dict, 요약 dict). 실패 시 기록은 None."""
    from sim.expert import ScriptedExpert

    obs = env.reset(seed)
    init_cube, init_yaw, tgt = env.cube_pos(), env.cube_yaw, env.target_pos()
    ex = ScriptedExpert(env, seed=seed)
    if not ex.plan():
        return None, {"seed": seed, "success": False, "reason": f"ik:{ex.fail_reason}", "steps": 0}
    rec = {k: [] for k in ("qpos", "qvel", "wrist", "third", "action", "phase", "cube_pos")}
    d, gm = env.data, env.grip_max
    info = {"success": False}
    for _ in range(env.max_steps):
        a = ex.act()
        rec["qpos"].append(obs["state"])
        qv = np.empty(8, np.float32)
        qv[:7] = d.qvel[env.arm_dadr]
        qv[7] = d.qvel[env.grip_dadr] / gm
        rec["qvel"].append(qv)
        for c in CAMS:
            rec[c].append(obs["images"][c])
        rec["action"].append(a)
        rec["phase"].append(ex.phase if ex.t > 0 else ex.phases[0])
        rec["cube_pos"].append(env.cube_pos().astype(np.float32))
        obs, done, info = env.step(a)
        if done:
            break
    T = len(rec["action"])
    final = env.cube_pos()
    summ = {"seed": seed, "success": bool(info["success"]), "steps": T,
            "final_xy_err": float(np.linalg.norm(final[:2] - tgt[:2])),
            "reason": "" if info["success"] else "no success by max_steps"}
    if not info["success"]:
        return None, summ
    rec["attrs"] = {"cube_pos": init_cube, "cube_yaw": float(init_yaw), "target_pos": tgt, "final_cube_pos": final,
                    "final_xy_err": summ["final_xy_err"], "expert_params": json.dumps(asdict(ex.p), default=float)}
    return rec, summ


def write_episode(path: Path, rec: dict, seed: int, cfg: dict) -> None:
    import h5py

    tmp = path.with_suffix(".hdf5.tmp")
    T = len(rec["action"])
    with h5py.File(tmp, "w") as f:
        o = f.create_group("observations")
        o.create_dataset("qpos", data=np.asarray(rec["qpos"], np.float32))
        o.create_dataset("qvel", data=np.asarray(rec["qvel"], np.float32))
        im = o.create_group("images")
        for c in CAMS:
            arr = np.asarray(rec[c], np.uint8)
            im.create_dataset(c, data=arr, chunks=(1,) + arr.shape[1:], compression="gzip", compression_opts=GZIP_LEVEL)
        f.create_dataset("action", data=np.asarray(rec["action"], np.float32))
        e = f.create_group("extras")
        e.attrs["note"] = "분석용 부가 정보. 정책 입력/학습 target으로 쓰지 않는다."
        e.create_dataset("phase", data=np.array(rec["phase"], dtype="S16"))
        e.create_dataset("cube_pos", data=np.asarray(rec["cube_pos"], np.float32))
        a = f.attrs
        a["seed"] = seed
        a["success"] = True
        a["num_steps"] = T
        a["control_hz"] = cfg["control"]["control_hz"]
        a["interface_version"] = str(cfg["interface_version"])
        a["menagerie_commit"] = cfg["model"]["menagerie_commit"]
        for k, v in rec["attrs"].items():
            a[k] = v
    tmp.rename(path)


def worker(seed: int, out: str):
    env = _get_env()
    t0 = time.time()
    rec, summ = run_episode(env, seed)
    if rec is not None:
        write_episode(episode_path(Path(out), seed), rec, seed, env.cfg)
    summ["seconds"] = time.time() - t0
    return summ


def collect(num: int, workers: int, start_seed: int, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    for t in out.glob("*.tmp"):
        t.unlink()
    log_path = out / "collect_log.jsonl"
    failed = set()
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            r = json.loads(line)
            if not r["success"]:
                failed.add(r["seed"])
    have = {int(p.stem.split("_")[1]) for p in out.glob("episode_*.hdf5")}

    def done_count():
        return sum(1 for s in have if s >= start_seed)

    t0 = time.time()
    next_seed = start_seed
    n_new = n_fail_new = 0
    with ProcessPoolExecutor(workers) as ex, open(log_path, "a") as log:
        while done_count() < num:
            batch = []
            while len(batch) < min(max(workers, num - done_count()), workers * 4):
                if next_seed > 99999:
                    raise SystemExit("수집 seed는 0 ~ 99999 (평가 seed 100000 이상과 겹치면 안 됨)")
                if next_seed not in have and next_seed not in failed:
                    batch.append(next_seed)
                next_seed += 1
            futs = [ex.submit(worker, s, str(out)) for s in batch]
            for fu in as_completed(futs):
                r = fu.result()
                log.write(json.dumps(r) + "\n")
                log.flush()
                if r["success"]:
                    have.add(r["seed"])
                    n_new += 1
                else:
                    failed.add(r["seed"])
                    n_fail_new += 1
                    print(f"  실패 seed {r['seed']}: {r['reason']}")
            print(f"  {done_count()}/{num} ({time.time() - t0:.0f} s)")
    # 처음 N개 성공 seed만 남긴다
    keep = sorted(s for s in have if s >= start_seed)[:num]
    for s in sorted(have):
        if s >= start_seed and s not in keep:
            episode_path(out, s).unlink()
    elapsed = time.time() - t0
    files = [episode_path(out, s) for s in keep]
    size = sum(f.stat().st_size for f in files)
    print(f"완료: 성공 {len(keep)}개 (seed {keep[0]}~{keep[-1]}), 이번 실행 새로 저장 {n_new}, 실패 {n_fail_new} "
          f"(누적 실패 seed {sorted(s for s in failed if s >= start_seed)}), {elapsed:.0f} s")
    print(f"용량: 합계 {size / 1e9:.2f} GB, 에피소드당 평균 {size / len(files) / 1e6:.1f} MB")
    return {"seeds": keep, "seconds": elapsed, "bytes": size}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument("--out", default="data/episodes")
    args = ap.parse_args()
    collect(args.num, args.workers, args.start_seed, Path(args.out))


if __name__ == "__main__":
    main()
