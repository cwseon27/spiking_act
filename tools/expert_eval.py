"""스크립트 전문가 평가 (Phase 2).

python tools/expert_eval.py rate [--seeds 1000-1049]   # 성공률, 실패 유형, 성공 시점 분포, action 매끄러움
python tools/expert_eval.py tolerance [--seeds 2000-2049]  # 파지 위치/yaw를 일부러 어긋나게 했을 때 성공률 표
python tools/expert_eval.py videos [--out out/]        # 성공 3개 + 실패 1개 이상 동영상

실패 유형 (먼저 해당하는 것)
  ik        : 계획(IK) 실패 (도달 불가 / 관절 점프)
  grasp     : lift 구간 끝에 큐브가 들려 있지 않음 (못 잡음)
  drop      : 들어 올렸지만 transport 구간 끝까지 쥐고 있지 못함 (운반 중 낙하)
  place     : 300 step 안에 성공 못 함 + 큐브가 목표에서 xy_tol 이상 떨어짐 또는 테이블 위에 바로 놓이지 않음
  timeout   : 성공했지만 SUCCESS_STEP_MAX(250) step 초과, 또는 큐브는 제자리인데 성공 판정이 안 남
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SUCCESS_STEP_MAX = 250
LIFT_MIN = 0.03   # lift 구간 끝 큐브 바닥이 상판보다 이만큼 위면 들린 것으로 본다


def parse_seeds(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


_ENV = None


def _env():
    global _ENV
    if _ENV is None:
        from sim.env import PickPlaceEnv
        _ENV = PickPlaceEnv(render=False)
    return _ENV


def run_episode(seed: int, offset_xy=(0.0, 0.0), offset_yaw=0.0, frame="world", randomize=True, env=None, frames=None) -> dict:
    """한 에피소드 실행 + 실패 유형 분류. frames(list)를 주면 wrist|third 프레임을 쌓는다 (렌더 env 필요)."""
    from dataclasses import replace

    from sim.expert import ExpertParams, ScriptedExpert

    env = env or _env()
    obs = env.reset(seed)
    base = ExpertParams(pregrasp_height=env.cfg["grasp"]["pregrasp_height"],
                        grasp_offset_xy=tuple(offset_xy), grasp_offset_yaw=float(offset_yaw), grasp_offset_frame=frame)
    ex = ScriptedExpert(env, base, seed=seed if randomize else None)
    out = {"seed": seed, "offset_xy": list(offset_xy), "offset_frame": frame, "offset_yaw_deg": float(np.rad2deg(offset_yaw))}
    if not ex.plan():
        out.update(success=False, failure="ik", detail=ex.fail_reason, plan_len=0)
        return out
    acts = np.array(ex.actions)
    dq = np.abs(np.diff(acts[:, :7], axis=0)).max(axis=1)
    out.update(plan_len=len(acts), max_dq=float(dq.max()))
    top, half = env.table_top, env.cube_half
    lifted = held_after_transport = None
    info = {"success": False}
    k = 0
    if frames is not None:
        frames.append((obs, "reset", k, False))
    while k < env.max_steps:
        a = ex.act()
        obs, done, info = env.step(a)
        k += 1
        ph = ex.phase
        nxt = ex.phases[ex.t] if ex.t < len(ex.phases) else None
        if frames is not None:
            frames.append((obs, ph, k, info["success"]))
        if ph == "lift" and nxt != "lift" and lifted is None:
            lifted = bool(env.cube_pos()[2] - half - top > LIFT_MIN and env.cube_gripper_contact())
        if ph == "transport" and nxt != "transport" and held_after_transport is None:
            held_after_transport = bool(env.cube_pos()[2] - half - top > LIFT_MIN and env.cube_gripper_contact())
        if done:
            break
    cp, tp = env.cube_pos(), env.target_pos()
    xy_err = float(np.linalg.norm(cp[:2] - tp[:2]))
    out.update(steps=k, xy_err=xy_err, cube_z_err=float(cp[2] - top - half))
    if info["success"]:
        out["success_step"] = k
        ok = k <= SUCCESS_STEP_MAX
        out.update(success=ok, failure=None if ok else "timeout", detail="" if ok else f"success at {k}")
        return out
    out["success"] = False
    if not lifted:
        out.update(failure="grasp", detail=f"cube z {cp[2] - top - half:+.3f}")
    elif not held_after_transport:
        out.update(failure="drop", detail="")
    elif xy_err >= env.cfg["success"]["xy_tol"] or abs(cp[2] - top - half) > env.cfg["success"]["z_tol"]:
        out.update(failure="place", detail=f"xy err {xy_err * 1000:.1f} mm, z err {(cp[2] - top - half) * 1000:+.1f} mm")
    else:
        out.update(failure="timeout", detail="no success by max_steps")
    return out


def _run(args):
    return run_episode(*args)


def pmap(jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_run, jobs, chunksize=4))


# ---------------------------------------------------------------------- rate
def smoothness(seeds):
    """연속 action 관절 변화 분포, 구간 경계에서의 변화와 2차 차분(가속) 비교."""
    from sim.expert import ScriptedExpert

    env = _env()
    all_dq, boundary_dq, all_dd, boundary_dd, grip_jumps = [], [], [], [], []
    for s in seeds:
        env.reset(s)
        ex = ScriptedExpert(env, seed=s)
        if not ex.plan():
            continue
        q = np.array(ex.actions)[:, :7].astype(float)
        q = np.vstack([np.array(env.cfg["robot"]["home_q"])[None], q])   # reset 직후 명령(home) -> 첫 action 포함
        dq = np.abs(np.diff(q, axis=0)).max(axis=1)            # dq[i] = |q[i+1] - q[i]|
        dd = np.abs(np.diff(q, n=2, axis=0)).max(axis=1)       # dd[i] = |q[i+2] - 2 q[i+1] + q[i]|
        ph = ["reset"] + ex.phases
        bnd = [i for i in range(1, len(ph)) if ph[i] != ph[i - 1]]   # q[i]가 새 구간의 첫 명령
        all_dq.append(dq)
        all_dd.append(dd)
        boundary_dq += [dq[i - 1] for i in bnd] + [dq[i] for i in bnd if i < len(dq)]
        boundary_dd += [dd[i - 2] for i in bnd if i >= 2] + [dd[i - 1] for i in bnd if 1 <= i - 1 < len(dd)]
        g = np.array(ex.actions)[:, 7]
        grip_jumps.append(np.abs(np.diff(g)).max())
    all_dq, all_dd = np.concatenate(all_dq), np.concatenate(all_dd)
    pct = lambda x: {p: float(np.percentile(x, p)) for p in (50, 90, 99, 100)}
    return {"dq": pct(all_dq), "dq_boundary_max": float(max(boundary_dq)), "dd": pct(all_dd),
            "dd_boundary_max": float(max(boundary_dd)), "n_steps": int(all_dq.size), "grip_jump_max": float(max(grip_jumps)),
            "dq_hist": np.histogram(all_dq, bins=[0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15])[0].tolist()}


def cmd_rate(args):
    seeds = parse_seeds(args.seeds)
    res = pmap([(s,) for s in seeds], args.workers)
    n = len(res)
    ok = [r for r in res if r["success"]]
    print(f"seed {seeds[0]}~{seeds[-1]}: 성공 {len(ok)}/{n} = {len(ok) / n * 100:.0f}% (성공 판정 {SUCCESS_STEP_MAX} step 이내)")
    types = {}
    for r in res:
        if not r["success"]:
            types.setdefault(r["failure"], []).append(r)
    for t in ("ik", "grasp", "drop", "place", "timeout"):
        rs = types.get(t, [])
        print(f"  {t:8s} {len(rs):2d}  " + "; ".join(f"seed {r['seed']}: {r.get('detail', '')}" for r in rs[:10])
              + (" ..." if len(rs) > 10 else ""))
    st = np.array([r["success_step"] for r in res if "success_step" in r])
    if st.size:
        print(f"성공 시점 (step, {st.size}개): 최소 {st.min()}, 중앙 {int(np.median(st))}, 최대 {st.max()}, 평균 {st.mean():.1f}")
    pl = np.array([r["plan_len"] for r in res if r.get("plan_len")])
    print(f"계획 길이 (home 복귀 포함): 최소 {pl.min()}, 중앙 {int(np.median(pl))}, 최대 {pl.max()}")
    xe = np.array([r["xy_err"] for r in ok]) * 1000
    print(f"성공 에피소드 큐브-목표 xy 오차: 중앙 {np.median(xe):.1f} mm, 최대 {xe.max():.1f} mm")
    sm = smoothness(seeds)
    print(f"action 매끄러움 ({sm['n_steps']} step 쌍, 관절 7개 중 최대 |Δq|, rad):")
    print(f"  |Δq| 중앙 {sm['dq'][50]:.4f}, 90% {sm['dq'][90]:.4f}, 99% {sm['dq'][99]:.4f}, 최대 {sm['dq'][100]:.4f}; "
          f"구간 경계 앞뒤 최대 {sm['dq_boundary_max']:.4f}")
    print(f"  |Δ²q| 중앙 {sm['dd'][50]:.5f}, 99% {sm['dd'][99]:.5f}, 최대 {sm['dd'][100]:.5f}; 구간 경계 최대 {sm['dd_boundary_max']:.5f}")
    print(f"  |Δq| 히스토그램 [0, .005, .01, .02, .03, .04, .05, .075, .1, .15]: {sm['dq_hist']}")
    print(f"  그리퍼 명령 최대 변화 {sm['grip_jump_max']:.2f} (닫기/열기는 한 step에 바뀜)")
    if args.json:
        Path(args.json).write_text(json.dumps({"episodes": res, "smoothness": sm}, indent=1))


# ---------------------------------------------------------------------- tolerance
def cmd_tolerance(args):
    seeds = parse_seeds(args.seeds)
    # 요청 범위: world x, y ±5/10/15/20 mm, yaw ±10/20/30°. 경계를 찾으려고 25/30/40 mm, 40/45°,
    # 그리퍼 좌표계(닫힘 축 y_g / 수직 축 x_g)도 같이 잰다.
    D = (5, 10, 15, 20, 25, 30, 40)
    conds = [("기준", (0.0, 0.0), 0.0, "world")]
    for frame, (ax, ay) in (("world", ("x", "y")), ("gripper", ("x_g(수직)", "y_g(닫힘)"))):
        for d in D:
            for sgn in (1, -1):
                conds.append((f"{ax} {sgn * d:+d} mm", (sgn * d / 1000, 0.0), 0.0, frame))
                conds.append((f"{ay} {sgn * d:+d} mm", (0.0, sgn * d / 1000), 0.0, frame))
    for a in (10, 20, 30, 40, 45):
        for sgn in (1, -1):
            conds.append((f"yaw {sgn * a:+d}°", (0.0, 0.0), np.deg2rad(sgn * a), "world"))
    jobs = [(s, xy, yaw, fr) for _, xy, yaw, fr in conds for s in seeds]
    res = pmap(jobs, args.workers)
    rows = []
    for i, (name, xy, yaw, frame) in enumerate(conds):
        rs = res[i * len(seeds):(i + 1) * len(seeds)]
        types = {}
        for r in rs:
            if not r["success"]:
                types[r["failure"]] = types.get(r["failure"], 0) + 1
        rate = sum(r["success"] for r in rs) / len(rs)
        xe = [r["xy_err"] * 1000 for r in rs if r["success"]]
        rows.append({"cond": name, "frame": frame, "offset_xy_mm": [v * 1000 for v in xy], "offset_yaw_deg": float(np.rad2deg(yaw)),
                     "place_err_mm_median": float(np.median(xe)) if xe else None,
                     "rate": rate, "failures": types, "fail_seeds": [r["seed"] for r in rs if not r["success"]],
                     "fail_by_type": {t: [r["seed"] for r in rs if r.get("failure") == t] for t in types}})
        print(f"{frame:7s} {name:16s} 성공 {rate * 100:5.1f}%  놓은 위치 오차 중앙 "
              f"{rows[-1]['place_err_mm_median'] or float('nan'):5.1f} mm  실패 {types}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))


# ---------------------------------------------------------------------- videos
def save_video(path, seed, offset_xy=(0.0, 0.0), offset_yaw=0.0, frame="world", scale=2):
    import imageio.v3 as iio

    from sim.demo import _label
    from sim.env import PickPlaceEnv

    env = PickPlaceEnv(render=True)
    frames = []
    r = run_episode(seed, offset_xy, offset_yaw, frame, env=env, frames=frames)
    imgs = []
    for obs, ph, k, succ in frames:
        row = np.concatenate([obs["images"]["wrist"], obs["images"]["third"]], axis=1).repeat(scale, 0).repeat(scale, 1)
        tag = f"seed {seed} | step {k:3d} | {ph} | success {succ}"
        if offset_xy != (0.0, 0.0) or offset_yaw:
            tag += f" | offset {frame} {offset_xy[0] * 1000:+.0f},{offset_xy[1] * 1000:+.0f} mm {np.rad2deg(offset_yaw):+.0f}deg"
        imgs.append(_label(row, tag))
    imgs += [imgs[-1]] * 10
    iio.imwrite(path, np.stack(imgs), fps=env.cfg["control"]["control_hz"], codec="libx264", macro_block_size=8)
    env.close()
    print(f"{path}: success {r['success']}, failure {r.get('failure')}, {r.get('detail', '')}, steps {r.get('steps')}")
    return r


def cmd_videos(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rate = json.loads(Path(args.rate_json).read_text())["episodes"] if args.rate_json else []
    succ = [r["seed"] for r in rate if r["success"]][:3] or [1000, 1001, 1002]
    for s in succ:
        save_video(out / f"expert_success_seed{s}.mp4", s)
    fails = [r for r in rate if not r["success"]]
    if fails:
        for r in fails[:2]:
            save_video(out / f"expert_fail_{r['failure']}_seed{r['seed']}.mp4", r["seed"])
    if args.tol_json and not fails:
        # 실패 에피소드가 없으면 어긋난 파지의 실패 사례: 실패 유형마다 오프셋이 가장 작은 조건의 첫 seed
        rows = json.loads(Path(args.tol_json).read_text())
        print("기본 전문가 실패 없음 -> 어긋난 파지의 실패 사례 저장 (유형별 최소 오프셋)")
        for t in ("grasp", "drop", "place"):
            cand = [r for r in rows if r.get("fail_by_type", {}).get(t)]
            if not cand:
                continue
            r = min(cand, key=lambda r: (np.hypot(*r["offset_xy_mm"]), -r["rate"]))
            s = r["fail_by_type"][t][0]
            xy = tuple(v / 1000 for v in r["offset_xy_mm"])
            tag = f"{r['frame']}_{xy[0] * 1000:+.0f}_{xy[1] * 1000:+.0f}mm".replace("+", "p").replace("-", "m")
            save_video(out / f"expert_fail_{t}_offset_{tag}_seed{s}.mp4", s, xy, np.deg2rad(r["offset_yaw_deg"]), r["frame"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("rate")
    a.add_argument("--seeds", default="1000-1049")
    a.add_argument("--workers", type=int, default=16)
    a.add_argument("--json", default="out/expert_rate.json")
    b = sub.add_parser("tolerance")
    b.add_argument("--seeds", default="2000-2049")
    b.add_argument("--workers", type=int, default=16)
    b.add_argument("--json", default="out/expert_tolerance.json")
    c = sub.add_parser("videos")
    c.add_argument("--out", default="out/")
    c.add_argument("--rate-json", default="out/expert_rate.json")
    c.add_argument("--tol-json", default="out/expert_tolerance.json")
    args = ap.parse_args()
    {"rate": cmd_rate, "tolerance": cmd_tolerance, "videos": cmd_videos}[args.cmd](args)


if __name__ == "__main__":
    main()
