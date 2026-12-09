"""position 액추에이터 처짐 측정: lift와 오른팔의 명령값 대비 실제값 오차 (gravcomp 장면, 피드포워드 없음).

1) 원본 scene_ffw_sg2.xml (freejoint 베이스, gravcomp 없음)을 ctrl 0으로 4초 -> lift 처짐 (참고값)
2) 가공 장면(베이스 고정, lift_link 아래 gravcomp)에서 seed마다 reset 후
   home -> pre-grasp(빈 목표 자리 위) -> grasp 높이를 IK 관절값 그대로 명령 (warm start = 직전 명령값).
   각 자세에서 hold 초 정지 후
     TCP 오차 = 실제 TCP - 목표 Cartesian 위치 (IK 잔차 포함)
     관절 오차 = 실제 팔 관절 - 명령
   전체 실행 동안 lift: 명령값 대비 최대 편차, 변동폭(max - min)

판정 목표: 피드포워드 없이 TCP 오차 <= 2 mm, lift 변동 <= 1 mm.

사용: python tools/actuator_sag.py [--seeds 0 1 2 3 4 5 6 7 8 9] [--hold 1.0]
"""
import argparse

import mujoco
import numpy as np

from sim.config import REPO_ROOT, load_task_config
from sim.env import PickPlaceEnv
from sim.expert import make_ik
from sim.ik import grasp_yaw

TCP_TOL_MM, LIFT_TOL_MM = 2.0, 1.0


def original_lift_drop(seconds=4.0):
    cfg = load_task_config()
    m = mujoco.MjModel.from_xml_path(str(REPO_ROOT / cfg["model"]["menagerie_dir"] / cfg["model"]["scene_xml"]))
    d = mujoco.MjData(m)
    adr = m.jnt_qposadr[m.joint("lift_joint").id]
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
    return d.qpos[adr]


def run(env, seed, hold_s):
    env.reset(seed)
    task = env.sample_task(seed)
    cfg, g = env.cfg, env.cfg["grasp"]
    hold = int(round(hold_s * cfg["control"]["control_hz"]))
    lift_cmd = cfg["robot"]["lift_cmd"]
    lifts = [env.data.qpos[env.lift_qadr]]
    ik = make_ik(env)
    ik.set_state(env.data.qpos.copy())
    yaw_ref = np.deg2rad(cfg["ik"]["yaw_ref_deg"])
    q_cmd = np.array(cfg["robot"]["home_q"])
    p_home = ik.fk(q_cmd)[0]
    xy = task["target_xy"]       # 큐브와 10 cm 이상 떨어진 빈 자리
    yaw = grasp_yaw(task["cube_yaw"], yaw_ref)
    top = env.table_top
    p_pre = np.array([xy[0], xy[1], top + g["tcp_above_table"] + g["pregrasp_height"]])
    p_grasp = np.array([xy[0], xy[1], top + g["tcp_above_table"]])

    def cmd(q, n):
        a = np.concatenate([q, [0.0]]).astype(np.float32)
        for _ in range(n):
            env.step(a)
            lifts.append(env.data.qpos[env.lift_qadr])

    out = {}
    cmd(q_cmd, hold)
    out["home"] = (env.tcp_pos() - p_home, env.data.qpos[env.arm_qadr] - q_cmd)
    for name, p0, p1, y0, y1 in (("pregrasp", p_home, p_pre, yaw_ref, yaw), ("grasp", p_pre, p_grasp, yaw, yaw)):
        path, ok = ik.follow_line(q_cmd, p0, p1, y0, y1)   # warm start = 직전 명령값
        assert ok, (seed, name)
        for q in path:
            cmd(q, 1)
        q_cmd = path[-1]
        cmd(q_cmd, hold)
        out[name] = (env.tcp_pos() - p1, env.data.qpos[env.arm_qadr] - q_cmd)
    lifts = np.array(lifts)
    out["lift_dev_mm"] = np.abs(lifts - lift_cmd).max() * 1000
    out["lift_range_mm"] = (lifts.max() - lifts.min()) * 1000
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--hold", type=float, default=1.0)
    args = ap.parse_args()
    np.set_printoptions(precision=3, suppress=True)
    print(f"[원본 모델, gravcomp 없음, ctrl 0, 4 s] lift qpos = {original_lift_drop():+.4f} m")
    env = PickPlaceEnv(render=False)
    m = env.model
    gc = [m.body(b).name for b in range(m.nbody) if m.body_gravcomp[b] > 0]
    print(f"[장면] gravcomp {len(gc)} bodies ({gc[0]} ... {gc[-1]}), lift_cmd {env.cfg['robot']['lift_cmd']:+.3f}, "
          f"피드포워드 없음, 정지 {args.hold:.1f} s 후 측정")
    worst = {"home": 0.0, "pregrasp": 0.0, "grasp": 0.0}
    worst_q, worst_lift_dev, worst_lift_range = 0.0, 0.0, 0.0
    for s in args.seeds:
        o = run(env, s, args.hold)
        line = []
        for k in worst:
            te, qe = o[k]
            worst[k] = max(worst[k], np.linalg.norm(te) * 1000)
            worst_q = max(worst_q, np.abs(qe).max())
            line.append(f"{k} {np.linalg.norm(te) * 1000:4.2f}")
        worst_lift_dev = max(worst_lift_dev, o["lift_dev_mm"])
        worst_lift_range = max(worst_lift_range, o["lift_range_mm"])
        print(f" seed {s:3d}: TCP err (mm) {' | '.join(line)} | lift dev {o['lift_dev_mm']:.3f} range {o['lift_range_mm']:.3f} mm")
    print(f"\n최악: TCP home {worst['home']:.2f} / pre-grasp {worst['pregrasp']:.2f} / grasp {worst['grasp']:.2f} mm, "
          f"관절 오차 {worst_q:.2e} rad, lift 편차 {worst_lift_dev:.3f} mm, 변동폭 {worst_lift_range:.3f} mm")
    ok = max(worst.values()) <= TCP_TOL_MM and worst_lift_range <= LIFT_TOL_MM and worst_lift_dev <= LIFT_TOL_MM
    print(f"목표 (TCP <= {TCP_TOL_MM} mm, lift <= {LIFT_TOL_MM} mm): {'통과' if ok else '실패'}")


if __name__ == "__main__":
    main()
