"""파지 높이 확인 (gravcomp 장면, IK 관절값을 그대로 명령).

1) 빈 자리(목표 위치)에서 파지 높이(상판 + grasp.tcp_above_table)로 내려가 그리퍼를 완전히 닫고(action 1)
   손끝 최저점의 상판 위 높이와 손가락-테이블 접촉 여부를 본다. 목표: 손끝 +10 mm.
2) 실제 큐브를 스크립트 전문가로 집은 상태(닫기 대기 끝)에서 패드 안쪽 면의 z 범위와 큐브 z 범위가
   겹치는 높이, 손가락-큐브 접촉점 높이를 본다.

사용: python tools/grasp_clearance.py [--seeds 0 1 2 3 4]
"""
import argparse

import mujoco
import numpy as np

from sim.env import PickPlaceEnv
from sim.expert import ScriptedExpert, make_ik
from sim.ik import grasp_yaw
from measure_gripper import FINGERS, verts_in_link7  # 같은 tools/ 디렉터리 (python tools/grasp_clearance.py)

PADS = ("gripper_r_r2", "gripper_r_l2")


def world_verts(env, body):
    m, d = env.model, env.data
    b7 = m.body("arm_r_link7").id
    R7, p7 = d.xmat[b7].reshape(3, 3), d.xpos[b7]
    return p7 + verts_in_link7(m, d, body) @ R7.T


def lowest_tip_world(env):
    return min(world_verts(env, b)[:, 2].min() for b in FINGERS)


def pad_face_z(env):
    """패드 안쪽 면(link7 y 방향으로 가장 안쪽에서 1.5 mm 이내 정점)의 world z 범위."""
    m, d = env.model, env.data
    zs = []
    for b, sign in ((PADS[0], 1), (PADS[1], -1)):
        v7 = verts_in_link7(m, d, b)
        inner = v7[:, 1].min() if sign > 0 else v7[:, 1].max()
        sel = np.abs(v7[:, 1] - inner) < 0.0015
        zs.append(world_verts(env, b)[sel, 2])
    z = np.concatenate(zs)
    return z.min(), z.max()


def contacts(env, other_body):
    m, d = env.model, env.data
    fing = {m.body(b).id for b in FINGERS}
    out = []
    for i in range(d.ncon):
        b1, b2 = m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]
        if (b1 in fing and b2 == other_body) or (b2 in fing and b1 == other_body):
            out.append(d.contact[i].pos.copy())
    return out


def empty_close(env, seed):
    env.reset(seed)
    task = env.sample_task(seed)
    cfg, g = env.cfg, env.cfg["grasp"]
    ik = make_ik(env)
    ik.set_state(env.data.qpos.copy())
    yaw_ref = np.deg2rad(cfg["ik"]["yaw_ref_deg"])
    q = np.array(cfg["robot"]["home_q"])
    p_home = ik.fk(q)[0]
    xy, top = task["target_xy"], env.table_top
    yaw = grasp_yaw(task["cube_yaw"], yaw_ref)
    p_pre = np.array([xy[0], xy[1], top + g["tcp_above_table"] + g["pregrasp_height"]])
    p_grasp = np.array([xy[0], xy[1], top + g["tcp_above_table"]])
    path, ok = ik.follow_line(q, p_home, p_pre, yaw_ref, yaw)
    path2, ok2 = ik.follow_line(path[-1], p_pre, p_grasp, yaw, yaw)
    assert ok and ok2
    for qq in path + path2 + [path2[-1]] * 20:
        env.step(np.concatenate([qq, [0.0]]).astype(np.float32))
    for _ in range(40):  # 완전히 닫기 (2 s)
        env.step(np.concatenate([path2[-1], [1.0]]).astype(np.float32))
    return {"tip_mm": (lowest_tip_world(env) - top) * 1000,
            "table_contact": len(contacts(env, env.model.body("table").id)) > 0,
            "tcp_err_mm": np.linalg.norm(env.tcp_pos() - p_grasp) * 1000,
            "grip_state": float(env.get_state()[7])}


def cube_grasp(env, seed):
    env.reset(seed)
    ex = ScriptedExpert(env)
    assert ex.plan()
    while not ex.done():
        env.step(ex.act())
        if ex.phase == "close" and ex.phases[ex.t] != "close":   # 닫기 대기 마지막 step
            break
    top = env.table_top
    pz0, pz1 = pad_face_z(env)
    m, d = env.model, env.data
    g = env.cube_geom
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * m.geom_size[g]
    cz = (d.geom_xpos[g] + corners @ d.geom_xmat[g].reshape(3, 3).T)[:, 2]
    cz0, cz1 = cz.min(), cz.max()
    cpts = contacts(env, env.cube_body)
    return {"pad": ((pz0 - top) * 1000, (pz1 - top) * 1000), "cube": ((cz0 - top) * 1000, (cz1 - top) * 1000),
            "overlap_mm": (min(pz1, cz1) - max(pz0, cz0)) * 1000,
            "contact_z_mm": [(p[2] - top) * 1000 for p in cpts],
            "tcp_mm": (env.tcp_pos()[2] - top) * 1000, "grip_state": float(env.get_state()[7])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    env = PickPlaceEnv(render=False)
    g = env.cfg["grasp"]
    print(f"파지 TCP 높이 = 상판 + {g['tcp_above_table'] * 1000:.1f} mm, 큐브 높이 {env.cfg['cube']['size'] * 1000:.0f} mm")
    print("[1] 빈 자리에서 완전히 닫기 (action 1, 2 s)")
    for s in args.seeds:
        o = empty_close(env, s)
        print(f"  seed {s}: 손끝 최저점 상판 위 {o['tip_mm']:+.1f} mm, 손가락-테이블 접촉 {o['table_contact']}, "
              f"TCP 오차 {o['tcp_err_mm']:.2f} mm, state[7] {o['grip_state']:.3f}")
    print("[2] 큐브를 집은 상태 (전문가, 닫기 대기 끝). 높이는 모두 상판 기준 mm")
    for s in args.seeds:
        o = cube_grasp(env, s)
        cz = o["contact_z_mm"]
        print(f"  seed {s}: TCP {o['tcp_mm']:.1f} | 패드 안쪽 면 {o['pad'][0]:.1f} ~ {o['pad'][1]:.1f} | 큐브 {o['cube'][0]:.1f} ~ {o['cube'][1]:.1f}"
              f" | 겹침 {o['overlap_mm']:.1f} mm | 접촉점 {len(cz)}개 z {min(cz):.1f} ~ {max(cz):.1f} | state[7] {o['grip_state']:.3f}"
              if cz else f"  seed {s}: 접촉 없음 {o}")


if __name__ == "__main__":
    main()
