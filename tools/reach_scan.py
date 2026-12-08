"""오른팔 그리퍼가 수직 아래를 향한 자세로 닿을 수 있는 (x, y) 영역을 높이별로 훑는다.

기구학만 계산한다(충돌 미검사). 원본 scene_ffw_sg2.xml(freejoint 베이스) 기준이다.
사용: python tools/reach_scan.py third_party/robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sg2.xml
"""
import sys

import mujoco
import numpy as np

TCP_IN_LINK7 = np.array([0.0, 0.0, -0.19])  # 손가락 패드 중앙 근사값
LIFTS = [0.0, -0.15, -0.30]
HEIGHTS = [0.75, 0.85, 0.95, 1.05]
XS = np.arange(0.25, 0.71, 0.05)
YS = np.arange(-0.45, 0.11, 0.05)
SEEDS = [
    np.array([0.0, -0.3, 0.0, -1.6, 0.0, 0.0, 0.0]),
    np.array([-0.5, -0.2, 0.3, -1.9, 0.0, 0.6, 0.0]),
    np.array([0.3, -0.6, -0.3, -1.2, 0.2, -0.4, 0.0]),
]

m = mujoco.MjModel.from_xml_path(sys.argv[1])
d = mujoco.MjData(m)
arm = [f"arm_r_joint{i}" for i in range(1, 8)]
qadr = [m.jnt_qposadr[m.joint(n).id] for n in arm]
dadr = [m.jnt_dofadr[m.joint(n).id] for n in arm]
lo = np.array([m.jnt_range[m.joint(n).id][0] for n in arm])
hi = np.array([m.jnt_range[m.joint(n).id][1] for n in arm])
bid = m.body("arm_r_link7").id
lift_adr = m.jnt_qposadr[m.joint("lift_joint").id]


def ik(target, lift, q0, iters=300):
    mujoco.mj_resetData(m, d)  # 베이스는 XML의 기본 위치(z=0.15)
    d.qpos[lift_adr] = lift
    d.qpos[qadr] = q0
    for _ in range(iters):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        R = d.xmat[bid].reshape(3, 3)
        p = d.xpos[bid] + R @ TCP_IN_LINK7
        ep = target - p
        eo = np.cross(R[:, 2], np.array([0.0, 0.0, 1.0]))  # link7 z축 = world +z 이면 그리퍼가 아래를 향함
        if np.linalg.norm(ep) < 1e-3 and np.linalg.norm(eo) < 2e-2:
            return True
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jp, jr, p, bid)
        J = np.vstack([jp[:, dadr], jr[:, dadr]])
        e = np.concatenate([ep, eo])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
        d.qpos[qadr] = np.clip(d.qpos[qadr] + 0.5 * dq, lo, hi)
    return False


for lift in LIFTS:
    for z in HEIGHTS:
        rows = []
        for x in XS:
            rows.append("".join("#" if any(ik(np.array([x, y, z]), lift, s) for s in SEEDS) else "." for y in YS))
        n = sum(r.count("#") for r in rows)
        print(f"lift={lift:+.2f} tcp_z={z:.2f} reachable {n}/{len(XS) * len(YS)}  (열: y {YS[0]:+.2f} ~ {YS[-1]:+.2f})")
        for x, r in zip(XS, rows):
            print(f"   x={x:.2f} {r}")
