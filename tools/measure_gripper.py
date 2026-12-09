"""오른 그리퍼 형상 측정 (link7 좌표계).

- 손가락 끝 마디(gripper_r_r2 / gripper_r_l2) 사이 안쪽 간격이 목표값(기본 4 cm)이 되는 gripper_r_joint1 값
- 그 상태에서 패드 안쪽 면의 중앙 = TCP 후보
- 열림 / 파지 / 완전 닫힘 상태의 손끝 최저점 (link7 -z 방향으로 얼마나 내려가는지)

사용: python tools/measure_gripper.py [--gap 0.04]
"""
import argparse

import mujoco
import numpy as np

from sim.config import load_task_config
from sim.scene_builder import build_model

FINGERS = ("gripper_r_r1", "gripper_r_r2", "gripper_r_l1", "gripper_r_l2")


def set_gripper(m, d, q):
    """equality(mimic)와 같은 관계로 4개 관절을 직접 설정: j2 = j3 = -q, j4 = +q."""
    for name, s in (("gripper_r_joint1", 1), ("gripper_r_joint2", -1), ("gripper_r_joint3", -1), ("gripper_r_joint4", 1)):
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = s * q
    mujoco.mj_kinematics(m, d)


def verts_in_link7(m, d, body):
    """body의 충돌 geom(mesh) 정점을 link7 좌표계로."""
    b7 = m.body("arm_r_link7").id
    R7, p7 = d.xmat[b7].reshape(3, 3), d.xpos[b7]
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != m.body(body).id or m.geom_contype[g] == 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
        out.append((w - p7) @ R7)
    return np.vstack(out)


def inner_gap(m, d):
    vr, vl = verts_in_link7(m, d, "gripper_r_r2"), verts_in_link7(m, d, "gripper_r_l2")
    return vr[:, 1].min() - vl[:, 1].max(), vr, vl  # r 손가락은 +y, l 손가락은 -y


def lowest_tip(m, d):
    return min(verts_in_link7(m, d, b)[:, 2].min() for b in FINGERS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap", type=float, default=0.04)
    args = ap.parse_args()
    m = build_model(load_task_config())
    d = mujoco.MjData(m)

    # 간격이 목표값이 되는 관절각 (이분법, 간격은 q에 대해 단조 감소)
    lo, hi = 0.0, 1.1
    for _ in range(60):
        mid = (lo + hi) / 2
        set_gripper(m, d, mid)
        if inner_gap(m, d)[0] > args.gap:
            lo = mid
        else:
            hi = mid
    q_grasp = (lo + hi) / 2

    for label, q in (("open", 0.0), ("grasp", q_grasp), ("closed", 1.1)):
        set_gripper(m, d, q)
        gap, vr, vl = inner_gap(m, d)
        print(f"{label:6s} q={q:.4f} rad (action {q / 1.1:.3f})  inner gap {gap * 100:.2f} cm  lowest tip z {lowest_tip(m, d):+.4f}")

    # 파지 상태 패드 안쪽 면: 안쪽 면에서 1.5 mm 이내 정점
    set_gripper(m, d, q_grasp)
    gap, vr, vl = inner_gap(m, d)
    fr = vr[vr[:, 1] < vr[:, 1].min() + 0.0015]
    fl = vl[vl[:, 1] > vl[:, 1].max() - 0.0015]
    face = np.vstack([fr, fl])
    zc = (face[:, 2].min() + face[:, 2].max()) / 2
    tcp = np.array([face[:, 0].mean(), (fr[:, 1].min() + fl[:, 1].max()) / 2, zc])
    print(f"grasp pad face z range [{face[:, 2].min():+.4f}, {face[:, 2].max():+.4f}]  x range [{face[:, 0].min():+.4f}, {face[:, 0].max():+.4f}]")
    print(f"TCP (grasp pad center, link7) = {np.round(tcp, 4).tolist()}")
    print(f"lowest tip below TCP at grasp: {tcp[2] - lowest_tip(m, d):.4f} m")
    set_gripper(m, d, 0.0)
    print(f"lowest tip below TCP when open: {tcp[2] - lowest_tip(m, d):.4f} m")
    set_gripper(m, d, 1.1)
    print(f"lowest tip below TCP fully closed: {tcp[2] - lowest_tip(m, d):.4f} m")


if __name__ == "__main__":
    main()
