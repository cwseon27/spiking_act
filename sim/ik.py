"""오른팔 7 DoF damped least squares IK (tcp_r site, 위치 + 자세).

- 실제 시뮬레이션 상태(qpos 전체: 처진 lift 등)를 **별도 MjData에 복사**해서 계산한다. 원본 상태는 건드리지 않는다.
- 자세 목표: 그리퍼가 수직 아래(link7 +z = world +z), 손가락이 닫히는 축(link7 y)이 수평면에서 yaw 방향.
- 여유 자유도(7 - 6 = 1)는 nullspace 자세 항으로 기준 자세 `q_ref` 쪽으로 끌어당겨 IK branch를 고정한다.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

ARM_JOINTS = tuple(f"arm_r_joint{i}" for i in range(1, 8))


def down_rot(yaw: float) -> np.ndarray:
    """그리퍼 수직 아래 + 닫힘 축 yaw 인 tcp/link7 회전행렬 (열 = 로컬 x, y, z 축의 world 표현)."""
    c, s = np.cos(yaw), np.sin(yaw)
    y = np.array([c, s, 0.0])
    z = np.array([0.0, 0.0, 1.0])
    return np.column_stack([np.cross(y, z), y, z])


def wrap_pi(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


def grasp_yaw(cube_yaw: float, yaw_ref: float) -> float:
    """큐브(90° 대칭) x 그리퍼(180° 대칭) -> cube_yaw + k*90° 중 yaw_ref에 가장 가까운 값."""
    k = np.round((yaw_ref - cube_yaw) / (np.pi / 2))
    return cube_yaw + k * np.pi / 2


@dataclass
class IKResult:
    q: np.ndarray
    ok: bool
    pos_err: float
    rot_err: float
    iters: int


class ArmIK:
    def __init__(self, model: mujoco.MjModel, q_ref: np.ndarray | None = None, site: str = "tcp_r",
                 damping: float = 1e-4, step: float = 0.5, nullspace_gain: float = 0.1,
                 pos_tol: float = 5e-4, rot_tol: float = 5e-3, max_iters: int = 300):
        self.m = model
        self.d = mujoco.MjData(model)
        self.site = model.site(site).id
        jids = [model.joint(n).id for n in ARM_JOINTS]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jids])
        self.lo = model.jnt_range[jids, 0].copy()
        self.hi = model.jnt_range[jids, 1].copy()
        self.q_ref = None if q_ref is None else np.asarray(q_ref, float)
        self.damping, self.step, self.k_null = damping, step, nullspace_gain
        self.pos_tol, self.rot_tol, self.max_iters = pos_tol, rot_tol, max_iters
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))

    def set_state(self, qpos: np.ndarray) -> None:
        """실제 시뮬레이션의 qpos 전체를 IK용 MjData에 복사."""
        self.d.qpos[:] = qpos

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def body_pos(self, q: np.ndarray, body: str) -> np.ndarray:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.m.body(body).id].copy()

    def solve(self, target_pos, yaw: float, q_init: np.ndarray, qpos_state: np.ndarray | None = None,
              q_ref: np.ndarray | None = None) -> IKResult:
        """qpos_state: 실제 시뮬레이션 qpos 전체(없으면 직전 set_state 값). q_init: 팔 7개 초기값."""
        if qpos_state is not None:
            self.set_state(qpos_state)
        q_ref = self.q_ref if q_ref is None else q_ref
        Rd = down_rot(yaw)
        target = np.asarray(target_pos, float)
        q = np.clip(np.asarray(q_init, float).copy(), self.lo, self.hi)
        m, d = self.m, self.d
        I7 = np.eye(7)
        for it in range(self.max_iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p = d.site_xpos[self.site]
            R = d.site_xmat[self.site].reshape(3, 3)
            ep = target - p
            eo = 0.5 * (np.cross(R[:, 0], Rd[:, 0]) + np.cross(R[:, 1], Rd[:, 1]) + np.cross(R[:, 2], Rd[:, 2]))
            pe, re = np.linalg.norm(ep), np.linalg.norm(eo)
            if pe < self.pos_tol and re < self.rot_tol:
                return IKResult(q, True, pe, re, it)
            mujoco.mj_jacSite(m, d, self._jp, self._jr, self.site)
            J = np.vstack([self._jp[:, self.dadr], self._jr[:, self.dadr]])
            Jpinv = J.T @ np.linalg.inv(J @ J.T + self.damping * np.eye(6))
            dq = Jpinv @ np.concatenate([ep, eo])
            if q_ref is not None:
                dq += (I7 - Jpinv @ J) @ (self.k_null * (q_ref - q))
            q = np.clip(q + self.step * dq, self.lo, self.hi)
        return IKResult(q, False, pe, re, self.max_iters)

    def follow_line(self, q_start, p0, p1, yaw0: float, yaw1: float, qpos_state: np.ndarray | None = None,
                    step_pos: float = 0.015, step_yaw: float = np.deg2rad(5), jump_tol: float = 0.25,
                    q_ref: np.ndarray | None = None) -> tuple[list[np.ndarray], bool]:
        """p0 -> p1 Cartesian 직선 + yaw 선형 보간을 warm start로 따라간다. (관절 경로, 성공 여부)
        한 스텝에서 관절이 jump_tol 이상 바뀌면 branch 전환으로 보고 실패 처리."""
        if qpos_state is not None:
            self.set_state(qpos_state)
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = int(max(np.ceil(np.linalg.norm(p1 - p0) / step_pos), np.ceil(abs(yaw1 - yaw0) / step_yaw), 1))
        q, path = np.asarray(q_start, float), []
        for i in range(1, n + 1):
            s = i / n
            r = self.solve(p0 + s * (p1 - p0), yaw0 + s * (yaw1 - yaw0), q, q_ref=q_ref)
            if not r.ok or np.abs(r.q - q).max() > jump_tol:
                return path, False
            q = r.q
            path.append(q)
        return path, True
