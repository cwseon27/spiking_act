"""Cartesian waypoint 스크립트 전문가 (Phase 1 초안: 카메라 시야/처짐 확인과 데모 영상용).

home -> 큐브 위(+pregrasp) -> 하강 -> 닫기(대기) -> 들어올리기 -> 목표 위 -> 하강 -> 열기(대기) -> 후퇴 -> home

- 각 구간은 Cartesian 직선 + yaw 선형 보간, 시간 profile은 smoothstep(시작/끝 속도 0), 최대 속도 제한.
- IK는 **직전 명령값**(q_cmd)에서 warm start 한다. 측정 qpos는 팔 관절에 쓰지 않는다 (action이 매끄럽도록).
  lift 등 팔 이외의 상태는 reset 직후의 실제 시뮬레이션 qpos를 쓴다 (gravcomp로 lift는 움직이지 않음).
- 기록되는 action은 측정값이 아니라 이 목표값이다.

Phase 2에서 할 일: waypoint 난수(높이/속도/대기), 접근 xy 노이즈, 파지 실패 대응, 성공률 측정.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.ik import ArmIK, grasp_yaw


@dataclass
class ExpertParams:
    v_max: float = 0.15          # m/s, 자유 이동
    v_approach: float = 0.08     # m/s, 하강/파지 접근
    lift_height: float = 0.10    # 들어올리는 높이 (파지 높이 기준)
    close_action: float = 1.0    # 닫기 명령 (큐브에 막혀 4 cm에서 멈추고, 힘 한계 ±3.5로 쥔다)
    close_wait: float = 1.2      # s. 4 cm 파지 각까지 약 1 s
    open_wait: float = 0.8       # s
    place_clearance: float = 0.002  # 내려놓을 때 파지 높이보다 이만큼 위에서 놓는다
    max_joint_step: float = 0.15    # rad/step. 넘으면 IK branch 전환으로 보고 실패


def make_ik(env) -> ArmIK:
    k = env.cfg["ik"]
    return ArmIK(env.model, q_ref=np.array(k["q_ref"]), damping=k["damping"], nullspace_gain=k["nullspace_gain"])


def _smoothstep(s: np.ndarray) -> np.ndarray:
    return s * s * (3 - 2 * s)


class ScriptedExpert:
    """reset(env) 직후 plan() -> 매 step act()로 action (8,)."""

    def __init__(self, env, params: ExpertParams | None = None):
        self.env = env
        self.p = params or ExpertParams()
        self.ik = make_ik(env)
        self.dt = 1.0 / env.cfg["control"]["control_hz"]
        self.actions: list[np.ndarray] = []
        self.phases: list[str] = []
        self.t = 0

    # ------------------------------------------------------------------ 계획
    def plan(self) -> bool:
        """현재 env 상태(reset 직후)에서 전체 action 열을 만든다. IK 실패 시 False."""
        env, p, cfg = self.env, self.p, self.env.cfg
        g = cfg["grasp"]
        top = env.table_top
        yaw_ref = np.deg2rad(cfg["ik"]["yaw_ref_deg"])
        self.ik.set_state(env.data.qpos.copy())     # lift 등 팔 이외는 실제 상태
        self.q_cmd = np.array(cfg["robot"]["home_q"], float)   # warm start = 직전 명령값
        self.grip = 0.0
        self.pos, _ = self.ik.fk(self.q_cmd)
        self.yaw = yaw_ref
        self.actions, self.phases, self.t = [], [], 0

        cube, tgt = env.cube_pos(), env.target_pos()
        gy = grasp_yaw(env.cube_yaw, yaw_ref)
        z_grasp = top + g["tcp_above_table"]
        z_pre = z_grasp + g["pregrasp_height"]
        z_lift = z_grasp + p.lift_height
        z_place = z_grasp + p.place_clearance
        home_p = self.pos.copy()
        steps = [
            ("approach", np.array([cube[0], cube[1], z_pre]), gy, p.v_max),
            ("descend", np.array([cube[0], cube[1], z_grasp]), gy, p.v_approach),
            ("close", p.close_action, p.close_wait),
            ("lift", np.array([cube[0], cube[1], z_lift]), gy, p.v_approach),
            ("transport", np.array([tgt[0], tgt[1], z_lift]), gy, p.v_max),
            ("lower", np.array([tgt[0], tgt[1], z_place]), gy, p.v_approach),
            ("open", 0.0, p.open_wait),
            ("retreat", np.array([tgt[0], tgt[1], z_pre]), gy, p.v_approach),
            ("home", home_p, yaw_ref, p.v_max),
        ]
        for st in steps:
            ok = self._wait(st[0], st[1], st[2]) if st[0] in ("close", "open") else self._move(*st)
            if not ok:
                return False
        return True

    def _emit(self, phase: str) -> None:
        self.actions.append(np.concatenate([self.q_cmd, [self.grip]]).astype(np.float32))
        self.phases.append(phase)

    def _wait(self, phase: str, grip: float, seconds: float) -> bool:
        self.grip = float(grip)
        for _ in range(max(1, int(round(seconds / self.dt)))):
            self._emit(phase)
        return True

    def _move(self, phase: str, goal: np.ndarray, yaw: float, v: float) -> bool:
        p0, y0 = self.pos.copy(), self.yaw
        dist = float(np.linalg.norm(goal - p0))
        # smoothstep 최고 속도 = 1.5 * 평균 속도 -> 평균 v/1.5
        n = max(2, int(np.ceil(dist / (v / 1.5) / self.dt)), int(np.ceil(abs(yaw - y0) / np.deg2rad(60) / self.dt * 1.5)))
        for s in _smoothstep(np.arange(1, n + 1) / n):
            r = self.ik.solve(p0 + s * (goal - p0), y0 + s * (yaw - y0), self.q_cmd)
            if not r.ok or np.abs(r.q - self.q_cmd).max() > self.p.max_joint_step:
                return False
            self.q_cmd = r.q
            self._emit(phase)
        self.pos, self.yaw = goal.copy(), yaw
        return True

    # ------------------------------------------------------------------ 실행
    def act(self, obs=None) -> np.ndarray:
        a = self.actions[min(self.t, len(self.actions) - 1)]
        self.t += 1
        return a

    @property
    def phase(self) -> str:
        return self.phases[min(max(self.t - 1, 0), len(self.phases) - 1)]

    def done(self) -> bool:
        return self.t >= len(self.actions)
