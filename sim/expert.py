"""Cartesian waypoint 스크립트 전문가 (Phase 2).

home -> 큐브 위(+pregrasp) -> 하강 -> 닫기(대기) -> 들어올리기 -> 목표 위 -> 하강 -> 열기(대기) -> 후퇴 -> home

- 각 구간은 Cartesian 직선 + yaw 선형 보간, 시간 profile은 smoothstep(시작/끝 속도 0).
  구간 길이는 Cartesian 최고 속도, yaw 최고 속도, 관절 최고 속도(qd_max) 중 가장 느린 것으로 정한다.
- IK는 **직전 명령값**(q_cmd)에서 warm start 한다. 측정 qpos는 팔 관절에 쓰지 않는다 (action이 매끄럽도록).
  lift 등 팔 이외의 상태는 reset 직후의 실제 시뮬레이션 qpos를 쓴다 (gravcomp로 lift는 움직이지 않음).
- 기록되는 action은 측정값이 아니라 이 목표값이다.
- 궤적 난수 (`sample_params`): 속도, waypoint 높이, 대기 시간, 내려놓는 높이, 접근 waypoint(큐브 위 / 목표 위) xy ±5 mm.
  최종 파지 위치와 놓는 위치에는 노이즈가 없다. 난수는 에피소드 seed에서 파생 (같은 seed -> 같은 궤적).
- 파지 허용 오차 실험용 `grasp_offset_xy` (world, m), `grasp_offset_yaw` (rad): 파지 위치/yaw를 일부러 어긋나게 한다.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from sim.ik import ArmIK, grasp_yaw

# 궤적 난수 스트림: 과제 샘플링(default_rng(seed))과 겹치지 않게 seed에 상수를 붙여 파생
EXPERT_RNG_TAG = 0x5E7


@dataclass
class ExpertParams:
    v_max: float = 0.20          # m/s, 자유 이동 최고 속도 (smoothstep 최고점)
    v_approach: float = 0.10     # m/s, 하강/들어올리기/내려놓기/후퇴 최고 속도
    yaw_rate: float = np.deg2rad(60)  # rad/s, yaw 최고 속도
    qd_max: float = 1.0          # rad/s, 관절 최고 속도. 넘으면 그 구간 시간을 늘려 다시 푼다 (손목 j5가 몰려 도는 것 방지)
    pregrasp_height: float = 0.10     # 큐브 위 접근 높이 (파지 높이 기준)
    lift_height: float = 0.10    # 들어올리는/운반 높이 (파지 높이 기준)
    retreat_height: float = 0.10
    close_action: float = 1.0    # 닫기 명령 (큐브에 막혀 4 cm에서 멈추고, 힘 한계 ±3.5로 쥔다)
    close_wait: float = 1.2      # s. 4 cm 파지 각까지 약 1 s
    open_wait: float = 0.8       # s
    place_clearance: float = 0.002  # 내려놓을 때 파지 높이보다 이만큼 위에서 놓는다
    approach_xy_noise: tuple = (0.0, 0.0, 0.0, 0.0)  # (큐브 위 dx, dy, 목표 위 dx, dy), m
    grasp_offset_xy: tuple = (0.0, 0.0)  # 파지 위치 오프셋 (m). 허용 오차 실험용, 기본 0
    grasp_offset_frame: str = "world"    # "world": (x, y) world / "gripper": (닫힘 수직 축 link7 x, 닫힘 축 link7 y)
    grasp_offset_yaw: float = 0.0        # 파지 yaw 오프셋 (rad). 허용 오차 실험용, 기본 0
    max_joint_step: float = 0.15    # rad/step. 넘으면 IK branch 전환으로 보고 실패
    joint_space_phases: tuple = ("approach", "home")  # 자유 공간 구간: 끝 자세만 IK(경로 추종으로 같은 branch), 명령은 관절 보간


# 난수 범위 (균일분포). 속도는 기본값에 곱하는 배율, 나머지는 절대값
PARAM_RANGES = {
    "v_scale": (0.9, 1.1),
    "pregrasp_height": (0.08, 0.12),
    "lift_height": (0.08, 0.12),
    "retreat_height": (0.08, 0.12),
    "close_wait": (1.0, 1.3),
    "open_wait": (0.6, 0.9),
    "place_clearance": (0.001, 0.004),
    "approach_xy_noise": (-0.005, 0.005),
}


def sample_params(seed: int, base: ExpertParams | None = None) -> ExpertParams:
    """에피소드 seed -> 궤적 난수가 들어간 ExpertParams (결정적)."""
    base = base or ExpertParams()
    rng = np.random.default_rng([int(seed), EXPERT_RNG_TAG])
    R = PARAM_RANGES
    vs = rng.uniform(*R["v_scale"])
    return replace(
        base,
        v_max=base.v_max * vs,
        v_approach=base.v_approach * vs,
        pregrasp_height=rng.uniform(*R["pregrasp_height"]),
        lift_height=rng.uniform(*R["lift_height"]),
        retreat_height=rng.uniform(*R["retreat_height"]),
        close_wait=rng.uniform(*R["close_wait"]),
        open_wait=rng.uniform(*R["open_wait"]),
        place_clearance=rng.uniform(*R["place_clearance"]),
        approach_xy_noise=tuple(rng.uniform(*R["approach_xy_noise"], size=4)),
    )


def make_ik(env) -> ArmIK:
    k = env.cfg["ik"]
    return ArmIK(env.model, q_ref=np.array(k["q_ref"]), damping=k["damping"], nullspace_gain=k["nullspace_gain"])


def _smoothstep(s: np.ndarray) -> np.ndarray:
    return s * s * (3 - 2 * s)


class ScriptedExpert:
    """reset(env) 직후 plan() -> 매 step act()로 action (8,).

    seed를 주면 `sample_params(seed, params)`로 궤적 난수를 넣는다. seed=None이면 params(기본값) 그대로 (난수 없음).
    """

    PHASES = ("approach", "descend", "close", "lift", "transport", "lower", "open", "retreat", "home")

    def __init__(self, env, params: ExpertParams | None = None, seed: int | None = None):
        self.env = env
        base = params or ExpertParams(pregrasp_height=env.cfg["grasp"]["pregrasp_height"])
        self.p = sample_params(seed, base) if seed is not None else base
        self.ik = make_ik(env)
        self.dt = 1.0 / env.cfg["control"]["control_hz"]
        self.actions: list[np.ndarray] = []
        self.phases: list[str] = []
        self.t = 0
        self.fail_reason = ""

    # ------------------------------------------------------------------ 계획
    def plan(self) -> bool:
        """현재 env 상태(reset 직후)에서 전체 action 열을 만든다. IK 실패 시 False (fail_reason에 구간)."""
        env, p, cfg = self.env, self.p, self.env.cfg
        g = cfg["grasp"]
        top = env.table_top
        yaw_ref = np.deg2rad(cfg["ik"]["yaw_ref_deg"])
        self.ik.set_state(env.data.qpos.copy())     # lift 등 팔 이외는 실제 상태
        self.q_cmd = np.array(cfg["robot"]["home_q"], float)   # warm start = 직전 명령값
        self.grip = 0.0
        self.pos, _ = self.ik.fk(self.q_cmd)
        self.yaw = yaw_ref
        self.actions, self.phases, self.t, self.fail_reason = [], [], 0, ""

        cube, tgt = env.cube_pos(), env.target_pos()
        gy0 = grasp_yaw(env.cube_yaw, yaw_ref)
        off = np.asarray(p.grasp_offset_xy, float)
        if p.grasp_offset_frame == "gripper":   # down_rot(gy0): link7 x = (sin, -cos), y(닫힘 축) = (cos, sin)
            c, s_ = np.cos(gy0), np.sin(gy0)
            off = off[0] * np.array([s_, -c]) + off[1] * np.array([c, s_])
        gxy = cube[:2] + off
        gy = gy0 + p.grasp_offset_yaw
        nz = np.asarray(p.approach_xy_noise)
        z_grasp = top + g["tcp_above_table"]
        z_pre = z_grasp + p.pregrasp_height
        z_lift = z_grasp + p.lift_height
        z_place = z_grasp + p.place_clearance
        home_p = self.pos.copy()
        steps = [
            ("approach", np.array([gxy[0] + nz[0], gxy[1] + nz[1], z_pre]), gy, p.v_max),
            ("descend", np.array([gxy[0], gxy[1], z_grasp]), gy, p.v_approach),
            ("close", p.close_action, p.close_wait),
            ("lift", np.array([gxy[0], gxy[1], z_lift]), gy, p.v_approach),
            ("transport", np.array([tgt[0] + nz[2], tgt[1] + nz[3], z_lift]), gy, p.v_max),
            ("lower", np.array([tgt[0], tgt[1], z_place]), gy, p.v_approach),
            ("open", 0.0, p.open_wait),
            ("retreat", np.array([tgt[0], tgt[1], z_grasp + p.retreat_height]), gy, p.v_approach),
            ("home", home_p, yaw_ref, p.v_max),
        ]
        for st in steps:
            if st[0] in ("close", "open"):
                ok = self._wait(st[0], st[1], st[2])
            elif st[0] in p.joint_space_phases:
                ok = self._move_joint(*st, q_goal=np.array(cfg["robot"]["home_q"], float) if st[0] == "home" else None)
            else:
                ok = self._move(*st)
            if not ok:
                self.fail_reason = st[0]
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

    def _solve_segment(self, p0, y0, goal, yaw, n):
        q, path = self.q_cmd, []
        for s in _smoothstep(np.arange(1, n + 1) / n):
            r = self.ik.solve(p0 + s * (goal - p0), y0 + s * (yaw - y0), q)
            if not r.ok or np.abs(r.q - q).max() > self.p.max_joint_step:
                return None
            q = r.q
            path.append(q)
        return path

    def _move(self, phase: str, goal: np.ndarray, yaw: float, v: float) -> bool:
        p0, y0 = self.pos.copy(), self.yaw
        dist = float(np.linalg.norm(goal - p0))
        # smoothstep 최고 속도 = 1.5 * 평균 속도 -> 최고 속도 v, yaw_rate가 되도록 구간 길이(step 수)를 정한다
        n = max(2, int(np.ceil(1.5 * dist / v / self.dt)), int(np.ceil(1.5 * abs(yaw - y0) / self.p.yaw_rate / self.dt)))
        lim = self.p.qd_max * self.dt
        for _ in range(6):   # 관절 속도 상한: 넘으면 비율 + 5% 만큼 늘려 다시 (peak가 정확히 비례하지 않으므로 여유)
            path = self._solve_segment(p0, y0, goal, yaw, n)
            if path is None:
                return False
            peak = np.abs(np.diff(np.vstack([self.q_cmd[None], path]), axis=0)).max()
            if peak <= lim:
                break
            n = int(np.ceil(n * peak / lim * 1.05))
        else:
            return False
        for q in path:
            self.q_cmd = q
            self._emit(phase)
        self.pos, self.yaw = goal.copy(), yaw
        return True

    def _move_joint(self, phase: str, goal: np.ndarray, yaw: float, v: float, q_goal: np.ndarray | None = None) -> bool:
        """끝 자세 q_goal(없으면 Cartesian 경로를 5 mm / 2° 간격으로 따라가 같은 branch의 끝 자세를 구함)까지
        관절 공간 smoothstep 보간. 길이는 Cartesian 최고 속도/yaw 속도/관절 최고 속도 중 가장 느린 것."""
        p0, y0 = self.pos.copy(), self.yaw
        dist = float(np.linalg.norm(goal - p0))
        if q_goal is None:
            m = int(max(np.ceil(dist / 0.005), np.ceil(abs(yaw - y0) / np.deg2rad(2)), 1))
            path = self._solve_segment(p0, y0, goal, yaw, m)
            if path is None:
                return False
            q_goal = path[-1]
        q0 = self.q_cmd.copy()
        dqm = float(np.abs(q_goal - q0).max())
        n = max(2, int(np.ceil(1.5 * dist / v / self.dt)), int(np.ceil(1.5 * abs(yaw - y0) / self.p.yaw_rate / self.dt)),
                int(np.ceil(1.5 * dqm / (self.p.qd_max * self.dt))))
        for s in _smoothstep(np.arange(1, n + 1) / n):
            self.q_cmd = q0 + s * (q_goal - q0)
            self._emit(phase)
        self.pos, self.yaw = goal.copy(), yaw
        return True

    # ------------------------------------------------------------------ 실행
    def act(self, obs=None) -> np.ndarray:
        """계획이 끝나면 마지막 action(home, 열림)을 유지."""
        a = self.actions[min(self.t, len(self.actions) - 1)]
        self.t += 1
        return a

    @property
    def phase(self) -> str:
        return self.phases[min(max(self.t - 1, 0), len(self.phases) - 1)]

    def done(self) -> bool:
        return self.t >= len(self.actions)
