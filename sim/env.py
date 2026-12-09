"""PickPlaceEnv: SG2 오른팔 큐브 pick-and-place (CLAUDE.md 인터페이스 계약 1~3).

obs = {"state": float32 (8,), "images": {"wrist", "third": uint8 (240, 320, 3)}}
action = float32 (8,): 오른팔 관절 목표 7개(rad, 절대값) + 그리퍼 명령 [0, 1]
20 Hz (0.002 s x 25 substep), 최대 300 step.

reset(seed)는 로봇을 home 명령값으로 `settle_time` 동안 미리 정착시킨 상태(lift_link 아래 gravcomp라 명령 = 실제)에서
시작한다. 이 정착 상태는 env마다 한 번 계산해 캐시하므로 같은 seed는 같은 초기 상태를 준다.
"""
from __future__ import annotations

import mujoco
import numpy as np

from sim.config import load_task_config
from sim.ik import ARM_JOINTS
from sim.scene_builder import build_model

GRIPPER_ACT = "gripper_r_joint1"
GRIPPER_JOINT = "gripper_r_joint1"
GRIPPER_BODIES = ("arm_r_link7", "gripper_r_r1", "gripper_r_r2", "gripper_r_l1", "gripper_r_l2")
CAMERAS = ("wrist", "third")


class PickPlaceEnv:
    def __init__(self, cfg: dict | None = None, render: bool = True):
        self.cfg = cfg if cfg is not None else load_task_config()
        c = self.cfg
        self.model = build_model(c)
        self.data = mujoco.MjData(self.model)
        m = self.model
        ctl = c["control"]
        assert abs(m.opt.timestep - ctl["physics_timestep"]) < 1e-12, "모델 timestep과 config 불일치"
        self.substeps = int(ctl["substeps"])
        self.max_steps = int(ctl["max_steps"])
        self.render_enabled = render

        # 인덱스
        arm_j = [m.joint(n).id for n in ARM_JOINTS]
        self.arm_qadr = np.array([m.jnt_qposadr[j] for j in arm_j])
        self.arm_dadr = np.array([m.jnt_dofadr[j] for j in arm_j])
        self.arm_act = np.array([m.actuator(n).id for n in ARM_JOINTS])
        self.arm_lo = m.actuator_ctrlrange[self.arm_act, 0].copy()
        self.arm_hi = m.actuator_ctrlrange[self.arm_act, 1].copy()
        self.grip_act = m.actuator(GRIPPER_ACT).id
        gj = m.joint(GRIPPER_JOINT).id
        self.grip_qadr, self.grip_dadr = m.jnt_qposadr[gj], m.jnt_dofadr[gj]
        self.grip_max = float(c["robot"]["gripper_ctrl_max"])
        self.lift_act = m.actuator("lift_joint").id
        self.lift_qadr = m.jnt_qposadr[m.joint("lift_joint").id]
        cj = m.joint("cube_joint").id
        self.cube_qadr, self.cube_dadr = m.jnt_qposadr[cj], m.jnt_dofadr[cj]
        self.cube_body = m.body("cube").id
        self.cube_geom = m.geom("cube").id
        self.target_mocap = m.body_mocapid[m.body("target").id]
        self.tcp_site = m.site("tcp_r").id
        grip_bodies = {m.body(b).id for b in GRIPPER_BODIES}
        self.grip_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in grip_bodies}
        self.cube_half = float(c["cube"]["size"]) / 2
        self.table_top = float(c["table"]["top_z"])

        self.home_ctrl = self._home_ctrl()
        self._settled: tuple[np.ndarray, np.ndarray] | None = None
        self._renderer: mujoco.Renderer | None = None
        self.step_count = 0
        self._hold = 0
        self.cube_yaw = 0.0

    # ------------------------------------------------------------------ 설정
    def _home_ctrl(self) -> np.ndarray:
        m, r = self.model, self.cfg["robot"]
        ctrl = np.zeros(m.nu)
        for name, v in r["fixed_ctrl"].items():
            ctrl[m.actuator(name).id] = v
        ctrl[self.lift_act] = r["lift_cmd"]
        ctrl[self.arm_act] = r["home_q"]
        ctrl[self.grip_act] = 0.0
        return ctrl

    def _joint_targets_to_qpos(self, ctrl: np.ndarray) -> None:
        """position 액추에이터가 붙은 관절의 qpos를 ctrl 값으로 (정착 시작점)."""
        m, d = self.model, self.data
        for a in range(m.nu):
            if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_biasprm[a, 1] != 0:
                d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]] = ctrl[a]

    def settled_robot_state(self) -> tuple[np.ndarray, np.ndarray]:
        """home 명령값으로 settle_time 동안 시뮬레이션한 qpos/qvel (큐브 제외 부분만 의미 있음). 캐시."""
        if self._settled is None:
            m, d = self.model, self.data
            mujoco.mj_resetData(m, d)
            self._joint_targets_to_qpos(self.home_ctrl)
            self._place_cube(np.array([0.6, 0.2]), 0.0)  # 정착 중에는 팔과 먼 곳
            d.ctrl[:] = self.home_ctrl
            mujoco.mj_forward(m, d)
            n = int(round(self.cfg["robot"]["settle_time"] / m.opt.timestep))
            for _ in range(n):
                mujoco.mj_step(m, d)
            self._settled = (d.qpos.copy(), d.qvel.copy())
        return self._settled

    def _place_cube(self, xy: np.ndarray, yaw: float) -> None:
        d = self.data
        d.qpos[self.cube_qadr: self.cube_qadr + 3] = [xy[0], xy[1], self.table_top + self.cube_half]
        d.qpos[self.cube_qadr + 3: self.cube_qadr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qvel[self.cube_dadr: self.cube_dadr + 6] = 0

    # ------------------------------------------------------------------ API
    def sample_task(self, seed: int) -> dict:
        """seed -> 큐브 xy/yaw, 목표 xy. (env 상태를 바꾸지 않는다)"""
        rng = np.random.default_rng(seed)
        cc, tc = self.cfg["cube"], self.cfg["target"]
        cube_xy = np.array([rng.uniform(*cc["x_range"]), rng.uniform(*cc["y_range"])])
        yaw = np.deg2rad(rng.uniform(*cc["yaw_range_deg"]))
        for _ in range(1000):
            tgt = np.array([rng.uniform(*tc["x_range"]), rng.uniform(*tc["y_range"])])
            if np.linalg.norm(tgt - cube_xy) >= tc["min_dist_from_cube"]:
                break
        else:
            raise RuntimeError("목표 위치 샘플링 실패")
        return {"cube_xy": cube_xy, "cube_yaw": float(yaw), "target_xy": tgt}

    def reset(self, seed: int) -> dict:
        m, d = self.model, self.data
        qpos, qvel = self.settled_robot_state()
        task = self.sample_task(seed)
        mujoco.mj_resetData(m, d)
        d.qpos[:] = qpos
        d.qvel[:] = qvel
        self._place_cube(task["cube_xy"], task["cube_yaw"])
        d.mocap_pos[self.target_mocap] = [task["target_xy"][0], task["target_xy"][1], self.table_top]
        d.ctrl[:] = self.home_ctrl
        mujoco.mj_forward(m, d)
        self.cube_yaw = task["cube_yaw"]
        self.step_count = 0
        self._hold = 0
        return self.get_obs()

    def step(self, action: np.ndarray):
        a = np.asarray(action, dtype=np.float64).reshape(8)
        d = self.data
        d.ctrl[self.arm_act] = np.clip(a[:7], self.arm_lo, self.arm_hi)
        d.ctrl[self.grip_act] = self.grip_max * np.clip(a[7], 0.0, 1.0)
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, d)
        self.step_count += 1
        self._hold = self._hold + 1 if self._success_now() else 0
        success = self.is_success()
        done = (success and self.cfg["control"]["terminate_on_success"]) or self.step_count >= self.max_steps
        info = {"success": success, "cube_pos": self.cube_pos(), "target_pos": self.target_pos(), "step": self.step_count}
        return self.get_obs(), done, info

    def is_success(self) -> bool:
        return self._hold >= int(self.cfg["success"]["hold_steps"])

    # ------------------------------------------------------------------ 관측
    def get_state(self) -> np.ndarray:
        d = self.data
        s = np.empty(8, dtype=np.float32)
        s[:7] = d.qpos[self.arm_qadr]
        s[7] = d.qpos[self.grip_qadr] / self.grip_max
        return s

    def get_obs(self) -> dict:
        obs = {"state": self.get_state()}
        if self.render_enabled:
            obs["images"] = {cam: self.render(cam) for cam in CAMERAS}
        return obs

    def render(self, camera: str) -> np.ndarray:
        if self._renderer is None:
            cc = self.cfg["cameras"]
            self._renderer = mujoco.Renderer(self.model, height=cc["height"], width=cc["width"])
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------------ 보조
    def cube_pos(self) -> np.ndarray:
        return self.data.xpos[self.cube_body].copy()

    def target_pos(self) -> np.ndarray:
        return self.data.mocap_pos[self.target_mocap].copy()

    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp_site].copy()

    def cube_gripper_contact(self) -> bool:
        d = self.data
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if (g1 == self.cube_geom and g2 in self.grip_geoms) or (g2 == self.cube_geom and g1 in self.grip_geoms):
                return True
        return False

    def _success_now(self) -> bool:
        s = self.cfg["success"]
        cp, tp = self.cube_pos(), self.target_pos()
        if np.linalg.norm(cp[:2] - tp[:2]) >= s["xy_tol"]:
            return False
        if abs(cp[2] - (self.table_top + self.cube_half)) > s["z_tol"]:
            return False
        if self.get_state()[7] > s["gripper_open_max"]:
            return False
        return not self.cube_gripper_contact()
