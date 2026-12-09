"""원본 SG2 XML을 MjSpec으로 불러와 pick-and-place 장면으로 가공한다. 원본 파일은 수정하지 않는다.

가공 내용
- `floating_base` freejoint 삭제, `base_link`를 바닥(z = robot.base_z)에 고정
- 바퀴 geom 충돌 끔 (베이스가 고정이므로 바닥 접촉이 의미 없고, 바닥에 수 mm 파묻힌다)
- `robot.gravcomp_root`(lift_link) 아래 body 전체(arm_base_link, head, 양팔, 양 그리퍼)에 gravcomp = 1
  (position 액추에이터 처짐 제거: lift 25~29 mm, 오른팔 TCP 23~29 mm -> tools/actuator_sag.py)
- 테이블(상판 + 다리), 큐브(freejoint), 목표 패치(mocap, 충돌 없음)
- `arm_r_link7`의 TCP site `tcp_r`, 카메라 `wrist`(link7 부착), `third`(world 고정)
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from sim.config import REPO_ROOT

WHEEL_BODIES = ("left_wheel_drive", "right_wheel_drive", "rear_wheel_drive")


def _look_quat(forward: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """카메라가 `forward` 방향을 보도록 하는 quat (MuJoCo 카메라: -z가 시선, +y가 위)."""
    f = np.asarray(forward, float)
    f = f / np.linalg.norm(f)
    z = -f
    x = np.cross(np.asarray(up_hint, float), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).ravel())
    return q


def build_spec(cfg: dict) -> mujoco.MjSpec:
    mcfg = cfg["model"]
    scene_xml = REPO_ROOT / mcfg["menagerie_dir"] / mcfg["scene_xml"]
    spec = mujoco.MjSpec.from_file(str(scene_xml))
    spec.modelname = "ffw_sg2_pick_place"

    # --- 베이스 고정 ---
    spec.delete(spec.joint("floating_base"))
    base = spec.body("base_link")
    base.pos = [0.0, 0.0, float(cfg["robot"]["base_z"])]
    for bname in WHEEL_BODIES:
        for g in spec.body(bname).geoms:
            g.contype = 0
            g.conaffinity = 0

    # --- 모델 수준 중력 보상 ---
    gc = float(cfg["robot"].get("gravcomp", 1.0))
    for b in spec.body(cfg["robot"]["gravcomp_root"]).find_all(mujoco.mjtObj.mjOBJ_BODY):
        b.gravcomp = gc

    # --- 렌더링 버퍼 ---
    cams = cfg["cameras"]
    spec.visual.global_.offwidth = max(640, int(cams["width"]))
    spec.visual.global_.offheight = max(480, int(cams["height"]))

    # --- 테이블 ---
    t = cfg["table"]
    top_z, th = float(t["top_z"]), float(t["thickness"])
    (x0, x1), (y0, y1) = t["x_range"], t["y_range"]
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    table = spec.worldbody.add_body(name="table", pos=[cx, cy, 0.0])
    table.add_geom(
        name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[hx, hy, th / 2], pos=[0, 0, top_z - th / 2], rgba=[0.55, 0.42, 0.30, 1.0],
        friction=t.get("friction", [1.0, 0.005, 0.0001]),
    )
    leg_h = (top_z - th) / 2
    for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        table.add_geom(
            name=f"table_leg{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, leg_h],
            pos=[sx * (hx - 0.04), sy * (hy - 0.04), leg_h], rgba=[0.35, 0.27, 0.20, 1.0],
            contype=0, conaffinity=0,
        )

    # --- 큐브 ---
    c = cfg["cube"]
    half = float(c["size"]) / 2
    cube = spec.worldbody.add_body(name="cube", pos=[0.42, -0.22, top_z + half])
    cube.add_freejoint(name="cube_joint")
    cube.add_geom(
        name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half] * 3, mass=float(c["mass"]),
        rgba=[0.85, 0.08, 0.08, 1.0], friction=c["friction"], condim=int(c["condim"]),
    )

    # --- 목표 패치 (mocap, 충돌 없음) ---
    g = cfg["target"]
    target = spec.worldbody.add_body(name="target", pos=[0.42, -0.30, top_z], mocap=True)
    target.add_geom(
        name="target", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[float(g["radius"]), 0.0005],
        pos=[0, 0, 0.0006], rgba=[0.10, 0.75, 0.20, 1.0], contype=0, conaffinity=0,
    )

    # --- TCP site ---
    link7 = spec.body("arm_r_link7")
    link7.add_site(name="tcp_r", pos=cfg["robot"]["tcp_in_link7"], size=[0.006, 0.006, 0.006],
                   rgba=[1, 1, 0, 0.6], group=4)

    # --- 카메라 ---
    w = cams["wrist"]
    link7.add_camera(
        name="wrist", pos=w["pos"], quat=_look_quat(np.array(w["lookat"]) - np.array(w["pos"]), w["up"]),
        fovy=float(w["fovy"]), resolution=[cams["width"], cams["height"]],
    )
    tc = cams["third"]
    spec.worldbody.add_camera(
        name="third", pos=tc["pos"], quat=_look_quat(np.array(tc["lookat"]) - np.array(tc["pos"]), [0, 0, 1]),
        fovy=float(tc["fovy"]), resolution=[cams["width"], cams["height"]],
    )
    return spec


def build_model(cfg: dict) -> mujoco.MjModel:
    return build_spec(cfg).compile()


def save_xml(cfg: dict, path: str | Path) -> None:
    """디버그용: 가공된 장면을 XML로 저장 (메시 경로는 원본 asset 디렉터리를 가리킨다)."""
    Path(path).write_text(build_spec(cfg).to_xml())
