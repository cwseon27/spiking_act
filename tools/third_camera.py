"""third 카메라 시야 검사/탐색.

조건 (Phase 1 수정 요청)
  (a) reset 직후 큐브 폭 >= 15 px  (렌더 이미지의 빨간 픽셀 bbox 가로 폭, 영역 전체에서 최소)
  (b) 큐브/목표 생성 영역 전체가 화면 안 (영역 꼭짓점 + 큐브 반 변/목표 반지름 여유, 큐브 윗면 높이 포함)
  (c) 스크립트 전문가 home -> grasp -> place -> home 동안 그리퍼(손가락 4개 + link7의 그리퍼 하우징 부분,
      link7 z <= -0.07)의 mesh 정점이 전부 화면 안 (가장자리 여유 MARGIN_PX)
로봇 상체는 안 보여도 된다.

사용: python tools/third_camera.py                 # configs/task.yaml 값 검사 (+ out/third_check.png)
     python tools/third_camera.py --search        # 후보 탐색 (투영 계산), 상위 후보 출력
"""
from __future__ import annotations

import argparse
import itertools

import imageio.v3 as iio
import mujoco
import numpy as np

from sim.config import load_task_config
from sim.env import PickPlaceEnv
from sim.expert import ScriptedExpert

W, H = 320, 240
MARGIN_PX = 4
CUBE_PX_REQ = 15
GRIP_BODIES = ("gripper_r_r1", "gripper_r_r2", "gripper_r_l1", "gripper_r_l2")


def red_bbox_width(img):
    r, g, b = (img[..., i].astype(int) for i in range(3))
    mask = (r > 120) & (r > 2.5 * g) & (r > 2.5 * b)
    cols = np.where(mask.any(axis=0))[0]
    return 0 if cols.size == 0 else int(cols.max() - cols.min() + 1)


def gripper_points(env) -> np.ndarray:
    """그리퍼 mesh 정점 (world). link7은 그리퍼 하우징 부분(link7 z <= -0.07)만."""
    m, d = env.model, env.data
    b7 = m.body("arm_r_link7").id
    ids = {m.body(b).id for b in GRIP_BODIES} | {b7}
    R7, p7 = d.xmat[b7].reshape(3, 3), d.xpos[b7]
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in ids or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 2:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
        if m.geom_bodyid[g] == b7:
            w = w[((w - p7) @ R7)[:, 2] <= -0.07]
        out.append(w[::4])
    return np.vstack(out)


def episode_points(env, seeds) -> np.ndarray:
    pts = []
    for s in seeds:
        env.reset(s)
        ex = ScriptedExpert(env, seed=s)  # 궤적 난수 포함
        assert ex.plan(), s
        k = 0
        while not ex.done():
            env.step(ex.act())
            if k % 3 == 0:
                pts.append(gripper_points(env))
            k += 1
    return np.vstack(pts)


def region_points(cfg) -> np.ndarray:
    top, h = cfg["table"]["top_z"], cfg["cube"]["size"] / 2
    pts = []
    for key, pad in (("cube", h * np.sqrt(2)), ("target", cfg["target"]["radius"])):
        (x0, x1), (y0, y1) = cfg[key]["x_range"], cfg[key]["y_range"]
        for x, y in itertools.product((x0 - pad, x1 + pad), (y0 - pad, y1 + pad)):
            pts += [[x, y, top], [x, y, top + 2 * h]]
    return np.array(pts)


def cam_frame(pos, lookat):
    f = np.asarray(lookat, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return x, y, f


def project(pts, pos, lookat, fovy):
    x, y, f = cam_frame(pos, lookat)
    rel = pts - np.asarray(pos, float)
    zc = rel @ f
    fl = (H / 2) / np.tan(np.deg2rad(fovy) / 2)
    u = W / 2 + fl * (rel @ x) / zc
    v = H / 2 - fl * (rel @ y) / zc
    return u, v, zc


def in_frame(pts, pos, lookat, fovy, margin=MARGIN_PX):
    u, v, zc = project(pts, pos, lookat, fovy)
    return bool((zc > 0).all() and (u >= margin).all() and (u <= W - margin).all() and (v >= margin).all() and (v <= H - margin).all())


def min_cube_px(cfg, pos, lookat, fovy):
    """큐브 영역 격자 x yaw에서 투영된 큐브 가로 폭(px)의 최솟값."""
    top, h = cfg["table"]["top_z"], cfg["cube"]["size"] / 2
    c = np.array(list(itertools.product((-h, h), (-h, h), (-h, h))))
    best = np.inf
    for x, y, yaw in itertools.product(np.linspace(*cfg["cube"]["x_range"], 4), np.linspace(*cfg["cube"]["y_range"], 4),
                                       np.deg2rad([-45, -22.5, 0, 22.5, 45])):
        R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        u, _, _ = project(c @ R.T + [x, y, top + h], pos, lookat, fovy)
        best = min(best, u.max() - u.min())
    return best


def search(cfg, pts):
    """작업 영역 중심 기준 방위각/고각/거리, fovy를 훑어 (b)(c)를 만족하면서 최소 큐브 폭이 큰 후보."""
    allp = np.vstack([pts, region_points(cfg)])
    center = (allp.min(0) + allp.max(0)) / 2
    res = []
    for az, el, fovy in itertools.product(range(-80, 81, 10), range(25, 76, 5), (40, 45, 50, 55, 60)):
        a, e = np.deg2rad(az), np.deg2rad(el)
        dirv = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        for dist in np.arange(0.35, 1.6, 0.025):
            pos = center + dist * dirv
            if in_frame(allp, pos, center, fovy):
                res.append((min_cube_px(cfg, pos, center, fovy), az, el, fovy, dist, pos.round(3).tolist(), center.round(3).tolist()))
                break  # 이 방향/fovy에서 가장 가까운 거리 = 가장 큰 큐브
    res.sort(key=lambda r: -r[0])
    return res


def check(cfg, seeds_pts, seeds_px, save=None):
    tc = cfg["cameras"]["third"]
    env = PickPlaceEnv(cfg, render=True)
    pts = episode_points(env, seeds_pts)
    ok_grip = in_frame(pts, tc["pos"], tc["lookat"], tc["fovy"])
    ok_reg = in_frame(region_points(cfg), tc["pos"], tc["lookat"], tc["fovy"])
    u, v, _ = project(np.vstack([pts, region_points(cfg)]), tc["pos"], tc["lookat"], tc["fovy"])
    widths = []
    for s in seeds_px:
        widths.append(red_bbox_width(env.reset(s)["images"]["third"]))
    # 영역 꼭짓점 x yaw 0/45도 (가장 먼 곳 포함)
    corner_w = []
    (x0, x1), (y0, y1) = cfg["cube"]["x_range"], cfg["cube"]["y_range"]
    for x, y, yaw in itertools.product((x0, x1), (y0, y1), (0.0, np.pi / 4)):
        env.reset(0)
        env._place_cube(np.array([x, y]), yaw)
        mujoco.mj_forward(env.model, env.data)
        corner_w.append(red_bbox_width(env.render("third")))
    print(f"third pos {tc['pos']} lookat {tc['lookat']} fovy {tc['fovy']}")
    print(f"  (a) reset 큐브 폭: seed {len(seeds_px)}개 최소 {min(widths)} px (평균 {np.mean(widths):.1f}), "
          f"영역 꼭짓점 x yaw 0/45 최소 {min(corner_w)} px  (기준 >= {CUBE_PX_REQ})")
    print(f"  (b) 생성 영역 화면 안: {ok_reg}")
    print(f"  (c) 그리퍼 화면 안 (seed {len(seeds_pts)}개 전체 에피소드, 정점 {len(pts)}개, 여유 {MARGIN_PX} px): {ok_grip}"
          f"  | 투영 범위 u {u.min():.0f}~{u.max():.0f}, v {v.min():.0f}~{v.max():.0f}")
    if save:
        imgs = []
        for s in seeds_pts[:4]:
            env.reset(s)
            ex = ScriptedExpert(env, seed=s)
            ex.plan()
            row = [env.render("third")]
            while not ex.done():
                env.step(ex.act())
                if ex.phase in ("close", "open") and ex.phases[ex.t - 2] != ex.phase:
                    row.append(env.render("third"))
            imgs.append(np.concatenate(row[:3], axis=1))
        iio.imwrite(save, np.concatenate(imgs, axis=0))
        print(f"  저장 {save} (행: seed, 열: reset / 닫기 시작 / 열기 시작)")
    env.close()
    return min(widths + corner_w) >= CUBE_PX_REQ and ok_reg and ok_grip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--save", default="out/third_check.png")
    args = ap.parse_args()
    cfg = load_task_config()
    if args.search:
        env = PickPlaceEnv(cfg, render=False)
        pts = episode_points(env, range(20))
        for r in search(cfg, pts)[:15]:
            print(f"cube {r[0]:5.1f} px  az {r[1]:4d} el {r[2]:3d} fovy {r[3]} dist {r[4]:.3f}  pos {r[5]} lookat {r[6]}")
        return
    ok = check(cfg, seeds_pts=list(range(20)), seeds_px=list(range(50)), save=args.save)
    print("통과" if ok else "실패")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
