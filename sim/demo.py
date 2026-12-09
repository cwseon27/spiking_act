"""장면/카메라 확인과 데모 영상.

python -m sim.demo --save-images out/ [--seed 0]
    reset 직후와 pre-grasp 자세의 wrist/third 이미지 + 2x2 몽타주(out/demo_montage.png)
python -m sim.demo --video out/collect_demo.mp4 [--seed 0] [--episodes 1]
    스크립트 전문가 에피소드를 수집할 때 기록되는 두 카메라(wrist | third)를 나란히 20 fps 영상으로 저장

pre-grasp는 스크립트 전문가(sim/expert.py)의 approach 구간 끝까지 실행해서 만든다. IK는 직전 명령값에서
warm start 하고, lift 등 팔 이외의 상태는 실제 시뮬레이션 값을 쓴다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v3 as iio
import numpy as np

from sim.env import PickPlaceEnv
from sim.expert import ScriptedExpert


def run_until(env: PickPlaceEnv, ex: ScriptedExpert, phase: str, hold: int = 0):
    """phase 구간이 끝날 때까지 실행하고, 마지막 action을 hold step 더 유지."""
    obs = None
    while not ex.done():
        obs, _, _ = env.step(ex.act())
        if ex.phase == phase and (ex.done() or ex.phases[ex.t] != phase):
            break
    a = ex.actions[ex.t - 1]
    for _ in range(hold):
        obs, _, _ = env.step(a)
    return obs


def montage(imgs: list[np.ndarray]) -> np.ndarray:
    top = np.concatenate(imgs[:2], axis=1)
    bot = np.concatenate(imgs[2:], axis=1)
    return np.concatenate([top, bot], axis=0)


def _label(frame: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw

    im = Image.fromarray(frame)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 8 + 7 * len(text), 16], fill=(0, 0, 0))
    dr.text((4, 3), text, fill=(255, 255, 255))
    return np.asarray(im)


def save_images(out: Path, seed: int) -> None:
    env = PickPlaceEnv(render=True)
    obs = env.reset(seed)
    task = env.sample_task(seed)
    print(f"seed {seed}: cube xy {task['cube_xy'].round(3)} yaw {np.rad2deg(task['cube_yaw']):.1f}°, "
          f"target xy {task['target_xy'].round(3)}")
    imgs = [obs["images"]["wrist"], obs["images"]["third"]]
    for cam in ("wrist", "third"):
        iio.imwrite(out / f"reset_{cam}.png", obs["images"][cam])
    ex = ScriptedExpert(env, seed=seed)
    if not ex.plan():
        raise SystemExit("전문가 계획(IK) 실패")
    obs = run_until(env, ex, "approach", hold=20)
    for cam in ("wrist", "third"):
        iio.imwrite(out / f"pregrasp_{cam}.png", obs["images"][cam])
    imgs += [obs["images"]["wrist"], obs["images"]["third"]]
    iio.imwrite(out / "demo_montage.png", montage(imgs))
    q_cmd = ex.actions[ex.t - 1][:7].astype(float)
    p_cmd = ex.ik.fk(q_cmd)[0]
    err = env.tcp_pos() - p_cmd
    print(f"pre-grasp TCP 명령(FK) {p_cmd.round(4)}, 실제 {env.tcp_pos().round(4)}, 오차 {np.round(err * 1000, 2)} mm "
          f"(|{np.linalg.norm(err) * 1000:.2f}| mm)")
    print(f"pre-grasp 관절 오차 (실제 - 명령) {np.round(env.data.qpos[env.arm_qadr] - q_cmd, 5)} rad")
    print(f"lift 명령 {env.cfg['robot']['lift_cmd']:+.4f}, 실제 {env.data.qpos[env.lift_qadr]:+.5f}")
    print(f"저장: {out}/reset_wrist.png reset_third.png pregrasp_wrist.png pregrasp_third.png demo_montage.png")
    env.close()


def save_video(path: Path, seed: int, episodes: int, scale: int = 2) -> None:
    env = PickPlaceEnv(render=True)
    frames = []
    for ep in range(episodes):
        s = seed + ep
        obs = env.reset(s)
        ex = ScriptedExpert(env, seed=s)
        if not ex.plan():
            print(f"seed {s}: 전문가 계획 실패, 건너뜀")
            continue
        info = {"success": False}
        k, phase = 0, "reset"
        while True:
            row = np.concatenate([obs["images"]["wrist"], obs["images"]["third"]], axis=1)
            row = row.repeat(scale, axis=0).repeat(scale, axis=1)
            frames.append(_label(row, f"seed {s} | step {k:3d} | {phase} | success {info['success']}"))
            if ex.done() or k >= env.max_steps:
                break
            obs, done, info = env.step(ex.act())
            phase, k = ex.phase, k + 1
            if done:
                row = np.concatenate([obs["images"]["wrist"], obs["images"]["third"]], axis=1).repeat(scale, 0).repeat(scale, 1)
                frames += [_label(row, f"seed {s} | step {k:3d} | {phase} | success {info['success']}")] * 10
                break
        print(f"seed {s}: {k} step, success {info['success']}")
    fps = env.cfg["control"]["control_hz"]
    iio.imwrite(path, np.stack(frames), fps=fps, codec="libx264", macro_block_size=8)
    print(f"저장: {path} ({len(frames)} frames, {len(frames) / fps:.1f} s, {fps} fps, 왼쪽 wrist / 오른쪽 third)")
    env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-images", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    args = ap.parse_args()
    if args.video:
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        save_video(Path(args.video), args.seed, args.episodes)
    if args.save_images or not args.video:
        out = Path(args.save_images or "out/")
        out.mkdir(parents=True, exist_ok=True)
        save_images(out, args.seed)


if __name__ == "__main__":
    main()
