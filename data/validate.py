"""에피소드 HDF5 검증 (Phase 3).

python -m data.validate data/episodes [--out out/] [--thumbs 24]

검사 (하나라도 어기면 exit 1)
  - 필수 dataset/attrs 존재, 모양/dtype (스키마: data/collect.py docstring, PLAN.md Phase 3)
  - 모든 dataset 길이 T가 같고 attrs.num_steps와 일치, T <= max_steps
  - NaN/Inf 없음
  - action: 팔 7개가 ctrlrange 안, 그리퍼 [0, 1] / qpos 그리퍼 [0, 1.0x]
  - qpos[0]이 home 정착 상태, attrs.success, interface_version / menagerie_commit / control_hz가 config와 일치
  - /extras/phase 값이 전문가 구간 이름, /extras/cube_pos[0] == attrs.cube_pos
요약/그림 (out/)
  - validate_distributions.png: 큐브 초기 xy, 큐브 yaw, 목표 xy, 에피소드 길이 분포
  - validate_thumbs.png: 무작위 (에피소드, step) 프레임 썸네일 (wrist | third)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CAMS = ("wrist", "third")


def check_episode(path: Path, cfg: dict, lo: np.ndarray, hi: np.ndarray, home_q: np.ndarray) -> tuple[list[str], dict]:
    import h5py

    from sim.expert import ScriptedExpert

    errs = []
    with h5py.File(path, "r") as f:
        need = ["observations/qpos", "observations/qvel", "observations/images/wrist", "observations/images/third",
                "action", "extras/phase", "extras/cube_pos"]
        for k in need:
            if k not in f:
                errs.append(f"없음: {k}")
        for k in ("seed", "success", "num_steps", "cube_pos", "cube_yaw", "target_pos", "control_hz",
                  "interface_version", "menagerie_commit"):
            if k not in f.attrs:
                errs.append(f"attr 없음: {k}")
        if errs:
            return errs, {}
        a = f.attrs
        T = int(a["num_steps"])
        spec = {"observations/qpos": ((T, 8), np.float32), "observations/qvel": ((T, 8), np.float32),
                "observations/images/wrist": ((T, 240, 320, 3), np.uint8),
                "observations/images/third": ((T, 240, 320, 3), np.uint8),
                "action": ((T, 8), np.float32), "extras/cube_pos": ((T, 3), np.float32)}
        for k, (shape, dt) in spec.items():
            ds = f[k]
            if ds.shape != shape or ds.dtype != dt:
                errs.append(f"{k}: {ds.shape} {ds.dtype} != {shape} {np.dtype(dt)}")
        if f["extras/phase"].shape != (T,):
            errs.append(f"extras/phase 모양 {f['extras/phase'].shape}")
        if not 1 <= T <= cfg["control"]["max_steps"]:
            errs.append(f"T {T} 범위 밖")
        qpos, qvel, act = f["observations/qpos"][:], f["observations/qvel"][:], f["action"][:]
        cube = f["extras/cube_pos"][:]
        for name, x in (("qpos", qpos), ("qvel", qvel), ("action", act), ("cube_pos", cube)):
            if not np.isfinite(x).all():
                errs.append(f"{name}에 NaN/Inf")
        if (act[:, :7] < lo - 1e-6).any() or (act[:, :7] > hi + 1e-6).any():
            errs.append("action 팔 관절이 ctrlrange 밖")
        if (act[:, 7] < 0).any() or (act[:, 7] > 1).any():
            errs.append("action 그리퍼가 [0, 1] 밖")
        if (qpos[:, 7] < -0.01).any() or (qpos[:, 7] > 1.05).any():
            errs.append(f"qpos 그리퍼 범위 [{qpos[:, 7].min():.3f}, {qpos[:, 7].max():.3f}]")
        if np.abs(qpos[0, :7] - home_q).max() > 1e-3:
            errs.append(f"qpos[0]이 home이 아님 (최대 차 {np.abs(qpos[0, :7] - home_q).max():.4f})")
        if not bool(a["success"]):
            errs.append("success attr False")
        if str(a["interface_version"]) != str(cfg["interface_version"]):
            errs.append(f"interface_version {a['interface_version']} != {cfg['interface_version']}")
        if a["menagerie_commit"] != cfg["model"]["menagerie_commit"]:
            errs.append("menagerie_commit 불일치")
        if int(a["control_hz"]) != cfg["control"]["control_hz"]:
            errs.append("control_hz 불일치")
        phases = {p.decode() for p in f["extras/phase"][:]}
        if not phases <= set(ScriptedExpert.PHASES):
            errs.append(f"알 수 없는 phase {phases - set(ScriptedExpert.PHASES)}")
        if np.abs(cube[0] - a["cube_pos"]).max() > 1e-5:
            errs.append("extras/cube_pos[0] != attrs.cube_pos")
        summ = {"seed": int(a["seed"]), "T": T, "cube_xy": np.array(a["cube_pos"][:2]), "cube_yaw": float(a["cube_yaw"]),
                "target_xy": np.array(a["target_pos"][:2]), "final_xy_err": float(a.get("final_xy_err", np.nan)),
                "bytes": path.stat().st_size}
    return errs, summ


def plot_distributions(summ: list[dict], cfg: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cx = np.array([s["cube_xy"] for s in summ])
    tx = np.array([s["target_xy"] for s in summ])
    yaw = np.rad2deg([s["cube_yaw"] for s in summ])
    T = np.array([s["T"] for s in summ])
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
    (x0, x1), (y0, y1) = cfg["cube"]["x_range"], cfg["cube"]["y_range"]
    for a, pts, title, col in ((ax[0], cx, "cube initial xy", "tab:red"), (ax[2], tx, "target xy", "tab:green")):
        a.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "k--", lw=0.8, label="sampling region")
        a.scatter(pts[:, 0], pts[:, 1], s=10, c=col, alpha=0.7)
        a.set_title(f"{title} (n={len(pts)})")
        a.set_xlabel("x (m)")
        a.set_ylabel("y (m)")
        a.set_aspect("equal")
        a.legend(loc="upper right", fontsize=7)
    ax[1].hist(yaw, bins=18, range=(-45, 45), color="tab:red", alpha=0.7)
    ax[1].set_title("cube initial yaw (deg)")
    ax[3].hist(T, bins=20, color="tab:blue", alpha=0.7)
    ax[3].set_title(f"episode length T (min {T.min()}, median {int(np.median(T))}, max {T.max()})")
    ax[3].set_xlabel("steps")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def thumb_sheet(files: list[Path], n: int, rng: np.random.Generator, path: Path, cols: int = 4) -> list[tuple[int, int]]:
    import h5py
    import imageio.v3 as iio
    from PIL import Image, ImageDraw

    tiles, picks = [], []
    for _ in range(n):
        fp = files[rng.integers(len(files))]
        with h5py.File(fp, "r") as f:
            T = int(f.attrs["num_steps"])
            t = int(rng.integers(T))
            ph = f["extras/phase"][t].decode()
            row = np.concatenate([f[f"observations/images/{c}"][t] for c in CAMS], axis=1)[::2, ::2]
            seed = int(f.attrs["seed"])
        im = Image.fromarray(np.ascontiguousarray(row))
        ImageDraw.Draw(im).rectangle([0, 0, 150, 11], fill=(0, 0, 0))
        ImageDraw.Draw(im).text((2, 0), f"ep {seed} t {t} {ph}", fill=(255, 255, 255))
        tiles.append(np.asarray(im))
        picks.append((seed, t))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + cols], axis=1) for i in range(0, len(tiles), cols)]
    iio.imwrite(path, np.concatenate(rows, axis=0))
    return picks


def validate(ep_dir: Path, out: Path, n_thumbs: int = 24, seed: int = 0) -> bool:
    from sim.env import PickPlaceEnv

    env = PickPlaceEnv(render=False)
    cfg = env.cfg
    files = sorted(ep_dir.glob("episode_*.hdf5"))
    if not files:
        print(f"{ep_dir}: 에피소드 없음")
        return False
    home_q = env.settled_robot_state()[0][env.arm_qadr]
    bad, summ = {}, []
    for fp in files:
        errs, s = check_episode(fp, cfg, env.arm_lo, env.arm_hi, home_q)
        if errs:
            bad[fp.name] = errs
        if s:
            summ.append(s)
    T = np.array([s["T"] for s in summ])
    size = sum(s["bytes"] for s in summ)
    seeds = [s["seed"] for s in summ]
    print(f"{ep_dir}: 에피소드 {len(files)}개 (seed {min(seeds)}~{max(seeds)}), 오류 {len(bad)}개")
    for k, v in list(bad.items())[:10]:
        print(f"  {k}: {v}")
    print(f"길이 T: 최소 {T.min()}, 중앙 {int(np.median(T))}, 최대 {T.max()}, 평균 {T.mean():.1f}, 합계 {T.sum()} step")
    cx = np.array([s["cube_xy"] for s in summ])
    tx = np.array([s["target_xy"] for s in summ])
    yaw = np.rad2deg([s["cube_yaw"] for s in summ])
    print(f"큐브 x [{cx[:, 0].min():.3f}, {cx[:, 0].max():.3f}] y [{cx[:, 1].min():.3f}, {cx[:, 1].max():.3f}], "
          f"yaw [{yaw.min():.1f}, {yaw.max():.1f}]°, 목표 x [{tx[:, 0].min():.3f}, {tx[:, 0].max():.3f}] "
          f"y [{tx[:, 1].min():.3f}, {tx[:, 1].max():.3f}]")
    fe = np.array([s["final_xy_err"] for s in summ]) * 1000
    print(f"최종 큐브-목표 xy 거리: 중앙 {np.median(fe):.1f} mm, 최대 {fe.max():.1f} mm")
    print(f"용량: 합계 {size / 1e9:.2f} GB, 에피소드당 평균 {size / len(files) / 1e6:.1f} MB")
    out.mkdir(parents=True, exist_ok=True)
    plot_distributions(summ, cfg, out / "validate_distributions.png")
    thumb_sheet(files, n_thumbs, np.random.default_rng(seed), out / "validate_thumbs.png")
    print(f"저장: {out / 'validate_distributions.png'}, {out / 'validate_thumbs.png'}")
    ok = not bad
    print("validate 통과" if ok else "validate 실패")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="?", default="data/episodes")
    ap.add_argument("--out", default="out/")
    ap.add_argument("--thumbs", type=int, default=24)
    args = ap.parse_args()
    raise SystemExit(0 if validate(Path(args.episodes), Path(args.out), args.thumbs) else 1)


if __name__ == "__main__":
    main()
