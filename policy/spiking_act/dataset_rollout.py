"""Run trained policies in MuJoCo from initial conditions stored in episode HDF5s.

python -m policy.spiking_act.dataset_rollout --episodes 200 201 202 --device cuda

Only t=0 state/velocity and scene attributes restore the environment. The shared
eval.run_episode drives all subsequent steps from fresh camera observations and
policy.predict_chunk; recorded expert actions are never loaded. These dataset
demonstrations are separate from the official 100-seed evaluation.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import imageio.v2 as iio
import mujoco
import numpy as np
import torch

from eval import load_eval_config, run_episode, summarize
from policy.base import obs_to_batch
from policy.checkpoint import load_policy
from sim.demo import _label
from sim.env import CAMERAS, PickPlaceEnv


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def load_initial(path, episode, split):
    with h5py.File(path, "r") as f:
        initial = {k: f.attrs[k] for k in (
            "seed", "cube_pos", "cube_yaw", "target_pos", "interface_version",
            "menagerie_commit", "control_hz")}
        initial.update(qpos=f["observations/qpos"][0], qvel=f["observations/qvel"][0],
                       images={c: f[f"observations/images/{c}"][0] for c in CAMERAS})
    initial.update(path=str(path), sha256=sha256(path), episode=episode, split=split)
    return initial


class DatasetInitialEnv(PickPlaceEnv):
    """Restore recorded fields; use shared settled home for unrecorded joints.

The dataset contains eight robot coordinates, not a complete mjSTATE_INTEGRATION
snapshot. All other joints come from the same deterministic settled-home routine
used during collection. No task is sampled from the seed in this reset method.
"""

    def __init__(self, initials):
        super().__init__(render=True)
        self.initials = {int(s["seed"]): s for s in initials}
        if len(self.initials) != len(initials):
            raise ValueError("Dataset episode seeds must be unique")

    def reset(self, seed):
        s = self.initials[seed]
        assert str(s["interface_version"]) == str(self.cfg["interface_version"])
        assert s["menagerie_commit"] == self.cfg["model"]["menagerie_commit"]
        assert int(s["control_hz"]) == self.cfg["control"]["control_hz"]
        home_q, home_v = self.settled_robot_state()
        if np.max(np.abs(home_q[self.arm_qadr] - s["qpos"][:7])) > 1e-3:
            raise ValueError("Episode does not start at the shared settled home")
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = home_q, home_v
        d.qpos[self.arm_qadr] = s["qpos"][:7]
        d.qvel[self.arm_dadr] = s["qvel"][:7]
        d.qpos[self.grip_qadr] = float(s["qpos"][7]) * self.grip_max
        d.qvel[self.grip_dadr] = float(s["qvel"][7]) * self.grip_max
        self._place_cube(s["cube_pos"][:2], float(s["cube_yaw"]))
        d.qpos[self.cube_qadr:self.cube_qadr + 3] = s["cube_pos"]
        d.mocap_pos[self.target_mocap] = s["target_pos"]
        d.ctrl[:] = self.home_ctrl
        self.cube_yaw = float(s["cube_yaw"])
        self.step_count = self._hold = 0
        mujoco.mj_forward(m, d)
        obs = self.get_obs()
        np.testing.assert_array_equal(obs["state"], s["qpos"])
        np.testing.assert_array_equal(self.cube_pos(), s["cube_pos"])
        np.testing.assert_array_equal(self.target_pos(), s["target_pos"])
        velocity = np.r_[d.qvel[self.arm_dadr], d.qvel[self.grip_dadr] / self.grip_max].astype(np.float32)
        np.testing.assert_array_equal(velocity, s["qvel"])
        self.initial_check = {
            "recorded_qpos_max_abs_error": float(np.max(np.abs(obs["state"] - s["qpos"]))),
            "recorded_qvel_max_abs_error": float(np.max(np.abs(velocity - s["qvel"]))),
            "cube_position_max_abs_error": float(np.max(np.abs(self.cube_pos() - s["cube_pos"]))),
            "target_position_max_abs_error": float(np.max(np.abs(self.target_pos() - s["target_pos"]))),
            "image_difference": {c: {
                "max_abs_pixel": int(np.abs(obs["images"][c].astype(np.int16) - s["images"][c]).max()),
                "mean_abs_pixel": float(np.abs(obs["images"][c].astype(np.int16) - s["images"][c]).mean())
            } for c in CAMERAS},
        }
        self.actions, self.applied_actions = [], []
        self.states = [self.snapshot()]
        return obs

    def snapshot(self):
        return {"state": self.get_state(), "qpos_full": self.data.qpos.copy(),
                "qvel_full": self.data.qvel.copy(), "cube_pos": self.cube_pos(),
                "tcp_pos": self.tcp_pos(), "gripper_contact": self.cube_gripper_contact()}

    def step(self, action):
        if not np.isfinite(action).all():
            raise FloatingPointError("Policy returned a nonfinite action")
        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        result = super().step(action)
        self.applied_actions.append(np.r_[self.data.ctrl[self.arm_act],
                                         self.data.ctrl[self.grip_act] / self.grip_max])
        self.states.append(self.snapshot())
        return result

    def save_trace(self, path):
        np.savez_compressed(path, action=np.array(self.actions), applied_action=np.array(self.applied_actions),
                            target_pos=self.target_pos(),
                            **{k: np.array([s[k] for s in self.states]) for k in self.states[0]})


class VideoRecorder:
    """Streaming 20 Hz recording; overview is for viewing, never policy input."""

    def __init__(self, env, path, label):
        self.env, self.path, self.label = env, path, label
        self.renderer = mujoco.Renderer(env.model, height=480, width=640)
        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.camera)
        self.camera.lookat[:] = [.28, -.12, .95]
        self.camera.distance, self.camera.elevation, self.camera.azimuth = 1.8, -20, 135
        self.writer = iio.get_writer(path, fps=env.cfg["control"]["control_hz"], codec="libx264", quality=8)
        self.samples = []
        self.last = None

    def append(self, policy_frame):
        e = self.env
        self.renderer.update_scene(e.data, camera=self.camera)
        overview = self.renderer.render().copy()
        xy_mm = np.linalg.norm(e.cube_pos()[:2] - e.target_pos()[:2]) * 1000
        text = f"{self.label} | step {e.step_count} | xy {xy_mm:.1f} mm | success {e.is_success()}"
        overview = _label(overview, text)
        inputs = np.concatenate([_label(policy_frame[:, :320], "WRIST: policy input"),
                                 _label(policy_frame[:, 320:], "THIRD: policy input")], axis=0)
        frame = np.concatenate([overview, inputs], axis=1)
        self.writer.append_data(frame)
        self.last = frame
        if e.step_count == 0:
            iio.imwrite(self.path.with_name(self.path.stem + "_initial.png"), frame)
        if e.step_count % 40 == 0:
            self.samples.append(frame)

    def close(self):
        self.writer.close()
        self.renderer.close()
        if self.last is not None:
            self.samples.append(self.last)
            iio.imwrite(self.path.with_name(self.path.stem + "_final.png"), self.last)
            chosen = [self.samples[i] for i in np.linspace(0, len(self.samples) - 1, 6).round().astype(int)]
            small = [a[::2, ::2] for a in chosen]
            sheet = np.concatenate([np.concatenate(small[:3], axis=1), np.concatenate(small[3:], axis=1)], axis=0)
            iio.imwrite(self.path.with_name(self.path.stem + "_frames.png"), sheet)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, nargs="+", default=[200, 201, 202])
    ap.add_argument("--episodes-dir", type=Path, default=Path("data/episodes"))
    ap.add_argument("--cases", nargs="+", choices=["encoder", "encoder_backbone"], default=["encoder", "encoder_backbone"])
    ap.add_argument("--checkpoint-root", type=Path, default=Path("runs/b_t4"))
    ap.add_argument("--out", type=Path, default=Path("runs/dataset_rollout_1210"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if (args.out / "results.json").exists():
        ap.error("Results already exist; use a new --out directory")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    splits = json.loads(Path("data/splits.json").read_text())
    initials = [load_initial(args.episodes_dir / f"episode_{ep:06d}.hdf5", ep,
                             next((k for k, ids in splits.items() if ep in ids), "unknown")) for ep in args.episodes]
    ecfg = load_eval_config()
    env = DatasetInitialEnv(initials)
    report = dict(complete=False, official_evaluation=False, device=args.device, eval=ecfg,
                  initial_state_source="HDF5 recorded t=0 state/velocity and scene attributes; unrecorded joints use shared settled home",
                  controller="shared eval.run_episode; learned policy.predict_chunk on live MuJoCo observations",
                  source_sha256=sha256(__file__),
                  episodes=[{k: v for k, v in s.items() if k != "images"} for s in initials], models={})

    def write_report():
        (args.out / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=json_value))

    try:
        for case in args.cases:
            ckpt = args.checkpoint_root / case / "selected.pt"
            policy, ck = load_policy(ckpt, args.device)
            entry = report["models"][case] = dict(checkpoint=str(ckpt), checkpoint_sha256=sha256(ckpt),
                                                  checkpoint_step=ck["step"], episodes=[])
            del ck
            folder = args.out / case
            folder.mkdir(exist_ok=True)
            policy.predict_chunk(obs_to_batch(env.reset(int(initials[0]["seed"]))))
            for s in initials:
                prefix = folder / f"episode_{s['episode']:06d}"
                recorder = VideoRecorder(env, prefix.with_suffix(".mp4"), f"{case} | dataset ep {s['episode']}")
                try:
                    result = run_episode(env, policy, int(s["seed"]), ecfg, frames=recorder)
                finally:
                    recorder.close()
                env.save_trace(prefix.with_suffix(".npz"))
                result.update(episode=s["episode"], split=s["split"], initial_check=env.initial_check,
                              video=str(prefix.with_suffix(".mp4")), trace=str(prefix.with_suffix(".npz")))
                entry["episodes"].append(result)
                write_report()
                print(f"{case} episode {s['episode']}: success={result['success']} steps={result['steps']} "
                      f"forward={result['num_forward']} xy={result['final_xy_dist'] * 1000:.2f} mm", flush=True)
            entry["summary"] = summarize(entry["episodes"], ecfg)
            del policy
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
        report["complete"] = True
        write_report()
    finally:
        env.close()
    print(f"Completed: {args.out / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
