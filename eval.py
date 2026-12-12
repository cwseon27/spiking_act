"""정책 평가 (PLAN.md Phase 5, CLAUDE.md 계약 6). 정책 종류와 무관하게 같은 시드, 같은 실행 방식.

python eval.py --policy act --ckpt runs/act/best.pt [--episodes 100] [--save-video 3] [--dump-obs 64] [--out DIR]   # 공식
python eval.py --policy act --ckpt runs/act/step_010000.pt --seed-set dev                                # 체크포인트 선택용
python eval.py --policy act --config configs/act.yaml --episodes 2      # 체크포인트 없이: 학습 안 된 정책 (동작 확인용)
python eval.py --policy act --ckpt ... --seeds 0                        # 지정 시드 (비공식. 예: 과적합 확인용 학습 시드)

- 시드 (configs/eval.yaml의 seeds_file = configs/eval_seeds.json)
    --seed-set official (기본): "seeds" (100000~) 앞에서 --episodes개 (기본 official_episodes = 100). 최종 보고에만 쓴다.
    --seed-set dev            : "dev_seeds" (200000~200099) 100개. 체크포인트 선택, 설정 결정용.
- 영역 (분석용): 파지 yaw = sim.ik.grasp_yaw(큐브 yaw, ik.yaw_ref_deg)가 기준 yaw에서 hard_region_deg(35°) 이상 떨어진
  시드 = "hard" (손목 재배치가 큰 영역), 나머지 = "easy". 에피소드별 grasp_yaw_offset_deg / region, summary의 region_* 에 기록.
- 실행: exec_horizon개 실행 후 재추론 (기본 20), temporal ensembling 꺼짐. 에피소드 시작마다 policy.reset().
- 실패 유형 (FailureTracker, 큐브 궤적과 그리퍼 명령으로만 판정. 정책 종류와 무관)
    grasp    파지 실패: 큐브가 한 번도 들리지 않음 (그리퍼와 접촉한 채 바닥이 상판 + 3 cm 위로 올라간 적 없음)
    drop     운반 중 낙하: 마지막으로 큐브를 놓친 순간 그리퍼 명령이 닫힘 (미끄러져 빠짐)
    place    놓은 위치 오차: 그리퍼를 열어 놓았는데 큐브가 목표에서 3 cm 이상 (또는 테이블 위에 바로 놓이지 않음)
    timeout  시간 초과: 300 step 끝에 아직 쥐고 있거나, 목표 3 cm 안에 놓였지만 성공 판정(10 step 유지)이 나지 않음
- 출력 (--out, 기본 <ckpt 폴더>/eval_<ckpt 이름>/, dev면 eval_<ckpt 이름>_dev/)
    results.json   summary (성공률 3 cm 공식 / 1.5 cm 참고, forward 횟수, 최종 xy 거리), 에피소드별 기록, 설정 전체
    video_*.mp4    --save-video N: 앞의 N개 에피소드 (wrist | third, 20 fps)
                   --save-success N: 처음 성공한 N개, --save-fail-per-type N: 실패 유형마다 처음 N개
    obs_dump.pt    --dump-obs N: predict_chunk에 실제로 들어간 obs batch N개 (에피소드 순서대로, 팀원 에너지 측정 입력)
                   {"qpos" (N, 8) float32, "images" (N, 2, 3, 240, 320) uint8, "seed" (N,), "step" (N,), ...}
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from policy.base import Policy, obs_to_batch  # noqa: E402
from policy.checkpoint import interface_version, load_policy  # noqa: E402
from policy.common import resolve_path  # noqa: E402
from policy.registry import build_policy  # noqa: E402
from sim.env import PickPlaceEnv  # noqa: E402

EVAL_CFG = "configs/eval.yaml"


def load_eval_config(path: str | Path = EVAL_CFG) -> dict:
    return yaml.safe_load(resolve_path(path).read_text())


SEED_SETS = {"official": "seeds", "dev": "dev_seeds"}


def eval_seeds(ecfg: dict, n: int | None = None, seed_set: str = "official") -> list[int]:
    """official: 공식 시드 앞 n개 (기본 official_episodes). dev: dev 시드 앞 n개 (기본 전부)."""
    seeds = json.loads(resolve_path(ecfg["seeds_file"]).read_text())[SEED_SETS[seed_set]]
    if n is None:
        n = int(ecfg.get("official_episodes", len(seeds))) if seed_set == "official" else len(seeds)
    if n > len(seeds):
        raise ValueError(f"--episodes {n} > {seed_set} 시드 {len(seeds)}개")
    return seeds[:n]


class ObsDump:
    """predict_chunk 입력을 앞에서부터 n개 모은다."""

    def __init__(self, n: int):
        self.n, self.qpos, self.images, self.seed, self.step = n, [], [], [], []

    def add(self, batch: dict, seed: int, step: int) -> None:
        if len(self.qpos) < self.n:
            self.qpos.append(batch["qpos"][0].clone())
            self.images.append(batch["images"][0].clone())
            self.seed.append(seed)
            self.step.append(step)

    def save(self, path: Path, meta: dict) -> None:
        torch.save({"qpos": torch.stack(self.qpos), "images": torch.stack(self.images),
                    "seed": torch.tensor(self.seed), "step": torch.tensor(self.step), **meta}, path)


LIFT_MIN = 0.03        # 큐브 바닥이 상판보다 이만큼 위 + 그리퍼 접촉 = 들림 (tools/expert_eval.py와 같은 기준)
RELEASE_STEPS = 3      # 들린 뒤 접촉이 이만큼 연속으로 없으면 놓친(놓은) 것으로 본다
FAILURE_TYPES = ("grasp", "drop", "place", "timeout")


class FailureTracker:
    """매 step 큐브 높이, 그리퍼 접촉, 그리퍼 명령을 보고 실패 유형을 정한다 (분석용, 정책 입력에 쓰지 않음)."""

    def __init__(self, env: PickPlaceEnv):
        self.env = env
        self.lifted, self.max_lift, self.held, self.no_contact = False, 0.0, False, 0
        self.cmd_hist: list[float] = []
        self.releases: list[dict] = []    # 들린 뒤 접촉을 잃은 순간들

    def update(self, step: int, action: np.ndarray) -> None:
        env = self.env
        cp, tp = env.cube_pos(), env.target_pos()
        h = float(cp[2] - env.table_top - env.cube_half)
        c = env.cube_gripper_contact()
        self.cmd_hist.append(float(action[7]))
        self.max_lift = max(self.max_lift, h)
        if c and h > LIFT_MIN:
            self.lifted = self.held = True
        if self.held:
            self.no_contact = 0 if c else self.no_contact + 1
            if self.no_contact >= RELEASE_STEPS:
                k = step - RELEASE_STEPS + 1           # 접촉을 처음 잃은 step
                cmd = float(np.mean(self.cmd_hist[max(0, k - RELEASE_STEPS):k]))
                self.releases.append({"step": k, "gripper_cmd": cmd, "closed": cmd >= 0.5,
                                      "xy_to_target": float(np.linalg.norm(cp[:2] - tp[:2]))})
                self.held, self.no_contact = False, 0

    def classify(self, success: bool) -> dict:
        env = self.env
        cp, tp = env.cube_pos(), env.target_pos()
        xy = float(np.linalg.norm(cp[:2] - tp[:2]))
        z_err = float(cp[2] - env.table_top - env.cube_half)
        s = env.cfg["success"]
        on_target = xy < s["xy_tol"] and abs(z_err) <= s["z_tol"]
        if success:
            ftype = None
        elif not self.lifted:
            ftype = "grasp"
        elif self.held:                                   # 끝날 때까지 쥐고 있음 (놓지 못함)
            ftype = "timeout"
        elif self.releases[-1]["closed"]:
            ftype = "drop"
        elif on_target:
            ftype = "timeout"
        else:
            ftype = "place"
        return {"failure_type": ftype, "lifted": self.lifted, "max_lift": self.max_lift, "held_at_end": self.held,
                "num_releases": len(self.releases), "last_release": self.releases[-1] if self.releases else None,
                "final_cube_z_err": z_err, "final_gripper_state": float(env.get_state()[7]),
                "final_contact": bool(env.cube_gripper_contact())}


def grasp_yaw_offset_deg(env: PickPlaceEnv, seed: int) -> float:
    """seed의 파지 yaw(전문가와 같은 sim.ik.grasp_yaw)가 기준 yaw에서 떨어진 각도 (0 ~ 45°). 정책 입력에 쓰지 않는다."""
    from sim.ik import grasp_yaw

    ref = np.deg2rad(float(env.cfg["ik"]["yaw_ref_deg"]))
    gy = grasp_yaw(env.sample_task(seed)["cube_yaw"], ref)
    return float(abs(np.rad2deg(gy - ref)))


def region_of(offset_deg: float, ecfg: dict) -> str:
    return "hard" if offset_deg >= float(ecfg.get("hard_region_deg", 35.0)) else "easy"


def _frame(obs: dict, text: str) -> np.ndarray:
    from sim.demo import _label

    return _label(np.concatenate([obs["images"]["wrist"], obs["images"]["third"]], axis=1), text)


def run_episode(env: PickPlaceEnv, policy: Policy, seed: int, ecfg: dict, frames: list | None = None,
                dump: ObsDump | None = None) -> dict:
    """한 에피소드. frames가 리스트면 매 step 영상 프레임을 붙인다."""
    K = policy.chunk_size
    te = bool(ecfg.get("temporal_ensembling", False))
    H = 1 if te else int(ecfg["exec_horizon"])
    if not 1 <= H <= K:
        raise ValueError(f"exec_horizon {H}는 1 ~ chunk_size {K}")
    policy.reset()
    obs = env.reset(seed)
    tracker = FailureTracker(env)
    n_fwd, fwd_time, queue, history = 0, 0.0, [], []
    dev = policy.device
    info, done, step = {"success": False}, False, 0
    if frames is not None:
        frames.append(_frame(obs, f"seed {seed} step 0"))
    while not done:
        if not queue:
            batch = obs_to_batch(obs)
            if dump is not None:
                dump.add(batch, seed, step)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            chunk = policy.predict_chunk(batch)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            fwd_time += time.perf_counter() - t0
            n_fwd += 1
            chunk = chunk[0].float().cpu().numpy()
            if te:
                history.append((step, chunk))
                history = [(s, c) for s, c in history if step - s < K]
                acts = np.stack([c[step - s] for s, c in history])          # 오래된 것부터
                w = np.exp(-float(ecfg["temporal_ensembling_k"]) * np.arange(len(acts)))
                queue = [(w[:, None] * acts).sum(0) / w.sum()]
            else:
                queue = list(chunk[:H])
        a = np.asarray(queue.pop(0), np.float32)
        obs, done, info = env.step(a)
        step += 1
        tracker.update(step, a)
        if frames is not None:
            frames.append(_frame(obs, f"seed {seed} step {step} fwd {n_fwd}"))
    xy = float(np.linalg.norm(info["cube_pos"][:2] - info["target_pos"][:2]))
    success = bool(info["success"])
    off = grasp_yaw_offset_deg(env, seed)
    return {"seed": int(seed), "success": success, "success_ref": success and xy <= float(ecfg["success_ref_tol"]),
            "grasp_yaw_offset_deg": off, "region": region_of(off, ecfg),
            "steps": int(step), "num_forward": int(n_fwd), "final_xy_dist": xy,
            "forward_ms_mean": 1000.0 * fwd_time / max(n_fwd, 1), **tracker.classify(success)}


def summarize(eps: list[dict], ecfg: dict) -> dict:
    n = len(eps)
    f = lambda k: [e[k] for e in eps]  # noqa: E731
    return {"episodes": n,
            "success_rate": sum(f("success")) / n,
            "success_rate_ref_1p5cm": sum(f("success_ref")) / n,
            "num_success": sum(f("success")), "num_success_ref_1p5cm": sum(f("success_ref")),
            "num_forward_mean": float(np.mean(f("num_forward"))), "num_forward_total": int(sum(f("num_forward"))),
            "steps_mean": float(np.mean(f("steps"))),
            "final_xy_dist_mean": float(np.mean(f("final_xy_dist"))),
            "final_xy_dist_median": float(np.median(f("final_xy_dist"))),
            "forward_ms_mean": float(np.mean(f("forward_ms_mean"))),
            "failure_counts": {t: sum(e.get("failure_type") == t for e in eps) for t in FAILURE_TYPES},
            **region_summary(eps),
            "success_ref_tol": float(ecfg["success_ref_tol"])}


def region_summary(eps: list[dict]) -> dict:
    """영역(hard / easy)별 에피소드 수, 3 cm / 1.5 cm 성공률."""
    out = {}
    for reg in ("hard", "easy"):
        sub = [e for e in eps if e.get("region") == reg]
        out[f"region_{reg}"] = {"episodes": len(sub),
                                "success_rate": sum(e["success"] for e in sub) / len(sub) if sub else None,
                                "success_rate_ref_1p5cm": sum(e["success_ref"] for e in sub) / len(sub) if sub else None}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="registry의 정책 이름 (체크포인트 config와 같아야 함)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--config", default=None, help="--ckpt가 없을 때 학습 안 된 정책을 만들 config")
    ap.add_argument("--episodes", type=int, default=None, help="시드 집합 앞에서 N개 (기본: official 100, dev 100)")
    ap.add_argument("--seed-set", choices=list(SEED_SETS), default="official",
                    help="official: 공식 시드 (최종 보고용), dev: 체크포인트 선택용 시드")
    ap.add_argument("--seeds", default=None, help="쉼표로 구분한 시드 (비공식 평가). 지정하면 --episodes, --seed-set 무시")
    ap.add_argument("--eval-config", default=EVAL_CFG)
    ap.add_argument("--save-video", type=int, default=0, help="앞의 N개 에피소드 영상")
    ap.add_argument("--save-success", type=int, default=0, help="처음 성공한 N개 에피소드 영상")
    ap.add_argument("--save-fail-per-type", type=int, default=0, help="실패 유형(grasp/drop/place/timeout)마다 처음 N개 영상")
    ap.add_argument("--dump-obs", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ecfg = load_eval_config(args.eval_config)
    if args.ckpt:
        policy, ck = load_policy(args.ckpt, args.device)
        cfg, ckpt_step = ck["config"], ck.get("step")
        sfx = "_dev" if args.seed_set == "dev" and args.seeds is None else ""
        out = Path(args.out or Path(args.ckpt).parent / f"eval_{Path(args.ckpt).stem}{sfx}")
    elif args.config:
        cfg = yaml.safe_load(Path(args.config).read_text())
        torch.manual_seed(int(cfg.get("seed", 0)))
        policy, ckpt_step = build_policy(cfg).to(args.device).eval(), None
        out = Path(args.out or f"runs/eval_untrained_{args.policy}")
    else:
        ap.error("--ckpt 또는 --config가 필요하다")
    if cfg["policy"]["name"] != args.policy:
        ap.error(f"--policy {args.policy} != config policy.name {cfg['policy']['name']}")
    out.mkdir(parents=True, exist_ok=True)

    seed_set = args.seed_set if args.seeds is None else "custom"
    official = seed_set == "official"
    seeds = eval_seeds(ecfg, args.episodes, seed_set) if args.seeds is None else [int(s) for s in args.seeds.split(",")]
    env = PickPlaceEnv(render=True)
    policy.predict_chunk(obs_to_batch(env.reset(seeds[0])))   # 워밍업 (CUDA 초기화 시간이 forward 시간에 섞이지 않게)
    dump = ObsDump(args.dump_obs) if args.dump_obs > 0 else None
    eps, n_succ_vid, n_fail_vid = [], 0, {t: 0 for t in FAILURE_TYPES}
    for i, seed in enumerate(seeds):
        want = (i < args.save_video or n_succ_vid < args.save_success
                or any(n < args.save_fail_per_type for n in n_fail_vid.values()))
        frames = [] if want else None
        r = run_episode(env, policy, seed, ecfg, frames, dump)
        eps.append(r)
        ft = r["failure_type"]
        print(f"[{i + 1}/{len(seeds)}] seed {seed}: {'성공' if r['success'] else '실패 (' + ft + ')'} steps {r['steps']} "
              f"forward {r['num_forward']} xy {r['final_xy_dist'] * 100:.2f} cm ({r['forward_ms_mean']:.1f} ms/forward)")
        save = frames is not None and (i < args.save_video
                                       or (r["success"] and n_succ_vid < args.save_success)
                                       or (ft is not None and n_fail_vid[ft] < args.save_fail_per_type))
        if r["success"] and save and n_succ_vid < args.save_success:
            n_succ_vid += 1
        if ft is not None and save and n_fail_vid[ft] < args.save_fail_per_type:
            n_fail_vid[ft] += 1
        if save:
            import imageio.v3 as iio

            tag = "success" if r["success"] else f"fail_{ft}"
            iio.imwrite(out / f"video_seed{seed}_{tag}.mp4", np.stack(frames),
                        fps=int(env.cfg["control"]["control_hz"]), codec="libx264")
    env.close()

    summary = summarize(eps, ecfg)
    res = {"policy": args.policy, "ckpt": args.ckpt, "ckpt_step": ckpt_step, "interface_version": interface_version(),
           "official_seeds": official, "seed_set": seed_set, "seeds": seeds, "eval": ecfg, "device": args.device,
           "summary": summary, "episodes": eps, "config": cfg}
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    if dump is not None:
        if len(dump.qpos) < dump.n:
            print(f"경고: forward가 {len(dump.qpos)}번뿐이라 obs {len(dump.qpos)}개만 저장")
        dump.save(out / "obs_dump.pt", {"policy": args.policy, "ckpt": args.ckpt, "interface_version": interface_version(),
                                        "note": "eval.py --dump-obs: predict_chunk 입력 (obs_to_batch 형식, B=1씩 쌓음)"})
    print(f"성공률 {summary['success_rate'] * 100:.1f}% (3 cm), {summary['success_rate_ref_1p5cm'] * 100:.1f}% (1.5 cm), "
          f"에피소드당 forward {summary['num_forward_mean']:.1f}회, 실패 {summary['failure_counts']} -> {out / 'results.json'}")


if __name__ == "__main__":
    main()
