"""테이블 높이 x lift 명령값 x 기준 yaw 스캔 (충돌 포함). Phase 1에서 장면 수치를 정하는 근거.

각 (table_top, lift_cmd)에 대해
  1. 가공 장면에서 로봇을 정착시켜 **실제** lift 값을 얻는다 (IK는 이 실제 상태에서 계산).
  2. 기준 yaw 후보마다 작업 영역 중앙 pre-grasp에서 "팔꿈치가 아래로 향한" 해를 무작위 재시작으로 찾아 기준 자세 q_ref로 둔다.
  3. home(TCP = home_xy, 상판 + home_dz)을 q_ref nullspace IK로 푼다.
  4. 큐브 격자(x, y) x 큐브 yaw마다 파지 yaw = 큐브 yaw와 동치(90°) 중 기준 yaw에 가장 가까운 값.
     home -> pre-grasp -> grasp 경로를 Cartesian 보간하며 warm start IK (nullspace q_ref)로 따라간다.
  5. pre-grasp(그리퍼 열림), grasp(그리퍼 4 cm 파지 각)에서 오른팔/그리퍼와 테이블/로봇 몸체의 충돌(1 mm 이상 침투) 검사.

선택 기준 (우선순위): ① 충돌 없는 해 비율 ② home에서 연속(관절 점프 없음) 비율
  ③ 관절 한계 여유 >= 0.3 rad (전 관절, 다음으로 j5, j7) ④ 팔꿈치가 어깨보다 아래 (최악 사례, 2 cm 단위).
비슷하면 낮은 테이블(0.72) 쪽.

사용: python tools/scene_scan.py [--workers 16] [--out out/scene_scan.json]
     python tools/scene_scan.py --rank-only out/scene_scan.json   # 저장된 결과로 선택만 다시
     python tools/scene_scan.py --check-config   # configs/task.yaml 값(테이블, lift, 영역, yaw_ref, q_ref, home_q,
                                                 # 파지/pre-grasp 높이) 그대로 80개 경우 재평가

스캔 당시(2026-12-09)에는 gravcomp가 없어 lift 명령 -0.15가 실제 -0.1711로 처졌다. 지금 장면은 gravcomp가 있어
명령 = 실제이므로, 스캔 결과를 재현하려면 --lifts에 실제값(-0.1711 등)을 넣는다.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

TABLES = [0.70, 0.72, 0.74, 0.76, 0.78]
LIFTS = [0.0, -0.05, -0.10, -0.15]
YAW_REFS = np.deg2rad(np.arange(-90, 90, 15))
CUBE_YAWS = np.deg2rad([-45, -22.5, 0, 22.5, 45])
NX, NY = 4, 4
HOME_XY = (0.36, -0.22)
HOME_DZ = 0.22          # home TCP 높이 = 상판 + HOME_DZ
GRASP_DZ = 0.0285       # (스캔 당시 값) grasp TCP 높이 = 상판 + 손끝 최저점(완전 닫힘 2.35 cm) + 5 mm. 현재 config는 0.0335
PRE_DZ = 0.10           # pre-grasp = grasp + 10 cm
GRASP_Q = 0.7645        # 안쪽 간격 4 cm (tools/measure_gripper.py)
STEP_POS, STEP_YAW = 0.015, np.deg2rad(5)
JUMP_TOL = 0.25         # 경로 한 스텝의 관절 변화 상한 (rad). 넘으면 branch 전환으로 본다
MARGIN_REQ = 0.30
N_RESTART, K_REF = 400, 20   # 기준 자세 후보: 무작위 재시작 수, 작업 영역 전체로 평가할 상위 후보 수
RIGHT_ARM_BODIES = tuple(f"arm_r_link{i}" for i in range(1, 8)) + ("gripper_r_r1", "gripper_r_r2", "gripper_r_l1", "gripper_r_l2")


class Scanner:
    def __init__(self, table_top: float, lift_cmd: float, x_range=None, y_range=None,
                 grasp_dz: float = GRASP_DZ, pre_dz: float = PRE_DZ):
        from sim.config import load_task_config
        from sim.env import PickPlaceEnv
        from sim.ik import ArmIK

        cfg = load_task_config(overrides={"table": {"top_z": table_top}, "robot": {"lift_cmd": lift_cmd}})
        cfg["robot"]["tcp_in_link7"] = [0.0, 0.0, -0.1994]
        self.env = PickPlaceEnv(cfg, render=False)
        self.m = self.env.model
        qpos, _ = self.env.settled_robot_state()
        self.state = qpos.copy()
        ca = self.env.cube_qadr
        self.state[ca: ca + 3] = [2.0, 2.0, 0.02]   # 큐브는 충돌 검사에서 제외 (멀리)
        self.lift_actual = float(qpos[self.env.lift_qadr])
        self.top = table_top
        self.grasp_dz, self.pre_dz = grasp_dz, pre_dz
        self.ik = ArmIK(self.m, max_iters=300)
        self.ik.set_state(self.state)
        self.dc = mujoco.MjData(self.m)
        m = self.m
        self.arm_bodies = {m.body(b).id for b in RIGHT_ARM_BODIES}
        self.cube_geom = m.geom("cube").id
        self.grip_adr = [(m.jnt_qposadr[m.joint(n).id], s) for n, s in
                         (("gripper_r_joint1", 1), ("gripper_r_joint2", -1), ("gripper_r_joint3", -1), ("gripper_r_joint4", 1))]
        self.lo, self.hi = self.ik.lo, self.ik.hi
        cc = cfg["cube"]
        self.xs = np.linspace(*(x_range or cc["x_range"]), NX)
        self.ys = np.linspace(*(y_range or cc["y_range"]), NY)

    # --- 판정 보조 ---
    def margins(self, q):
        return np.minimum(q - self.lo, self.hi - q)

    def elbow_drop(self, q):
        sh = self.ik.body_pos(q, "arm_r_link2")
        el = self.ik.body_pos(q, "arm_r_link4")
        return float(sh[2] - el[2])

    def collides(self, q, grip_q):
        d = self.dc
        d.qpos[:] = self.state
        d.qpos[self.ik.qadr] = q
        for adr, s in self.grip_adr:
            d.qpos[adr] = s * grip_q
        mujoco.mj_forward(self.m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist > -0.001:
                continue
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if self.cube_geom in (c.geom1, c.geom2):
                continue
            if (b1 in self.arm_bodies) != (b2 in self.arm_bodies):
                return True
        return False

    # --- 기준 자세 ---
    def find_refs(self, yaw_ref, rng, n=N_RESTART, k=K_REF):
        cx, cy = self.xs.mean(), self.ys.mean()
        tgt = np.array([cx, cy, self.top + self.grasp_dz + self.pre_dz])
        lo2 = self.lo.copy()
        lo2[1] = -1.5
        cands = []
        for _ in range(n):
            q0 = rng.uniform(np.maximum(lo2, -2.8), np.minimum(self.hi, 2.8))
            r = self.ik.solve(tgt, yaw_ref, q0, q_ref=None)
            if not r.ok:
                continue
            mg = self.margins(r.q)
            drop = self.elbow_drop(r.q)
            score = min(mg.min(), 0.6) + 0.5 * min(mg[[4, 6]].min(), 0.6) + min(drop, 0.15)
            if all(np.abs(r.q - c[1]).max() > 0.2 for c in cands):
                cands.append((score, r.q))
        cands.sort(key=lambda c: -c[0])
        return [c[1] for c in cands[:k]]

    def follow(self, q, a, b, yaw_a, yaw_b, q_ref):
        """a -> b Cartesian 직선 + yaw 보간. (q_end, ok, max_jump)"""
        n = int(max(np.ceil(np.linalg.norm(b - a) / STEP_POS), np.ceil(abs(yaw_b - yaw_a) / STEP_YAW), 1))
        max_jump = 0.0
        for i in range(1, n + 1):
            s = i / n
            r = self.ik.solve(a + s * (b - a), yaw_a + s * (yaw_b - yaw_a), q, q_ref=q_ref)
            if not r.ok:
                return r.q, False, max_jump
            max_jump = max(max_jump, float(np.abs(r.q - q).max()))
            q = r.q
        return q, max_jump < JUMP_TOL, max_jump

    def eval_yaw_ref(self, yaw_ref, seed=0):
        rng = np.random.default_rng(seed)
        refs = self.find_refs(yaw_ref, rng)
        if not refs:
            return {"yaw_ref_deg": float(np.rad2deg(yaw_ref)), "found_ref": False}
        outs = [self.eval_ref(yaw_ref, q) for q in refs]
        return max(outs, key=lambda r: rank_key(r, self.top))

    def eval_ref(self, yaw_ref, q_ref, q_home=None):
        """q_home을 주면 그 관절값을 home으로 쓴다 (경로 시작점 = 그 FK)."""
        res = {"yaw_ref_deg": float(np.rad2deg(yaw_ref)), "found_ref": True}
        if q_home is None:
            home_p = np.array([HOME_XY[0], HOME_XY[1], self.top + HOME_DZ])
            r = self.ik.solve(home_p, yaw_ref, q_ref, q_ref=q_ref)
            if not r.ok:
                res["home_ok"] = False
                return res
            q_home = r.q
        else:
            q_home = np.asarray(q_home, float)
            home_p = self.ik.fk(q_home)[0]
            res["home_tcp"] = home_p.round(4).tolist()
        n = reach = cont = 0
        jm = self.margins(q_home)
        min_drop = self.elbow_drop(q_home)
        fails = []
        for x, y, cyaw in itertools.product(self.xs, self.ys, CUBE_YAWS):
            n += 1
            from sim.ik import grasp_yaw
            gy = grasp_yaw(cyaw, yaw_ref)
            pre = np.array([x, y, self.top + self.grasp_dz + self.pre_dz])
            grasp = np.array([x, y, self.top + self.grasp_dz])
            q1, ok1, j1 = self.follow(q_home, home_p, pre, yaw_ref, gy, q_ref)
            q2, ok2, j2 = (self.follow(q1, pre, grasp, gy, gy, q_ref) if ok1 else (q1, False, 0.0))
            conv = ok1 and ok2
            free = conv and not self.collides(q1, 0.0) and not self.collides(q2, GRASP_Q)
            reach += free
            cont += conv
            if free:
                for qq in (q1, q2):
                    jm = np.minimum(jm, self.margins(qq))
                    min_drop = min(min_drop, self.elbow_drop(qq))
            else:
                fails.append([round(float(x), 3), round(float(y), 3), round(float(np.rad2deg(cyaw)), 1),
                              "jump/ik" if not conv else "collision"])
        res.update(elbow_drop_ref=self.elbow_drop(q_ref), home_ok=True, n=n, collision_free=reach / n, continuous=cont / n, min_margin=float(jm.min()),
                   min_margin_j5_j7=float(jm[[4, 6]].min()), joint_margins=jm.round(3).tolist(), min_elbow_drop=float(min_drop), q_ref=q_ref.tolist(),
                   q_home=q_home.tolist(), fails=fails[:20])
        return res


def run_combo(args):
    table_top, lift_cmd, xr, yr = args
    t0 = time.time()
    sc = Scanner(table_top, lift_cmd, xr, yr)
    out = {"table_top": table_top, "lift_cmd": lift_cmd, "lift_actual": sc.lift_actual,
           "x_range": list(sc.xs[[0, -1]]), "y_range": list(sc.ys[[0, -1]]), "per_yaw_ref": []}
    for yr in YAW_REFS:
        out["per_yaw_ref"].append(sc.eval_yaw_ref(yr, seed=int(round(np.rad2deg(yr))) + 1000))
    out["seconds"] = time.time() - t0
    return out


def rank_key(r, table_top):
    """사전식 비교: ① 충돌 없는 비율 ② 연속 비율 ③ 전 관절 여유 >= 0.3 충족 여부(반올림 없이), j5/j7 충족 여부,
    미충족이면 여유 크기 ④ 팔꿈치 높이 (최악 사례, 2 cm 단위) / 낮은 테이블(0.72) 쪽 / 여유 크기."""
    if not r.get("home_ok"):
        return (-1,)
    return (round(r["collision_free"], 3), round(r["continuous"], 3),
            int(r["min_margin"] >= MARGIN_REQ), int(r["min_margin_j5_j7"] >= MARGIN_REQ),
            min(r["min_margin"], MARGIN_REQ), round(r["min_elbow_drop"] / 0.02), -abs(table_top - 0.72), r["min_margin"])


ELBOW_SIMILAR = 0.02   # ④가 최선에서 2 cm 이내면 "비슷함" -> 낮은 테이블(0.72에 가까운 쪽)


def select(rows):
    """조합 간 최종 선택. ①②③을 완전히 만족하는 조합이 있으면 그중 ④가 최선에서 ELBOW_SIMILAR 이내인 것을
    '비슷함'으로 보고 0.72에 가장 가까운 테이블, 그다음 여유가 큰 것. 없으면 rank_key 최대."""
    ok = [(c, b) for _, c, b in rows if b.get("home_ok") and b["collision_free"] == 1 and b["continuous"] == 1
          and b["min_margin"] >= MARGIN_REQ and b["min_margin_j5_j7"] >= MARGIN_REQ]
    if not ok:
        _, c, b = max(rows, key=lambda r: r[0])
        return c, b, []
    best_drop = max(b["min_elbow_drop"] for _, b in ok)
    similar = [(c, b) for c, b in ok if b["min_elbow_drop"] >= best_drop - ELBOW_SIMILAR]
    c, b = max(similar, key=lambda cb: (-abs(cb[0]["table_top"] - 0.72), cb[1]["min_margin"]))
    return c, b, [(x["table_top"], x["lift_cmd"]) for x, _ in similar]


def report(results):
    rows = []
    for c in results:
        best = max(c["per_yaw_ref"], key=lambda r: rank_key(r, c["table_top"]))
        c["best"] = best
        rows.append((rank_key(best, c["table_top"]), c, best))
    print(f"{'top':>5} {'lift':>6} {'lift_act':>8} {'yaw_ref':>7} {'free':>6} {'cont':>6} {'margin':>6} {'m_j5j7':>6} {'drop':>6}  per-joint margin j1..j7")
    for _, c, b in sorted(rows, key=lambda r: (r[1]["table_top"], -r[1]["lift_cmd"])):
        if not b.get("home_ok"):
            print(f"{c['table_top']:5.2f} {c['lift_cmd']:+6.2f} {c['lift_actual']:+8.4f}  (해 없음)")
            continue
        print(f"{c['table_top']:5.2f} {c['lift_cmd']:+6.2f} {c['lift_actual']:+8.4f} {b['yaw_ref_deg']:7.0f} "
              f"{b['collision_free']:6.3f} {b['continuous']:6.3f} {b['min_margin']:6.3f} {b['min_margin_j5_j7']:6.3f} {b['min_elbow_drop']:6.3f}  {b['joint_margins']}")
    c, b, similar = select(rows)
    print(f"\n①②③ 충족 + ④가 최선에서 {ELBOW_SIMILAR * 100:.0f} cm 이내 (table, lift): {similar}")
    print(f"선택: table_top {c['table_top']}, lift_cmd {c['lift_cmd']} (실제 {c['lift_actual']:+.4f}), yaw_ref {b['yaw_ref_deg']:.0f}°")
    print("q_ref", np.round(b["q_ref"], 4).tolist())
    print("q_home", np.round(b["q_home"], 4).tolist())
    print("fails", b["fails"])


def check_config():
    """configs/task.yaml 값 그대로 80개 경우 (큐브 4x4 격자 x 큐브 yaw 5개) 재평가."""
    from sim.config import load_task_config

    cfg = load_task_config()
    r, g, k = cfg["robot"], cfg["grasp"], cfg["ik"]
    t0 = time.time()
    sc = Scanner(cfg["table"]["top_z"], r["lift_cmd"], grasp_dz=g["tcp_above_table"], pre_dz=g["pregrasp_height"])
    res = sc.eval_ref(np.deg2rad(k["yaw_ref_deg"]), np.array(k["q_ref"]), q_home=r["home_q"])
    print(f"config: table {cfg['table']['top_z']}, lift_cmd {r['lift_cmd']} (정착 실제 {sc.lift_actual:+.4f}), "
          f"cube x {cfg['cube']['x_range']} y {cfg['cube']['y_range']}, yaw_ref {k['yaw_ref_deg']}°, "
          f"grasp TCP 상판+{g['tcp_above_table']}, pre-grasp +{g['pregrasp_height']}, home TCP {res['home_tcp']}")
    print(f"{res['n']}개 경우: 충돌 없음 {res['collision_free']:.3f}, 연속 {res['continuous']:.3f}, "
          f"관절 여유 최소 {res['min_margin']:.3f} rad (j5/j7 {res['min_margin_j5_j7']:.3f}), 관절별 {res['joint_margins']}, "
          f"팔꿈치(어깨 - 팔꿈치 z) 최악 {res['min_elbow_drop'] * 100:+.1f} cm, 기준 자세 {res['elbow_drop_ref'] * 100:+.1f} cm")
    print("fails", res["fails"], f"({time.time() - t0:.0f} s)")
    ok = res["collision_free"] == 1 and res["continuous"] == 1 and res["min_margin"] >= MARGIN_REQ
    print(f"①②③ 유지: {'예' if ok else '아니오'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="out/scene_scan.json")
    ap.add_argument("--tables", type=float, nargs="+", default=TABLES)
    ap.add_argument("--lifts", type=float, nargs="+", default=LIFTS)
    ap.add_argument("--x-range", type=float, nargs=2, default=None, help="큐브 영역 x (기본: task.yaml)")
    ap.add_argument("--y-range", type=float, nargs=2, default=None, help="큐브 영역 y (기본: task.yaml)")
    ap.add_argument("--rank-only", default=None, help="저장된 스캔 json으로 순위/선택만 다시 출력")
    ap.add_argument("--check-config", action="store_true", help="task.yaml 값으로 80개 경우 재평가")
    args = ap.parse_args()
    if args.check_config:
        raise SystemExit(0 if check_config() else 1)
    if args.rank_only:
        report(json.loads(Path(args.rank_only).read_text())["results"])
        return
    combos = [(t, l, args.x_range, args.y_range) for t, l in itertools.product(args.tables, args.lifts)]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(run_combo, combos))
    print(f"scan {len(combos)} combos x {len(YAW_REFS)} yaw_ref: {time.time() - t0:.0f} s, "
          f"cube x {results[0]['x_range']} y {results[0]['y_range']}")
    report(results)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"results": results, "constants": {
        "HOME_XY": HOME_XY, "HOME_DZ": HOME_DZ, "GRASP_DZ": GRASP_DZ, "PRE_DZ": PRE_DZ, "GRASP_Q": GRASP_Q,
        "JUMP_TOL": JUMP_TOL, "MARGIN_REQ": MARGIN_REQ}}, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
