"""Phase 1: 장면과 PickPlaceEnv."""
import mujoco
import numpy as np
import pytest

from sim.config import load_task_config
from sim.env import PickPlaceEnv


@pytest.fixture(scope="module")
def env():
    e = PickPlaceEnv(render=True)
    yield e
    e.close()


@pytest.fixture(scope="module")
def env_norender():
    return PickPlaceEnv(render=False)


def home_action(env):
    return np.concatenate([env.cfg["robot"]["home_q"], [0.0]]).astype(np.float32)


def red_pixels(img):
    r, g, b = (img[..., i].astype(int) for i in range(3))
    return int(((r > 120) & (r > 2.5 * g) & (r > 2.5 * b)).sum())


def test_model_layout(env_norender):
    m = env_norender.model
    names = [m.joint(j).name for j in range(m.njnt)]
    assert "floating_base" not in names
    assert m.nu == 25
    assert m.body("base_link").parentid == 0 and m.body_jntnum[m.body("base_link").id] == 0
    for n in ("tcp_r",):
        m.site(n)
    for n in ("wrist", "third"):
        assert tuple(m.cam_resolution[m.camera(n).id]) == (320, 240)


def test_base_does_not_move(env_norender):
    e = env_norender
    e.reset(0)
    bid = e.model.body("base_link").id
    p0, q0 = e.data.xpos[bid].copy(), e.data.xquat[bid].copy()
    a = home_action(e)
    for _ in range(100):  # 5 s
        e.step(a)
    assert np.array_equal(e.data.xpos[bid], p0) and np.array_equal(e.data.xquat[bid], q0)
    assert abs(p0[2] - e.cfg["robot"]["base_z"]) < 1e-12


def _finger_gap(e):
    m, d = e.model, e.data
    R = d.xmat[m.body("arm_r_link7").id].reshape(3, 3)
    dr = d.xpos[m.body("gripper_r_r2").id] - d.xpos[m.body("gripper_r_l2").id]
    return float(abs(R[:, 1] @ dr))


def test_gripper_direction(env_norender):
    """action[7] = 0 -> 열림(간격 최대), 1 -> 닫힘. state[7]도 같은 방향.
    그리퍼는 힘 한계(±3.5)로 약 0.79 rad/s로 움직여 완전히 닫히는 데 약 1.5 s 걸린다 -> 2 s 대기."""
    e = env_norender
    e.reset(1)
    a = home_action(e)
    for _ in range(20):
        e.step(a)
    s_open, gap_open = e.get_state()[7], _finger_gap(e)
    a[7] = 1.0
    for _ in range(40):
        e.step(a)
    s_closed, gap_closed = e.get_state()[7], _finger_gap(e)
    assert s_open < 0.05 and s_closed > 0.9
    assert gap_open > gap_closed + 0.05
    assert abs(e.data.ctrl[e.grip_act] - 1.1) < 1e-12


def test_obs_action_shapes(env):
    obs = env.reset(2)
    assert obs["state"].shape == (8,) and obs["state"].dtype == np.float32
    for cam in ("wrist", "third"):
        img = obs["images"][cam]
        assert img.shape == (240, 320, 3) and img.dtype == np.uint8
    obs, done, info = env.step(home_action(env))
    assert obs["state"].shape == (8,) and obs["state"].dtype == np.float32
    assert set(info) >= {"success", "cube_pos", "target_pos", "step"} and info["step"] == 1
    assert isinstance(done, bool)


def test_action_clipping(env_norender):
    e = env_norender
    e.reset(3)
    a = np.full(8, 100.0, dtype=np.float32)
    e.step(a)
    assert np.allclose(e.data.ctrl[e.arm_act], e.arm_hi)
    assert e.data.ctrl[e.grip_act] == pytest.approx(1.1)
    e.step(-a)
    assert np.allclose(e.data.ctrl[e.arm_act], e.arm_lo) and e.data.ctrl[e.grip_act] == 0.0


def test_reset_deterministic(env_norender):
    e = env_norender
    a = home_action(e)
    a[0] += 0.1
    runs = []
    for _ in range(2):
        e.reset(123)
        for _ in range(10):
            obs, _, info = e.step(a)
        runs.append((e.data.qpos.copy(), obs["state"].copy(), info["cube_pos"]))
    assert np.array_equal(runs[0][0], runs[1][0]) and np.array_equal(runs[0][1], runs[1][1])


def test_task_sampling_ranges(env_norender):
    e = env_norender
    c, t = e.cfg["cube"], e.cfg["target"]
    for seed in range(200):
        s = e.sample_task(seed)
        assert c["x_range"][0] <= s["cube_xy"][0] <= c["x_range"][1]
        assert c["y_range"][0] <= s["cube_xy"][1] <= c["y_range"][1]
        assert t["x_range"][0] <= s["target_xy"][0] <= t["x_range"][1]
        assert t["y_range"][0] <= s["target_xy"][1] <= t["y_range"][1]
        assert np.linalg.norm(s["cube_xy"] - s["target_xy"]) >= t["min_dist_from_cube"]
        assert abs(np.rad2deg(s["cube_yaw"])) <= 45 + 1e-9
    assert not np.allclose(e.sample_task(0)["cube_xy"], e.sample_task(1)["cube_xy"])


def test_settled_home_no_robot_contact(env_norender):
    """home에서 정착한 상태: 로봇 오른팔이 테이블/몸체와 닿지 않고, 큐브는 테이블 위에 놓여 있다."""
    e = env_norender
    e.reset(4)
    for _ in range(10):
        e.step(home_action(e))
    m, d = e.model, e.data
    for i in range(d.ncon):
        b = {m.body(m.geom_bodyid[d.contact[i].geom1]).name, m.body(m.geom_bodyid[d.contact[i].geom2]).name}
        assert b == {"table", "cube"}, b
    assert abs(e.cube_pos()[2] - (e.table_top + 0.02)) < 2e-3


def test_success_detection(env_norender):
    """큐브를 목표 위에 놓고 그리퍼를 연 채 두면 hold_steps 뒤 성공. 목표에서 멀면 실패."""
    e = env_norender
    e.reset(5)
    a = home_action(e)
    e.step(a)
    assert not e.is_success()
    tp = e.target_pos()
    e._place_cube(tp[:2], 0.3)
    mujoco.mj_forward(e.model, e.data)
    hold = e.cfg["success"]["hold_steps"]
    done = False
    for k in range(hold + 2):
        _, done, info = e.step(a)
        if info["success"]:
            break
    assert info["success"] and done and k + 1 == hold


def red_bbox_width(img):
    r, g, b = (img[..., i].astype(int) for i in range(3))
    cols = np.where(((r > 120) & (r > 2.5 * g) & (r > 2.5 * b)).any(axis=0))[0]
    return 0 if cols.size == 0 else int(cols.max() - cols.min() + 1)


def test_third_camera_sees_cube(env):
    """reset 직후 third 이미지의 큐브 폭 >= 15 px (무작위 seed + 생성 영역 꼭짓점 x yaw 0/45°)."""
    for seed in range(10):
        assert red_bbox_width(env.reset(seed)["images"]["third"]) >= 15, seed
    (x0, x1), (y0, y1) = env.cfg["cube"]["x_range"], env.cfg["cube"]["y_range"]
    for x in (x0, x1):
        for y in (y0, y1):
            for yaw in (0.0, np.pi / 4):
                env.reset(0)
                env._place_cube(np.array([x, y]), yaw)
                mujoco.mj_forward(env.model, env.data)
                assert red_bbox_width(env.render("third")) >= 15, (x, y, yaw)


def test_wrist_camera_sees_cube_at_pregrasp(env):
    from sim.demo import run_until
    from sim.expert import ScriptedExpert

    for seed in (0, 7):
        env.reset(seed)
        ex = ScriptedExpert(env)
        assert ex.plan()
        obs = run_until(env, ex, "approach", hold=10)
        assert red_pixels(obs["images"]["wrist"]) > 200


def test_gravcomp_no_sag(env_norender):
    """lift_link 아래 gravcomp: 피드포워드 없이 lift는 명령값 +-1 mm, pre-grasp/grasp TCP 오차 <= 2 mm."""
    from sim.expert import ScriptedExpert

    e = env_norender
    m = e.model
    assert all(m.body_gravcomp[b] == 1.0 for b in range(m.nbody)
               if b >= m.body("arm_base_link").id and m.body_rootid[b] == m.body("base_link").id
               and m.body(b).name not in ("lift_link",)) and m.body_gravcomp[m.body("lift_link").id] == 0
    e.reset(11)
    ex = ScriptedExpert(e)
    assert ex.plan()
    lifts = []
    for phase in ("approach", "descend"):
        while True:
            e.step(ex.act())
            lifts.append(e.data.qpos[e.lift_qadr])
            if ex.phases[ex.t] != phase:
                break
        a = ex.actions[ex.t - 1]
        for _ in range(20):
            e.step(a)
            lifts.append(e.data.qpos[e.lift_qadr])
        p_cmd = ex.ik.fk(a[:7].astype(float))[0]
        assert np.linalg.norm(e.tcp_pos() - p_cmd) < 2e-3, phase
    assert np.abs(np.array(lifts) - e.cfg["robot"]["lift_cmd"]).max() < 1e-3


def test_expert_draft_pick_place(env_norender):
    """Phase 1 초안 전문가: 몇 개 seed에서 실제 pick-and-place 성공, action은 직전 명령에서 이어져 매끄럽다."""
    from sim.expert import ScriptedExpert

    e = env_norender
    for seed in (20, 21, 22):
        e.reset(seed)
        ex = ScriptedExpert(e)
        assert ex.plan()
        acts = np.array(ex.actions)
        assert np.abs(np.diff(acts[:, :7], axis=0)).max() <= ex.p.max_joint_step
        assert np.abs(acts[0, :7] - e.cfg["robot"]["home_q"]).max() < 0.15
        info = {"success": False}
        while not ex.done():
            _, done, info = e.step(ex.act())
            if done:
                break
        assert info["success"], seed


def test_config_contract():
    cfg = load_task_config()
    c = cfg["control"]
    assert c["physics_timestep"] * c["substeps"] == pytest.approx(1 / c["control_hz"])
    assert c["control_hz"] == 20 and c["max_steps"] == 300
    assert cfg["cameras"]["width"] == 320 and cfg["cameras"]["height"] == 240
