"""Phase 2: 스크립트 전문가."""
import numpy as np
import pytest

from sim.env import PickPlaceEnv
from sim.expert import PARAM_RANGES, ExpertParams, ScriptedExpert, sample_params

SUCCESS_STEP_MAX = 250


@pytest.fixture(scope="module")
def env():
    return PickPlaceEnv(render=False)


def plan(env, seed, **kw):
    env.reset(seed)
    ex = ScriptedExpert(env, seed=seed, **kw)
    assert ex.plan(), ex.fail_reason
    return ex


def test_trajectory_deterministic_per_seed(env):
    a1 = np.array(plan(env, 31).actions)
    a2 = np.array(plan(env, 31).actions)
    assert np.array_equal(a1, a2)
    a3 = np.array(plan(env, 32).actions)
    assert a1.shape != a3.shape or not np.allclose(a1, a3)
    # 같은 과제(큐브/목표)라도 궤적 난수는 seed마다 다르다
    assert sample_params(31) != sample_params(32)


def test_param_ranges():
    base = ExpertParams()
    for s in range(200):
        p = sample_params(s)
        lo, hi = PARAM_RANGES["v_scale"]
        assert lo * base.v_max - 1e-12 <= p.v_max <= hi * base.v_max + 1e-12
        for k in ("pregrasp_height", "lift_height", "retreat_height", "close_wait", "open_wait", "place_clearance"):
            assert PARAM_RANGES[k][0] <= getattr(p, k) <= PARAM_RANGES[k][1], k
        assert np.abs(p.approach_xy_noise).max() <= 0.005
        assert p.grasp_offset_xy == (0.0, 0.0) and p.grasp_offset_yaw == 0.0


def test_noise_only_on_approach(env):
    """접근 waypoint xy에는 ±5 mm 노이즈, 최종 파지/놓는 위치에는 노이즈 없음 (명령 FK 기준)."""
    for seed in (40, 41, 42):
        ex = plan(env, seed)
        ph = ex.phases
        end = {k: max(i for i, x in enumerate(ph) if x == k) for k in ("approach", "descend", "transport", "lower")}
        fk = lambda i: ex.ik.fk(ex.actions[i][:7].astype(float))[0]
        cube, tgt = env.cube_pos(), env.target_pos()
        nz = np.asarray(ex.p.approach_xy_noise)
        assert np.allclose(fk(end["approach"])[:2], cube[:2] + nz[:2], atol=1e-3)
        assert np.allclose(fk(end["transport"])[:2], tgt[:2] + nz[2:], atol=1e-3)
        assert np.linalg.norm(fk(end["descend"])[:2] - cube[:2]) < 1e-3
        assert np.linalg.norm(fk(end["lower"])[:2] - tgt[:2]) < 1e-3


def test_pick_place_success_and_smooth(env):
    """seed 몇 개에서 실제 pick-and-place가 250 step 안에 성공, 연속 action 관절 변화 <= qd_max * dt."""
    for seed in (1000, 1001, 1002, 1003):
        ex = plan(env, seed)
        acts = np.array(ex.actions)
        q = np.vstack([np.array(env.cfg["robot"]["home_q"])[None], acts[:, :7]])
        assert np.abs(np.diff(q, axis=0)).max() <= ex.p.qd_max * ex.dt + 1e-9
        info = {"success": False}
        k = 0
        while k < env.max_steps:
            _, done, info = env.step(ex.act())
            k += 1
            if done:
                break
        assert info["success"] and k <= SUCCESS_STEP_MAX, (seed, k)


def test_grasp_offset_applied(env):
    """허용 오차 실험용 파지 오프셋이 하강 끝 명령 TCP에 그대로 들어간다 (world / gripper 좌표계)."""
    from sim.ik import grasp_yaw

    for frame, off in (("world", (0.01, -0.02)), ("gripper", (0.015, 0.0))):
        env.reset(50)
        ex = ScriptedExpert(env, ExpertParams(grasp_offset_xy=off, grasp_offset_frame=frame), seed=50)
        assert ex.plan()
        i = max(k for k, x in enumerate(ex.phases) if x == "descend")
        p = ex.ik.fk(ex.actions[i][:7].astype(float))[0][:2] - env.cube_pos()[:2]
        if frame == "gripper":
            gy = grasp_yaw(env.cube_yaw, np.deg2rad(env.cfg["ik"]["yaw_ref_deg"]))
            p = np.array([p @ [np.sin(gy), -np.cos(gy)], p @ [np.cos(gy), np.sin(gy)]])
        assert np.allclose(p, off, atol=1e-3), (frame, p)
