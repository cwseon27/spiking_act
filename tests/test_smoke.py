"""Phase 0 스모크 테스트: 의존성, submodule commit, 모델 로드, 헤드리스 렌더링."""
import subprocess
import sys

import numpy as np

from conftest import MENAGERIE, REPO

MENAGERIE_COMMIT = "d8344c0dbe7a00208d0301111523dde65efc174a"


def test_imports():
    import h5py  # noqa: F401
    import imageio  # noqa: F401
    import mujoco
    import torch  # noqa: F401
    import torchvision  # noqa: F401
    import tqdm  # noqa: F401
    import yaml  # noqa: F401

    major, minor = (int(x) for x in mujoco.__version__.split(".")[:2])
    assert (major, minor) >= (3, 2)


def test_submodule_commit():
    head = subprocess.run(
        ["git", "-C", str(MENAGERIE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert head == MENAGERIE_COMMIT


def test_model_dims(scene_xml):
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    assert (m.nq, m.nv, m.nu) == (38, 37, 25)
    assert m.opt.timestep == 0.002
    for i in range(1, 8):
        m.joint(f"arm_r_joint{i}")
        m.actuator(f"arm_r_joint{i}")
    m.actuator("gripper_r_joint1")
    m.body("arm_r_link7")


def test_inspect_model_cli(scene_xml):
    out = subprocess.run(
        [sys.executable, str(REPO / "tools" / "inspect_model.py"), str(scene_xml)],
        capture_output=True, text=True, check=True,
    ).stdout
    first = out.splitlines()[0].split()
    fields = dict(zip(first[::2], first[1::2]))
    assert fields["nq"] == "38" and fields["nu"] == "25"


def test_headless_render_png(scene_xml, tmp_path):
    import imageio.v3 as iio
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(m, cam)
    with mujoco.Renderer(m, height=240, width=320) as r:
        r.update_scene(d, camera=cam)
        img = r.render()
    assert img.shape == (240, 320, 3) and img.dtype == np.uint8
    assert img.std() > 5, "렌더 결과가 단색이다"
    path = tmp_path / "frame.png"
    iio.imwrite(path, img)
    assert np.array_equal(iio.imread(path), img)
