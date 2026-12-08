import os
from pathlib import Path

# mujoco를 import하기 전에 헤드리스 백엔드를 정한다. 이미 지정돼 있으면(osmesa 등) 그대로 둔다.
os.environ.setdefault("MUJOCO_GL", "egl")

import pytest  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MENAGERIE = REPO / "third_party" / "robotis_mujoco_menagerie"


@pytest.fixture(scope="session")
def scene_xml() -> Path:
    p = MENAGERIE / "robotis_ffw" / "scene_ffw_sg2.xml"
    if not p.exists():
        pytest.fail(f"{p} 없음. `git submodule update --init` 을 먼저 실행할 것.")
    return p
