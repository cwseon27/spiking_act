# HANDOFF

> 초안 (Phase 0). Phase 4-1(`v0.1-interface`)과 Phase 6(`v1.0-act-baseline`)에서 채운다.

## 인터페이스 버전
현재 `INTERFACE_VERSION = 0.1` (`configs/task.yaml`의 `interface_version`).

| 버전 | 날짜 | 변경 |
|---|---|---|
| 0.1 | 2026-12-09 | CLAUDE.md의 계약 그대로 (obs/action/20 Hz/300 step/Policy API) |

## 환경 설치
의존성은 `pyproject.toml` 하나로 관리한다. uv와 conda 중 편한 쪽을 쓰면 된다.

```bash
git clone --recurse-submodules <repo>    # 이미 clone했다면: git submodule update --init
```

**uv**
```bash
uv sync                      # .venv 생성 (Python 3.11, .python-version), uv.lock 기준
uv sync --extra snn          # 팀원 B: spikingjelly 포함
uv run pytest -q
```

**conda**
```bash
conda env create -f environment.yml    # 저장소 루트에서. env 이름 snn-act
conda activate snn-act
pip install -e ".[snn]"                # 팀원 B
pytest -q
```

- 헤드리스 렌더링은 `MUJOCO_GL=egl` (안 되면 `osmesa`). 테스트는 지정이 없으면 egl을 쓴다.
- ROS를 source한 셸은 `PYTHONPATH`에 `/opt/ros/<distro>/lib/python3.x/site-packages`가 들어가 venv보다
  앞에 온다. pytest는 `pyproject.toml`에서 플러그인 자동 로드를 꺼 두어 영향이 없지만, 다른 이상한
  import 오류가 나면 `unset PYTHONPATH` 후 다시 실행할 것.
- conda는 `uv.lock`을 쓰지 않으므로 의존성 버전이 uv와 다를 수 있다. 결과 재현은 uv 기준.
