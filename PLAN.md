# PLAN: ACT baseline과 자동 데이터 수집

`CLAUDE.md`의 인터페이스 계약을 먼저 읽을 것. 각 Phase는 "완료 기준"을 실제로 실행해 통과시킨 뒤
체크박스를 갱신한다. Phase 끝의 프롬프트는 Claude Code에 그대로 붙여넣으면 된다.

진행 순서와 팀원 인계 시점:

```
Phase 0 환경 ─ Phase 1 장면/환경 ─ Phase 2 전문가 ─ Phase 3 수집 ─┬─ Phase 4 ACT ─ Phase 5 평가 ─ Phase 6 인계 정리
                                                                └─ (인계 1차: 데이터 + 인터페이스 뼈대)
```

팀원은 ACT 학습이 끝나기를 기다릴 필요가 없다. Phase 3이 끝나고 Phase 4의 4-1(뼈대)까지만 되면
`v0.1-interface` 태그를 찍어 넘긴다.

---

## Phase 0. 환경 세팅
- [x] 저장소 구조 생성 (구현 파일은 담당 Phase를 적은 docstring 뼈대. `configs/`는 계약값으로 채움)
  ```
  configs/        task.yaml, act.yaml, eval_seeds.json
  sim/            scene_builder.py, env.py, ik.py, expert.py, demo.py
  data/           collect.py, dataset.py, validate.py, replay.py
  policy/         base.py, registry.py, common.py, act/
  energy/         (팀원 담당, 빈 패키지만)
  tools/          inspect_model.py, reach_scan.py
  tests/
  third_party/robotis_mujoco_menagerie   (submodule)
  train.py, eval.py, pyproject.toml, .gitignore, HANDOFF.md
  ```
- [x] submodule 추가 후 commit `d8344c0dbe7a00208d0301111523dde65efc174a`로 고정 (`ca5b0fa Phase 0: 환경 세팅`)
- [x] 의존성 설치, `pytest`로 모델 로드 스모크 테스트 (`tests/test_smoke.py` 5개 통과)
  - 환경: uv(`uv sync`, `uv.lock`) 또는 conda(`environment.yml` → `pip install -e .`). 의존성은 `pyproject.toml`에서만 관리.
  - 확인한 버전 (uv): Python 3.11.14, mujoco 4.1.0, torch 2.15.0+cu132, torchvision 0.29.2, RTX 5090(sm_120)에서 CUDA matmul 동작.
  - conda(`conda env create -f environment.yml`)로도 생성해 확인: Python 3.11.18, mujoco 4.1.0, torch 2.15.0+cu132,
    CUDA 사용 가능, inspect_model 출력 동일, `pytest -q` 5개 통과.

**완료 기준**
- [x] `python tools/inspect_model.py third_party/robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sg2.xml`가
  nq 38 / nu 25를 출력한다. → `nq 38 nv 37 nu 25 nbody 34 ncam 0 nkey 0 timestep 0.002` (uv, 2026-12-09)
- [x] 헤드리스에서 `mujoco.Renderer`로 임의 프레임 1장을 PNG로 저장할 수 있다.
  → `MUJOCO_GL=egl`, 320×240 free camera, `out/phase0_frame.png` 저장 후 육안 확인 (osmesa는 미검증)

> 프롬프트: `CLAUDE.md와 PLAN.md를 읽고 Phase 0을 수행해. 완료 기준을 직접 실행해서 확인하고 PLAN.md 체크박스를 갱신해.`

---

## Phase 1. 장면과 환경 (`sim/scene_builder.py`, `sim/env.py`)

### 장면 구성 (MjSpec으로 원본 XML을 불러와 가공)
- [x] 베이스 고정: `floating_base` freejoint 제거(또는 world에 weld). 5초간 시뮬레이션해도 베이스가 움직이지 않아야 한다.
  → freejoint **삭제**, `base_link` z = 0 (바닥; 원본은 z 0.15로 15 cm 떠 있음), 바퀴 충돌 끔. `test_base_does_not_move` (5 s, xpos/xquat 완전 동일) 통과.
- [x] 고정 자세: `lift_joint = -0.30`, 휠/머리/왼팔/왼 그리퍼는 고정 ctrl. 왼팔은 테이블과 카메라 시야를 가리지 않는 자세로.
  → 바닥 기준으로 바뀌어 `lift_cmd = -0.171` (스캔이 검증한 실제값; gravcomp로 명령 = 실제, 오차 0.04 mm 이하). 휠/머리 0, 왼팔 j2 = 0.15 나머지 0 (옆으로 늘어뜨림), 왼 그리퍼 열림.
    out/ 이미지에서 왼팔이 테이블/작업 영역을 가리지 않음을 육안 확인.
- [x] (추가) 모델 수준 중력 보상: `lift_link` 아래 body 25개(arm_base_link, head, 양팔, 양 그리퍼)에 gravcomp = 1 (`robot.gravcomp_root`).
  → `tools/actuator_sag.py` (seed 0~9, 피드포워드 없음, 정지 1 s 후): TCP 오차 home 0.00 / pre-grasp 0.56 / grasp 0.57 mm 이하,
    관절 오차 4.2e-4 rad 이하, lift 편차 0.033 mm / 변동폭 0.044 mm (목표 TCP ≤ 2 mm, lift ≤ 1 mm 통과). `test_gravcomp_no_sag` 통과.
- [x] 테이블: 상판 z ≈ 0.78 (config). 로봇 베이스/리프트와 충돌하지 않는 위치.
  → 상판 z **0.72** (스캔으로 확정, 아래 완료 기준 참고), x 0.25~0.85, y -0.65~0.35. home에서 테이블-로봇 geom 최소 거리 4.3 cm (다리-왼 앞바퀴, `mj_geomDistance`).
- [x] 큐브: 한 변 4 cm, 질량 약 50 g, freejoint, 눈에 띄는 색(빨강). 마찰은 파지가 되는 값으로 조정.
  → 4 cm, 50 g, 빨강, condim 4, 마찰 (1.0, 0.005, 0.0001). → Phase 2에서 확인: 이 값 그대로 seed 1000개 파지·운반 실패 0.
- [x] 목표 지점: 테이블 위 평평한 색 패치(초록, 충돌 없음, 반지름 4 cm 정도). → mocap body `target`, 원판 r 4 cm, contype 0.
- [x] EE site `tcp_r`: `arm_r_link7` 좌표계 `(0, 0, -0.19)` 근방. 손가락 패드 중앙이 되도록 실제 형상으로 보정.
  → 안쪽 간격 4 cm 파지 상태(gripper 0.7645 rad, action 0.695)의 패드 안쪽 면 중앙 `(0, 0, -0.1994)` (`tools/measure_gripper.py`).
    닫히면서 손끝이 2.6 cm 내려가고, 완전 닫힘 손끝은 TCP 아래 2.35 cm → 파지 TCP 높이 = 상판 + **0.0335** (손끝 +10 mm).
    `tools/grasp_clearance.py` (seed 0~4): 빈 자리에서 완전히 닫으면 손끝 상판 위 +10.3~10.5 mm, 테이블 접촉 없음.
    큐브를 쥔 상태에서 패드 안쪽 면 상판 위 12.0~54.6 mm, 큐브 0~39.4 mm → 겹침 27.3~27.5 mm (큐브 높이의 약 69%).
- [x] 카메라 2대 (이미지 저장 후 육안으로 조정. `out/third_candidates*.png` 후보 비교)
  - `wrist`: `arm_r_link7`에 부착. 그리퍼 끝과 그 아래 테이블이 함께 보이도록 위치/각도 조정.
  - `third`: world 고정. ~~로봇 정면 대각선 위에서 테이블 전체, 큐브, 목표, 오른팔이 보이도록.~~
    → (수정) 작업 영역 위주: reset 큐브 폭 ≥ 15 px, 큐브/목표 생성 영역 전체와 home → grasp → place 동안 그리퍼가 화면 안. 상체는 안 보여도 됨.
  - 해상도 320×240 (`<visual><global offwidth/offheight>` 설정 포함).
  → wrist: link7 (0.11, 0, -0.08) (손목 카메라 하우징 위치), (0, 0, -0.30)을 바라봄, fovy 70.
    third: (0.824, -0.217, 1.431) → (0.381, -0.295, 0.895), fovy 40 (작업 영역 정면 방위 +10°, 고각 50°, 거리 0.70).
    `tools/third_camera.py`: 큐브 폭 최소 17 px (seed 0~49), 영역 꼭짓점 x yaw 0/45° 최소 19 px, 생성 영역 화면 안,
    전문가 에피소드 20개 동안 그리퍼 mesh 정점 전부 화면 안 (가장자리 여유 4 px, 투영 u 60~250 / v 16~228).
    카메라 resolution 320×240, offwidth/offheight 640×480.
- [x] home 자세: 오른팔이 테이블 위에서 팔꿈치를 굽힌 준비 자세. keyframe 또는 config로 저장.
  → `configs/task.yaml`의 `robot.home_q` (TCP (0.36, -0.22, 상판 + 0.22), 그리퍼 아래, yaw -60°). IK nullspace 기준 자세 `ik.q_ref`와
    같은 branch. reset은 home 명령값으로 2 s 정착시킨 상태(처짐 반영)를 캐시해서 쓴다.

### 환경 API
```python
env = PickPlaceEnv(cfg, render=True)
obs = env.reset(seed: int)                       # 큐브/목표 위치는 seed로 결정
obs, done, info = env.step(action: np.ndarray)   # (8,), 20 Hz, 내부에서 25 substep
env.is_success() -> bool
info: {"success", "cube_pos", "target_pos", "step"}
```
- 랜덤화 (config): 큐브 xy (x 0.35~0.48, y -0.35~-0.10), 큐브 yaw ±45°, 목표 xy (같은 영역, 큐브와 10 cm 이상 떨어지게).
  → **y -0.42~-0.18로 변경** (y -0.10 쪽은 j2가 상한 0에 붙어 관절 여유 0.3을 못 맞춤). 구현 완료, `test_task_sampling_ranges` 통과.
- 성공 판정: 큐브 중심과 목표의 xy 거리 < 3 cm, 큐브가 테이블 위에 놓임, 그리퍼가 열려 있고 큐브와 접촉 없음, 이 상태가 10 step 유지.
  → 구현 (테이블 위 = 큐브 중심 z가 상판 + 2 cm ± 5 mm, 열림 = state[7] ≤ 0.5). `test_success_detection` 통과 (큐브를 목표에 옮겨 놓는 방식).
    Phase 1 초안 스크립트 전문가(`sim/expert.py`)로 실제 pick-and-place에서도 성공 판정 동작 확인 (seed 0~9, 20~22 성공;
    성공률 90% 기준 검증은 Phase 2).
- `action`은 클리핑 후 ctrl에 기록: 팔 7개는 ctrlrange, 그리퍼는 `1.1 * clip(a, 0, 1)`. → `test_action_clipping` 통과.

**완료 기준**
- [x] `python -m sim.demo --save-images out/`가 reset 직후의 wrist/third 이미지를 저장하고, 두 이미지 모두에 큐브가 보인다 (wrist는 home 자세에서 안 보여도 되지만 pre-grasp 자세에서는 보여야 한다).
  → `out/reset_{wrist,third}.png`, `out/pregrasp_{wrist,third}.png`, `out/demo_montage.png` (seed 0, 수정된 third 카메라). 네 장 모두 큐브가 보임을 육안 확인.
    pre-grasp는 스크립트 전문가 approach 구간 끝 (IK warm start = 직전 명령값). 데모 영상 `out/collect_demo.mp4` (seed 0, 11.6 s, wrist | third).
    `test_third_camera_sees_cube` (큐브 폭 ≥ 15 px), `test_wrist_camera_sees_cube_at_pregrasp` (빨간 픽셀 수)도 통과.
- [x] 베이스 드리프트 테스트, 그리퍼 개폐 방향 테스트(0=열림), obs/action 모양과 dtype 테스트가 `pytest`로 통과한다.
  → `tests/test_env.py` 14개 + 기존 5개, `pytest -q` 19 passed (uv, 2026-12-09).
- [x] `tools/reach_scan.py` 결과와 충돌 검사를 근거로 테이블 높이, lift 값, 큐브 생성 영역을 확정해 `configs/task.yaml`에 기록한다.
  → `tools/scene_scan.py` (테이블 0.70~0.78 x lift 0~-0.15 x 기준 yaw, 충돌 포함, 실제 정착 lift에서 IK):
    **상판 0.72, lift 실제 -0.171 (스캔 당시 명령 -0.15), 큐브/목표 x 0.35~0.48 y -0.42~-0.18 (영역 변경 승인), 기준 yaw -60°**.
    기준 ④(팔꿈치)는 폐기 (사용자 결정).
    gravcomp/lift -0.171/파지 높이 +33.5 mm 반영 후 config 값으로 재평가 (`python tools/scene_scan.py --check-config`):
    80개 경우 모두 충돌 없음, home에서 연속, 관절 여유 최소 0.322 rad (j6; j5/j7 0.629) → 유지됨.

> 프롬프트: `PLAN.md의 Phase 1을 수행해. 카메라 시야는 이미지를 저장해서 직접 확인하고, 내가 볼 수 있게 out/에 남겨줘.`

---

## Phase 2. IK와 스크립트 전문가 (`sim/ik.py`, `sim/expert.py`)
- [x] IK: 오른팔 7 DoF만 사용하는 damped least squares. 위치 + 자세(그리퍼 수직 아래, yaw는 큐브 yaw에 맞춤) 오차. 관절 한계 클리핑. `mj_jac`으로 `tcp_r` 자코비안 계산. 실제 시뮬레이션 상태를 건드리지 않도록 별도 `MjData`에서 계산.
  → `sim/ik.py` `ArmIK` (`mj_jacSite`, damping 1e-4, nullspace 기준 자세 `ik.q_ref`, 별도 MjData). 파지 yaw = 큐브 yaw + k·90° 중 기준 yaw -60°에 가장 가까운 값.
- [x] 전문가: Cartesian waypoint 상태 기계
  `home → 큐브 위(+10 cm) → 하강 → 닫기(대기) → 들어올리기 → 목표 위 → 하강 → 열기(대기) → 후퇴 → home`
  - waypoint 사이는 속도 제한을 둔 보간. 한 에피소드가 대략 150~250 step.
  - 매 제어 step마다 `action = [IK로 구한 관절 목표 7개, 그리퍼 명령]`을 반환. **기록되는 action은 측정값이 아니라 이 목표값**이다.
  - 다양성: waypoint 높이/속도/대기 시간에 작은 난수, 접근 중 xy에 ±5 mm 노이즈. (한 가지 궤적만 외우지 않도록)
  → `sim/expert.py` `ScriptedExpert(env, seed=...)`. 계획은 reset 직후 한 번에 세우고 `act()`가 step마다 action을 낸다.
    - 보간과 IK
      - 구간은 smoothstep 보간이다. 최고 속도 제한: Cartesian 0.20 m/s(하강·상승 0.10), yaw 60°/s, **관절 1.0 rad/s**.
      - approach와 home 복귀(자유 공간)는 끝 자세만 경로 추종 IK로 구하고, 명령은 관절 공간 보간이다.
      - IK warm start는 직전 명령값에서 한다.
    - 궤적 난수 (`sample_params`, `default_rng([seed, 0x5E7])`, 같은 seed면 같은 궤적)
      - 속도 배율 0.9~1.1
      - pre-grasp/들어올리기/후퇴 높이 8~12 cm
      - 닫기 대기 1.0~1.3 s, 열기 대기 0.6~0.9 s
      - 놓는 높이 +1~4 mm
      - 큐브 위·목표 위 접근 waypoint xy ±5 mm. 최종 파지/놓는 위치에는 노이즈가 없다.
    - 성공 시점: seed 1000~1049에서 147 / 180 / 210 step(최소/중앙/최대), seed 0~999에서 146 / 182 / 232.
      계획 전체(home 복귀 포함)는 최대 305 step이지만 성공하면 에피소드가 끝난다.
    - action 매끄러움 (seed 1000~1049): 연속 step 관절 변화 최대 0.0499 rad, 중앙 0.0098, 99% 0.0489.
      구간 경계 앞뒤 최대 0.018로 튀지 않는다. 그리퍼 명령은 닫기/열기 시점에 한 step에 0↔1로 바뀐다.
- [x] 파지가 불안정할 때의 대응 순서: (1) 큐브/손가락 마찰과 `condim` 조정 → (2) 닫기 대기 시간, 그리퍼 명령값 조정 → (3) 손가락 끝에 box 패드 geom 추가.
  → 대응 불필요: Phase 1 값(마찰 1.0, condim 4, 닫기 명령 1.0)으로 seed 1000개 중 파지 실패·낙하 0.

**완료 기준**
- [x] 무작위 시드 50개에서 전문가 성공률 90% 이상 (헤드리스).
  → `python tools/expert_eval.py rate` (seed 1000~1049): **50/50 = 100%**, 성공 판정 250 step 이내 (2026-12-09).
    추가로 seed 0~999에서 1000/1000 성공했다.
    - 첫 버전(Cartesian approach)은 seed 0~999에서 973/1000이었다. 실패는 IK 25(관절 속도 재시도 소진), 시간 초과 2였다.
    - 원인은 파지 yaw가 -60°에서 먼 경우의 손목 재배치였다. approach/home을 관절 공간 보간으로 바꿔서 고쳤다.
- [x] 성공/실패 에피소드 각 1개 이상의 third-view 동영상을 `out/`에 저장.
  → 성공: `out/expert_success_seed{1000,1001,1002}.mp4`.
    기본 전문가는 실패가 없어서, 실패 영상은 어긋난 파지에서 나온 것을 저장했다.
    - `expert_fail_grasp_offset_world_p0_p30mm_seed2006.mp4`
    - `expert_fail_drop_offset_world_m30_p0mm_seed2003.mp4`
    - `expert_fail_place_offset_world_p0_p30mm_seed2007.mp4`
    모두 wrist | third 영상이다.
- [x] 실패 원인(도달 불가, 미끄러짐 등)을 유형별로 세어 보고.
  → 유형은 ik / grasp / drop / place / timeout으로 나눠 세고, 기본 전문가는 모두 0이다.
    파지 허용 오차 (seed 2000~2049, `tools/expert_eval.py tolerance`):
    - world x/y ±5~±25 mm와 yaw ±10~±45°에서 100%.
    - 그리퍼 좌표계로 보면 닫힘 수직 축은 ±25 mm까지 100%이고 ±30 mm에서 0%(파지 실패)다. 닫힘 축은 ±30 mm까지 100%다.
    - 표는 `reports/20261209_1350_phase2_expert.md`에 있다.

> 프롬프트: `PLAN.md의 Phase 2를 수행해. 성공률 90%를 못 넘으면 실패 유형을 분석해서 고치고, 고친 내용을 요약해줘.`

---

## Phase 3. 자동 수집 파이프라인 (`data/`)

### 에피소드 파일 `data/episodes/episode_{id:06d}.hdf5` (id = seed)
| 경로 | 모양 | dtype | 내용 |
|---|---|---|---|
| `/observations/qpos` | (T, 8) | float32 | 팔 7 + 그리퍼(0~1) |
| `/observations/qvel` | (T, 8) | float32 | 팔 7 + 그리퍼 관절 속도 (/1.1) (입력에는 안 쓰지만 저장) |
| `/observations/images/wrist` | (T, 240, 320, 3) | uint8 | gzip(4), 프레임 단위 chunk |
| `/observations/images/third` | (T, 240, 320, 3) | uint8 | 〃 |
| `/action` | (T, 8) | float32 | step t에서 명령한 목표 |
| `/extras/phase` | (T,) | bytes(S16) | **분석용**: step t의 전문가 구간 이름. 정책 입력/학습 target으로 쓰지 않는다 |
| `/extras/cube_pos` | (T, 3) | float32 | **분석용**: obs[t] 시점 큐브 중심 world 위치. 정책 입력/학습 target으로 쓰지 않는다 |
| attrs | | | `seed`, `success`, `cube_pos`(초기), `cube_yaw`, `target_pos`, `final_cube_pos`, `final_xy_err`, `num_steps`, `control_hz`, `interface_version`, `menagerie_commit`, `expert_params`(JSON) |

`obs[t]`를 보고 `action[t]`를 낸 쌍이 같은 인덱스에 들어간다. T는 성공 판정이 난 step 수 (146~228).

- [x] `data/collect.py`: `--num N --workers W --start-seed S`. 워커마다 env를 따로 만들고, **성공한 에피소드만** 저장. 실패 시드는 로그에 남긴다. 중단 후 재개 가능.
  → `collect_log.jsonl`에 seed별 결과. `.tmp`에 쓰고 rename. 결과는 항상 "start_seed부터 성공한 처음 N개 seed"이고 더 돌린 seed는 지운다.
    5개 → 220개로 재개해 확인했다. 0~99999 밖의 seed는 거부한다.
- [x] `data/validate.py`: 모양/dtype, NaN, action이 ctrlrange 안인지, 길이 분포, 큐브/목표 위치 분포 요약, 무작위 프레임 썸네일 시트 저장.
  → 추가 검사: attrs/extras, qpos[0] = home 정착 상태, interface_version·menagerie_commit·control_hz.
    그림: `out/validate_distributions.png` (큐브 xy, 큐브 yaw, 목표 xy, 길이), `out/validate_thumbs.png` (24장, 구간 이름 표시).
- [x] `data/replay.py`: 저장된 seed로 reset 후 기록된 action을 그대로 재생했을 때 성공하는지 확인 (action 의미와 결정성 검증).
  → 성공 여부, 기록과 같은 step에 성공하는지, 재생 state와 기록 qpos의 차이를 본다.
- [x] `dataset_stats.json`: qpos, action의 mean/std (train 분할만으로 계산). `splits.json`: ~~train 90% / val 10%~~ → **val 20개 고정 / train 200개** 에피소드 id.
  → `python -m data.prepare`가 한 번만 만든다 (있으면 덮어쓰기 거부, `--force`). 두 파일은 git에 올린다.
    - `data/splits.json`: id 오름차순. 마지막 20개(seed 200~219)가 val, 앞 200개(seed 0~199)가 train.
    - `--num-episodes N` (50/100/200)은 `train[:N]`이고, val은 항상 같다 (`train_val_ids`).
    - `data/dataset_stats.json`: train 200개 전체 36,439 step으로 계산. std 하한 1e-2.
      모든 실험(--num-episodes 값, ANN/SNN 무관)이 이 파일을 쓴다.
- [x] `data/dataset.py`: 에피소드에서 임의 시점 t를 뽑아 `state[t]`, `images[t]`, `action[t : t+K]`(끝은 패딩 + `is_pad` 마스크)를 반환. ~~이미지 float 변환과 ImageNet 정규화 포함.~~
  → `EpisodeDataset`은 모든 (에피소드, t)를 한 번씩 덮는다. 패딩은 마지막 action이고 `is_pad` = True.
  → **변경**: Dataset은 원시값을 돌려준다 (qpos/action float32, 이미지 uint8 `(2, 3, 240, 320)` [wrist, third]).
    CLAUDE.md 계약 5(정규화/역정규화는 정책 내부)에 맞추고, 학습 batch와 평가 obs의 형식을 같게 하기 위해서다.
    정책은 공용 도구 `Normalizer`(stats)와 `images_to_float`(/255 + ImageNet 정규화)를 쓴다.
    가변 길이 처리는 `tests/test_dataset.py`로 확인했다 (K보다 짧은/같은/긴 에피소드, 모든 t에서 패딩 위치와 값).

**완료 기준**
- [x] 성공 에피소드 ~~100개~~ **220개** 수집 (부족하면 200까지 늘릴 수 있게 재개 가능).
  → seed 0~219, 실패 seed 0개. 처음 5개 → validate/replay 통과 → 220개로 재개.
- [x] `validate` 통과, `replay` 성공률 95% 이상.
  → validate 220개 오류 0. **replay 220/220 = 100%**, 모두 기록과 같은 step에 성공, 재생 state와 기록 qpos 차이 0 (비트 단위 일치).
- [x] 전체 용량과 수집 소요 시간 보고.
  → **1.90 GB, 에피소드당 평균 8.7 MB**. 처음부터 220개 수집에 **30.0 s** (8 워커, EGL, RTX 5090).
    DataLoader (batch 8, train 200, 페이지 캐시에 올라간 상태): 워커 0 / 2 / 4 / 8개에서 1324 / 2098 / 3813 / 6017 샘플/s.
    같은 seed를 두 번 수집하면 action/qpos는 220개 모두 동일하다. 이미지는 GPU 렌더링 비결정성으로 일부 픽셀이 ±1 다르다
    (프레임당 다른 픽셀 비율 < 0.001%).

> 프롬프트: `PLAN.md의 Phase 3을 수행해. 먼저 5개만 수집해서 validate와 replay를 통과시킨 다음 100개를 수집해.` (실제로는 220개)

---

## Phase 4. ACT 구현과 학습 (`policy/act/`, `train.py`)

### 4-1. 뼈대 (팀원 인계 1차 대상)
- [x] `policy/base.py`의 `Policy`, `policy/registry.py`, `policy/common.py`(`make_activation`, 위치 임베딩)
  → 추가:
    - `make_norm` (LayerNorm/BatchNorm 교체 지점), 직접 구현 `MultiHeadAttention`, `StatsNormalizer` (통계를 buffer로)
    - `obs_to_batch` (env obs → 학습 batch와 같은 형식), `policy/checkpoint.py`
  → registry 종류: policy/backbone/encoder/decoder/head/cvae_encoder/activation/norm.
    config 값은 문자열 또는 `{name, 인자}` dict다. `policy.spiking_act`는 자동 import하고, 실패하면 경고만 낸다.
  → ResNet18은 torchvision과 같은 파라미터 이름으로 직접 구현했다 (활성화/BN을 팩토리로 만들기 위해서).
    torchvision과 출력이 같다 (테스트).
- [x] 모듈 경계와 텐서 모양 (B=배치, D=hidden_dim, K=chunk_size, S=토큰 수)

| 모듈 | 입력 | 출력 | 비고 |
|---|---|---|---|
| `backbone` | 이미지 `(B, 2, 3, 240, 320)` | 토큰 `(B, 2·h·w, D)` + 위치 임베딩 | ResNet18, 카메라 간 가중치 공유, 1×1 conv로 D 차원. h·w = 8·10 |
| `encoder` | `[z 토큰, state 토큰, 이미지 토큰]` `(B, S, D)` | `(B, S, D)` | self-attention ×4 |
| `decoder` | 쿼리 `(K, D)` + 메모리 `(B, S, D)` | `(B, K, D)` | cross-attention ×1 |
| `head` | `(B, K, D)` | `(B, K, 8)` | Linear |
| `cvae_encoder` | `[CLS, state, action 시퀀스]` | `mu, logvar (B, 32)` | 학습 때만 사용. 추론 때는 z = 0 |

  → 구현 기준으로 보충하면 다음과 같다.
    - S = 2 + 160 = 162다.
    - decoder 층은 DETR과 같이 self-attn + cross-attn + FFN이다 (×1).
    - backbone 입력은 ImageNet 정규화된 float이고, pos는 (1, N, D)다.
    - 정확한 signature는 `HANDOFF.md` 6절에 있다.
- [x] 모양 단위 테스트, 더미 입력으로 `forward`와 `predict_chunk` 동작 확인
  → `tests/test_policy.py` 20개. 모양, 패딩 무시, 역정규화, 더미 encoder/decoder를 config 문자열로 교체, 금지 모듈 없음,
    활성화/정규화 전부 팩토리 경유, attention·ResNet이 torch 구현과 같음, obs_to_batch = 데이터 샘플,
    train/eval 스모크, spiking_act import 실패 시 ANN 유지.
- [x] `v0.1-interface` 태그 + `HANDOFF.md` 초안
  → HANDOFF는 팀원 기준으로 작성했다: 설치, 데이터 압축 파일(sha256), batch/Policy/모듈 경계, 등록 예시, 규칙, 에너지 비교 규칙, 정밀도.
    데이터 압축 파일은 `dist/snn-act_episodes_v0.1.tar` (1,903,667,200 B, sha256 `8ab1a93b…f0a6`)다.

### 4-2. 학습
기본 하이퍼파라미터 (`configs/act.yaml`):

| 항목 | 값 | 비고 |
|---|---|---|
| hidden_dim / heads / feedforward | 512 / 8 / 3200 | 원 논문 값 |
| encoder / decoder layers | 4 / 1 | 원 구현은 decoder 7로 설정돼 있지만 실제로는 첫 층만 쓰인다 |
| latent_dim | 32 | |
| chunk_size K | 40 | 20 Hz에서 2초 (원 논문: 50 Hz에서 100) |
| loss | L1 + 10 · KL | |
| optimizer | AdamW, lr 1e-5 (backbone도 1e-5), weight decay 1e-4 | |
| batch | 8 | |
| backbone | ResNet18 ImageNet 사전학습, BatchNorm 고정 | |
| 학습량 | 30k step부터 시작, 5k마다 체크포인트 | val L1과 롤아웃으로 선택 |

→ **실제 본 학습 (2026-12-09)**: act.yaml은 그대로 두고 CLI로 `--steps 100000 --ckpt-every 10000`
(val은 act.yaml 그대로 1k마다). 체크포인트는 롤아웃(dev 시드, v1.0은 20개, v1.1부터 100개)으로 고른다 (Phase 5).

- 데이터 (Phase 3에서 정함): `train.py --num-episodes {50,100,200}` = `data.dataset.make_datasets(K, N)` (train[:N], val 20개 고정).
  정규화 통계는 항상 `data/dataset_stats.json` (train 200개 기준, N과 무관). batch는 원시값이므로 정책의 `forward`와
  `predict_chunk`가 같은 `Normalizer` / `images_to_float`로 내부에서 정규화한다.
- [x] 한 에피소드 과적합 테스트: L1이 0 근처로 떨어지는지
  → `train.py --num-episodes 1 --steps 10000` (seed 0, act.yaml 그대로, 약 3분).
    - train L1(정규화, dropout 포함) 0.41 → 0.031.
    - 추론 경로(z = 0) L1 0.032 (팔 0.0065 rad).
    - `eval.py --seeds 0` 롤아웃 **성공** (179 step, 최종 xy 3.9 mm).
- [x] 전체 학습, train/val 곡선 저장
  → 6개 실행, 모두 100k step 완료 (2026-12-09, RTX 5090, 2개씩 동시 실행, 실행당 약 50~59분).
    - 본 학습 `runs/act_n200_s{0,1,2}` (200 ep, seed 0/1/2), 데이터 양 `runs/act_n{50,100}_s0`,
      작은 ANN `runs/act_small_n200_s0` (`configs/act_small.yaml`: D 256, ff 1024).
    - 곡선: `runs/<실행>/metrics.jsonl`, 그림 `runs/<실행>/ckpt_selection.png` (dev 성공률 + val `l1_infer`).
    - seed 0 val `l1_infer` (정규화): 10k 0.090 → 50k 0.062 → 100k 0.058 (최저 0.054 @ 90k). 70k 이후 0.054~0.063에서 평탄.
      200 ep 3개 seed 모두 100k에서 0.057~0.062. 50 ep는 0.087, 100 ep는 0.071에서 평탄 (데이터가 적을수록 높음).
- [x] 모듈별 파라미터 수와 FLOPs 표. 팀원이 어느 모듈을 바꿀지 정하는 근거가 된다.
  → ~~`fvcore` 또는 `thop`~~ torch 내장 `FlopCounterMode`를 썼다 (`tools/profile_modules.py`, 의존성 추가 없음).
    추론 8.88 GMAC 중 backbone 64%, encoder 33%다. 표는 `HANDOFF.md` 7절에 있다.

**완료 기준**
- [x] 단위 테스트 통과, 과적합 테스트 통과, val L1이 수렴. → `pytest -q` 49 passed, val `l1_infer`가 60k 이후 평탄 (위).
- [x] 모듈별 FLOPs 표를 `HANDOFF.md`에 기록. (7절, 작은 ANN 포함)

> 프롬프트 (4-1): `PLAN.md의 Phase 4-1을 수행해. CLAUDE.md의 코드 작성 원칙(직접 구현한 attention, make_activation, registry)을 지켜.`
> 프롬프트 (4-2): `PLAN.md의 Phase 4-2를 수행해. 먼저 과적합 테스트를 통과시키고 나서 전체 학습을 돌려.`

---

## Phase 5. 평가 (`eval.py`)
- [x] `python eval.py --policy <name> --ckpt <path>` (공식 100 에피소드) / `--seed-set dev` (체크포인트 선택용 dev 100 에피소드, v1.0은 20)
  → 4-1에서 구현, Phase 5에서 보강: `--seed-set`, 실패 유형 분류 (`failure_type`: grasp / drop / place / timeout),
    `--save-success N`, `--save-fail-per-type N`. 6개 실행의 선택된 체크포인트를 공식 100 에피소드로 평가했다.
  - 시드는 `configs/eval_seeds.json` (수집 시드 0~99999와 겹치지 않음). **(2026-12-09 보강)** 두 집합으로 나눈다.
    - 공식 `seeds` 100000~100099: **공식 평가 = 앞 100개** (`configs/eval.yaml` `official_episodes: 100`). 최종 보고에만 쓴다.
      이전의 공식 50개(100000~100049)는 이 100개의 앞부분이다.
    - dev `dev_seeds` 200000~200099 (100개, v1.0은 앞 20개): 체크포인트 선택과 설정 결정용. 공식 시드는 선택에 쓰지 않는다.
  - 실행 방식 (config, ANN/SNN 공통): `exec_horizon = 20` (chunk 40개 중 20개 실행 후 재추론), temporal ensembling 꺼짐
  - 출력 `results.json`: 성공률, 에피소드별 성공/길이/**forward 횟수**, 설정 전체
  - `results.json`에 에피소드별 **최종 큐브-목표 xy 거리**를 기록하고, 성공률을 두 기준으로 보고한다:
    **3 cm 기준(공식, env 성공 판정)**과 **1.5 cm 기준(참고)**. 1.5 cm 기준 = 공식 성공 + 종료 시점의 최종 큐브-목표
    xy 거리 ≤ 1.5 cm (성공 시 에피소드가 끝나므로 종료 시점 거리로 본다). 전문가는 데이터 220개에서 최종 거리 최대 3.2 mm였다.
    (Phase 2 허용 오차 실험: 파지가 닫힘 수직 축으로 25 mm 어긋나도 3 cm 기준으로는 성공하므로 참고 기준을 같이 둔다.)
  - `--save-video N`: 앞의 N개 에피소드 동영상
  - `--dump-obs N`: 정책 입력 배치 N개를 `.pt`로 저장 (팀원의 에너지 측정용 실제 입력)
- [x] 체크포인트 선택: 저장된 체크포인트들을 **dev 시드 20개**로 훑어 성공률(동률이면 최종 xy 거리 중앙값)로 고르고, (v1.0 규칙. v1.1 규칙은 6-2절)
  고른 체크포인트 하나만 **공식 시드 100개**로 평가해 보고한다 (공식 결과를 보고 체크포인트를 다시 고르지 않는다).
  → `tools/select_ckpt.py` (10k 간격 10개 x 6개 실행 = 60개 dev 평가). 선택: seed 0 70k, seed 1 80k, seed 2 **10k**,
    50 ep 30k, 100 ep 80k, 작은 ANN 100k. dev 20개는 거의 포화(대부분 95~100%)라 선택이 잡음에 민감하다.
    seed 2는 10k가 dev 100%로 뽑혀 공식 92%가 나왔다 (보고서 4절). 규칙대로 다시 고르지 않았다.
- [x] README의 결과 표와 진행 상황을 갱신한다 (`README.md` 2절, 6절)

**완료 기준**
- [x] 공식 평가 시드 100개에서 성공률 80% 이상. 못 미치면 원인 분석 후 조치 (데이터 200개로 증량, 학습량 증가, chunk/exec_horizon 조정 순).
  → **본 학습 seed 0 (70k): 3 cm 99%, 1.5 cm 89%**, xy 거리 중앙값 6.5 mm, 에피소드당 forward 9.96회.
    seed 3개: 3 cm 평균 96.3% [92, 99], 1.5 cm 83.7% [70, 92]. 50 ep만 78%로 80% 미만이다.
- [x] `results.json`과 동영상 3개. → `runs/<실행>/eval_official/` (성공 3개 + 실패 유형별 1개)

> 프롬프트: `PLAN.md의 Phase 5를 수행해. 성공률이 80%에 못 미치면 실패 동영상을 보고 원인을 분석한 뒤 조치안을 제안해줘. 조치는 내가 승인하면 진행해.`

---

## Phase 6. 인계 정리 (`HANDOFF.md`)
- [x] 태그 `v1.0-act-baseline`
- [x] 포함 내용 (HANDOFF.md 13~14절, 인계 파일 `dist/snn-act_act_baseline_v1.0.tar`)
  - 데이터 위치, `dataset_stats.json`, `splits.json`, 인터페이스 버전
  - ACT 체크포인트, `results.json`, 모듈별 FLOPs 표
  - 재현 명령 (수집, 학습, 평가)
  - 팀원 작업 규칙: `policy/spiking_act/`와 `energy/`만 수정, registry에 `spiking_*` 이름으로 등록, `reset()`에서 뉴런 상태 초기화, 타임스텝 T는 config로
  - 에너지 비교 규칙: ANN과 SNN을 **같은 추정기**로, `--dump-obs`로 뽑은 실제 관측값을 입력으로, 결과는 (forward 1회 에너지) × (에피소드당 forward 횟수)로 환산. 추정기 종류, 연산당 비용, T, 발화율을 함께 보고.
- [x] (선택) 공정한 비교를 위한 작은 ANN: hidden 256 / feedforward 1024 설정으로 한 번 더 학습해 성공률과 FLOPs 기록
  → 3 cm 98%, 1.5 cm 90%, **6.28 GMAC/forward** (기본 8.88의 71%). backbone(5.66 G)이 그대로라 연산의 90%가 backbone이다.
- [x] README의 결과 표와 진행 상황을 갱신한다 (`README.md` 2절, 6절, 태그 `v1.0-act-baseline`)

### 6-2. 기준선 보강 (`v1.1-act-baseline`, 2026-12-11)
- [x] 체크포인트 선택 규칙 변경 (v1.0 보고서 4.3절 a + b)
  - dev 시드 20 → **100개** (200000~200099, 앞 20개는 그대로)
  - 순위: dev 3 cm → **1.5 cm** → xy 거리 중앙값 → 앞 step
  → `configs/eval_seeds.json`, `tools/select_ckpt.py` (`rank_key`, 옛 dev 결과 재사용 차단), 테스트 `test_select_ckpt_rank_rule`
- [x] 기존 6개 실행을 새 규칙으로 다시 선택. 선택이 바뀐 실행만 공식 평가를 다시 하고, 옛 결과는 `archive_v1.0*` 폴더에 보존
  → 바뀐 실행 4개 (본 seed 2 10k → 70k, 50 ep 30k → 100k, 100 ep 80k → 100k, 작은 seed 0 100k → 30k).
    옛 dev/공식 결과는 `runs/<실행>/archive_v1.0_dev20/`에 있다.
- [x] 작은 ANN seed 1, 2 학습 (200 ep, 100k step) → 선택 → 공식 평가. 작은 ANN seed 3개 평균과 범위
  → **3 cm 96.3% [95, 97], 1.5 cm 85.7% [79, 90], 288 mJ/에피소드** (본 ANN seed 3개: 97.3% [95, 99], 404 mJ)
- [x] 영역별 성공률: 파지 yaw가 기준 yaw에서 35° 이상 떨어진 시드(hard)와 나머지(easy)
  → `eval.py` (`grasp_yaw_offset_deg`, `region`, `region_hard/easy`), `tools/summarize_runs.py`, HANDOFF 13.2절.
    공식 100개 중 hard 28개. 본 ANN 3 seed의 hard 3 cm 91.7% / easy 99.5%다.
- [x] SNN 판정 기준을 결과를 보기 전에 정한다 (아래, 작은 ANN seed 1, 2 학습 중에 기록)
- [x] HANDOFF SNN 교체 안내: 작은 ANN에서 backbone 90%, 주 목표는 backbone (HANDOFF 8.0절, 모듈별 MAC과 mJ/forward)
- [x] 인계 파일 다시 만들기: 본 ANN, 작은 ANN 대표 체크포인트 + 각각의 obs_dump.pt, 공식 results.json, 선택 곡선
  → `dist/snn-act_act_baseline_v1.1.tar` (HANDOFF 14절)

**SNN 판정 기준 (결과를 보기 전에 정한 기준, 2026-12-10)** — README 6절과 같은 내용

작은 ANN seed 1, 2의 결과와 SNN 결과를 보기 전에 정했다. 결과를 본 뒤 바꾸지 않는다.
- **비교 기준**: 작은 ANN (`configs/act_small.yaml`, hidden 256 / feedforward 1024, 200 ep, 100k step), **seed 3개 (0, 1, 2) 평균**.
- **성공률 유지**: SNN의 공식 3 cm 성공률이 작은 ANN 평균보다 **5%p 이상 낮지 않을 것** (SNN ≥ 작은 ANN 평균 − 5%p).
- **에너지**: 같은 추정 방식(4.6 pJ/MAC, 0.9 pJ/AC, conv/linear/attention matmul만, 같은 `obs_dump.pt` 입력)으로 잰
  **에피소드당 추정 에너지가 작은 ANN보다 낮을 것**.
- 두 조건을 모두 만족하면 "성공률을 유지하면서 에너지를 줄였다"고 판정한다.
- **참고 지표** (판정에 쓰지 않고 함께 보고): 1.5 cm 성공률, 최종 xy 거리 중앙값, 영역별(hard / easy) 3 cm / 1.5 cm 성공률.
- 절차는 ANN과 같다:
  - 체크포인트는 dev 시드 100개로 고른다 (`tools/select_ckpt.py`).
  - 공식 시드 100개는 고른 체크포인트 하나에만 쓴다.
  - SNN seed 수가 3개보다 적으면 그 사실을 함께 적는다.

### 6-3. 선택 규칙 고정 (`v1.2-act-baseline`, 2026-12-11)
- [x] 선택 규칙 최종 수정 (v1.1 보고서 7절 1번의 첫째 안)
  - 후보: dev 3 cm 성공률이 그 실행의 최고값에서 2%p 이내(포함)인 체크포인트 (최고값 기준 한 번만, 쌍 비교 아님)
  - 후보 중 1.5 cm 최대 → xy 거리 중앙값 최소 → 앞 step
  → `tools/select_ckpt.py` (`candidates`, `select`, `TOL_3CM`), 테스트 `test_select_ckpt_rank_rule`,
    `test_select_ckpt_regression_small_s0` (작은 ANN seed 0 dev 100 표 고정 입력 → 80k)
- [x] 캐시된 dev 100 결과로 8개 실행 재선택 (학습·dev 재평가 없음, 공식 시드는 선택에 쓰지 않음)
  → 바뀐 실행 2개: **본 ANN seed 0 70k → 90k** (공식 99/89 → 98/89), **작은 ANN seed 0 30k → 80k** (97/79 → 96/92).
    나머지 6개는 그대로. v1.1 결과는 `runs/<실행>/archive_v1.1/`.
- [x] 요약 표, 영역별 표, SNN 판정 기준 수치 재계산. **판정 규칙은 그대로, 수치만 다시 계산**
  → 작은 ANN seed 3개 3 cm **96.0% [95, 97]**, 1.5 cm 90.0% [88, 92], **288 mJ/에피소드** (287.9) → SNN 기준 **91.0% 이상**, 288 mJ 미만.
    본 ANN seed 3개 97.0% [95, 98], 402 mJ.
- [x] 인계 파일 v1.2 (대표 체크포인트 2개 모두 바뀜) → `dist/snn-act_act_baseline_v1.2.tar` (HANDOFF 14절)
- [x] 규칙 변경 이력(v1.0 → v1.1 → v1.2)을 HANDOFF 9절, README 6절에 기록.
  **이 규칙은 v1.2에서 고정한다. SNN 결과를 본 뒤에는 바꾸지 않는다.**

**SNN 판정 기준 수치 (v1.2 재계산)**: 위 6-2의 규칙 그대로, 비교 기준 수치만 바뀌었다.
작은 ANN 평균 3 cm 96.3% → 96.0% (기준 91.3% → **91.0%**), 에너지 288 mJ (288.3 → 287.9).

> 프롬프트: `PLAN.md의 Phase 6을 수행해. HANDOFF.md는 이 저장소를 처음 보는 팀원이 그것만 읽고 Spiking ACT 작업을 시작할 수 있게 써줘.`
