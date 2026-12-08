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
- [x] submodule 추가 후 commit `d8344c0dbe7a00208d0301111523dde65efc174a`로 고정 (staged, 아직 commit 안 함)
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
- [ ] 베이스 고정: `floating_base` freejoint 제거(또는 world에 weld). 5초간 시뮬레이션해도 베이스가 움직이지 않아야 한다.
- [ ] 고정 자세: `lift_joint = -0.30`, 휠/머리/왼팔/왼 그리퍼는 고정 ctrl. 왼팔은 테이블과 카메라 시야를 가리지 않는 자세로.
- [ ] 테이블: 상판 z ≈ 0.78 (config). 로봇 베이스/리프트와 충돌하지 않는 위치.
- [ ] 큐브: 한 변 4 cm, 질량 약 50 g, freejoint, 눈에 띄는 색(빨강). 마찰은 파지가 되는 값으로 조정.
- [ ] 목표 지점: 테이블 위 평평한 색 패치(초록, 충돌 없음, 반지름 4 cm 정도).
- [ ] EE site `tcp_r`: `arm_r_link7` 좌표계 `(0, 0, -0.19)` 근방. 손가락 패드 중앙이 되도록 실제 형상으로 보정.
- [ ] 카메라 2대
  - `wrist`: `arm_r_link7`에 부착. 그리퍼 끝과 그 아래 테이블이 함께 보이도록 위치/각도 조정.
  - `third`: world 고정. 로봇 정면 대각선 위에서 테이블 전체, 큐브, 목표, 오른팔이 보이도록.
  - 해상도 320×240 (`<visual><global offwidth/offheight>` 설정 포함).
- [ ] home 자세: 오른팔이 테이블 위에서 팔꿈치를 굽힌 준비 자세. keyframe 또는 config로 저장.

### 환경 API
```python
env = PickPlaceEnv(cfg, render=True)
obs = env.reset(seed: int)                       # 큐브/목표 위치는 seed로 결정
obs, done, info = env.step(action: np.ndarray)   # (8,), 20 Hz, 내부에서 25 substep
env.is_success() -> bool
info: {"success", "cube_pos", "target_pos", "step"}
```
- 랜덤화 (config): 큐브 xy (x 0.35~0.48, y -0.35~-0.10), 큐브 yaw ±45°, 목표 xy (같은 영역, 큐브와 10 cm 이상 떨어지게).
- 성공 판정: 큐브 중심과 목표의 xy 거리 < 3 cm, 큐브가 테이블 위에 놓임, 그리퍼가 열려 있고 큐브와 접촉 없음, 이 상태가 10 step 유지.
- `action`은 클리핑 후 ctrl에 기록: 팔 7개는 ctrlrange, 그리퍼는 `1.1 * clip(a, 0, 1)`.

**완료 기준**
- `python -m sim.demo --save-images out/`가 reset 직후의 wrist/third 이미지를 저장하고, 두 이미지 모두에 큐브가 보인다 (wrist는 home 자세에서 안 보여도 되지만 pre-grasp 자세에서는 보여야 한다).
- 베이스 드리프트 테스트, 그리퍼 개폐 방향 테스트(0=열림), obs/action 모양과 dtype 테스트가 `pytest`로 통과한다.
- `tools/reach_scan.py` 결과와 충돌 검사를 근거로 테이블 높이, lift 값, 큐브 생성 영역을 확정해 `configs/task.yaml`에 기록한다.

> 프롬프트: `PLAN.md의 Phase 1을 수행해. 카메라 시야는 이미지를 저장해서 직접 확인하고, 내가 볼 수 있게 out/에 남겨줘.`

---

## Phase 2. IK와 스크립트 전문가 (`sim/ik.py`, `sim/expert.py`)
- [ ] IK: 오른팔 7 DoF만 사용하는 damped least squares. 위치 + 자세(그리퍼 수직 아래, yaw는 큐브 yaw에 맞춤) 오차. 관절 한계 클리핑. `mj_jac`으로 `tcp_r` 자코비안 계산. 실제 시뮬레이션 상태를 건드리지 않도록 별도 `MjData`에서 계산.
- [ ] 전문가: Cartesian waypoint 상태 기계
  `home → 큐브 위(+10 cm) → 하강 → 닫기(대기) → 들어올리기 → 목표 위 → 하강 → 열기(대기) → 후퇴 → home`
  - waypoint 사이는 속도 제한을 둔 보간. 한 에피소드가 대략 150~250 step.
  - 매 제어 step마다 `action = [IK로 구한 관절 목표 7개, 그리퍼 명령]`을 반환. **기록되는 action은 측정값이 아니라 이 목표값**이다.
  - 다양성: waypoint 높이/속도/대기 시간에 작은 난수, 접근 중 xy에 ±5 mm 노이즈. (한 가지 궤적만 외우지 않도록)
- [ ] 파지가 불안정할 때의 대응 순서: (1) 큐브/손가락 마찰과 `condim` 조정 → (2) 닫기 대기 시간, 그리퍼 명령값 조정 → (3) 손가락 끝에 box 패드 geom 추가.

**완료 기준**
- 무작위 시드 50개에서 전문가 성공률 90% 이상 (헤드리스).
- 성공/실패 에피소드 각 1개 이상의 third-view 동영상을 `out/`에 저장.
- 실패 원인(도달 불가, 미끄러짐 등)을 유형별로 세어 보고.

> 프롬프트: `PLAN.md의 Phase 2를 수행해. 성공률 90%를 못 넘으면 실패 유형을 분석해서 고치고, 고친 내용을 요약해줘.`

---

## Phase 3. 자동 수집 파이프라인 (`data/`)

### 에피소드 파일 `data/episodes/episode_{id:06d}.hdf5`
| 경로 | 모양 | dtype | 내용 |
|---|---|---|---|
| `/observations/qpos` | (T, 8) | float32 | 팔 7 + 그리퍼(0~1) |
| `/observations/qvel` | (T, 8) | float32 | 팔 7 + 그리퍼 관절 속도 (입력에는 안 쓰지만 저장) |
| `/observations/images/wrist` | (T, 240, 320, 3) | uint8 | gzip, 프레임 단위 chunk |
| `/observations/images/third` | (T, 240, 320, 3) | uint8 | 〃 |
| `/action` | (T, 8) | float32 | step t에서 명령한 목표 |
| attrs | | | `seed`, `success`, `cube_pos`, `target_pos`, `control_hz`, `interface_version`, `menagerie_commit` |

`obs[t]`를 보고 `action[t]`를 낸 쌍이 같은 인덱스에 들어간다.

- [ ] `data/collect.py`: `--num N --workers W --start-seed S`. 워커마다 env를 따로 만들고, **성공한 에피소드만** 저장. 실패 시드는 로그에 남긴다. 중단 후 재개 가능.
- [ ] `data/validate.py`: 모양/dtype, NaN, action이 ctrlrange 안인지, 길이 분포, 큐브/목표 위치 분포 요약, 무작위 프레임 썸네일 시트 저장.
- [ ] `data/replay.py`: 저장된 seed로 reset 후 기록된 action을 그대로 재생했을 때 성공하는지 확인 (action 의미와 결정성 검증).
- [ ] `dataset_stats.json`: qpos, action의 mean/std (train 분할만으로 계산). `splits.json`: train 90% / val 10% 에피소드 id.
- [ ] `data/dataset.py`: 에피소드에서 임의 시점 t를 뽑아 `state[t]`, `images[t]`, `action[t : t+K]`(끝은 패딩 + `is_pad` 마스크)를 반환. 이미지 float 변환과 ImageNet 정규화 포함.

**완료 기준**
- 성공 에피소드 100개 수집 (부족하면 200까지 늘릴 수 있게 재개 가능).
- `validate` 통과, `replay` 성공률 95% 이상.
- 전체 용량과 수집 소요 시간 보고.

> 프롬프트: `PLAN.md의 Phase 3을 수행해. 먼저 5개만 수집해서 validate와 replay를 통과시킨 다음 100개를 수집해.`

---

## Phase 4. ACT 구현과 학습 (`policy/act/`, `train.py`)

### 4-1. 뼈대 (팀원 인계 1차 대상)
- [ ] `policy/base.py`의 `Policy`, `policy/registry.py`, `policy/common.py`(`make_activation`, 위치 임베딩)
- [ ] 모듈 경계와 텐서 모양 (B=배치, D=hidden_dim, K=chunk_size, S=토큰 수)

| 모듈 | 입력 | 출력 | 비고 |
|---|---|---|---|
| `backbone` | 이미지 `(B, 2, 3, 240, 320)` | 토큰 `(B, 2·h·w, D)` + 위치 임베딩 | ResNet18, 카메라 간 가중치 공유, 1×1 conv로 D 차원. h·w = 8·10 |
| `encoder` | `[z 토큰, state 토큰, 이미지 토큰]` `(B, S, D)` | `(B, S, D)` | self-attention ×4 |
| `decoder` | 쿼리 `(K, D)` + 메모리 `(B, S, D)` | `(B, K, D)` | cross-attention ×1 |
| `head` | `(B, K, D)` | `(B, K, 8)` | Linear |
| `cvae_encoder` | `[CLS, state, action 시퀀스]` | `mu, logvar (B, 32)` | 학습 때만 사용. 추론 때는 z = 0 |

- [ ] 모양 단위 테스트, 더미 입력으로 `forward`와 `predict_chunk` 동작 확인
- [ ] `v0.1-interface` 태그 + `HANDOFF.md` 초안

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

- [ ] 한 에피소드 과적합 테스트: L1이 0 근처로 떨어지는지
- [ ] 전체 학습, train/val 곡선 저장
- [ ] 모듈별 파라미터 수와 FLOPs 표 (`fvcore` 또는 `thop`). 팀원이 어느 모듈을 바꿀지 정하는 근거가 된다.

**완료 기준**
- 단위 테스트 통과, 과적합 테스트 통과, val L1이 수렴.
- 모듈별 FLOPs 표를 `HANDOFF.md`에 기록.

> 프롬프트 (4-1): `PLAN.md의 Phase 4-1을 수행해. CLAUDE.md의 코드 작성 원칙(직접 구현한 attention, make_activation, registry)을 지켜.`
> 프롬프트 (4-2): `PLAN.md의 Phase 4-2를 수행해. 먼저 과적합 테스트를 통과시키고 나서 전체 학습을 돌려.`

---

## Phase 5. 평가 (`eval.py`)
- [ ] `python eval.py --policy <name> --ckpt <path> --episodes 50`
  - 시드는 `configs/eval_seeds.json` (100000부터, 수집 시드와 겹치지 않음)
  - 실행 방식 (config, ANN/SNN 공통): `exec_horizon = 20` (chunk 40개 중 20개 실행 후 재추론), temporal ensembling 꺼짐
  - 출력 `results.json`: 성공률, 에피소드별 성공/길이/**forward 횟수**, 설정 전체
  - `--save-video N`: 앞의 N개 에피소드 동영상
  - `--dump-obs N`: 정책 입력 배치 N개를 `.pt`로 저장 (팀원의 에너지 측정용 실제 입력)
- [ ] 체크포인트 선택: 저장된 체크포인트들을 20 에피소드로 훑고, 최고 체크포인트를 50 에피소드로 확정

**완료 기준**
- 평가 시드 50개에서 성공률 80% 이상. 못 미치면 원인 분석 후 조치 (데이터 200개로 증량, 학습량 증가, chunk/exec_horizon 조정 순).
- `results.json`과 동영상 3개.

> 프롬프트: `PLAN.md의 Phase 5를 수행해. 성공률이 80%에 못 미치면 실패 동영상을 보고 원인을 분석한 뒤 조치안을 제안해줘. 조치는 내가 승인하면 진행해.`

---

## Phase 6. 인계 정리 (`HANDOFF.md`)
- [ ] 태그 `v1.0-act-baseline`
- [ ] 포함 내용
  - 데이터 위치, `dataset_stats.json`, `splits.json`, 인터페이스 버전
  - ACT 체크포인트, `results.json`, 모듈별 FLOPs 표
  - 재현 명령 (수집, 학습, 평가)
  - 팀원 작업 규칙: `policy/spiking_act/`와 `energy/`만 수정, registry에 `spiking_*` 이름으로 등록, `reset()`에서 뉴런 상태 초기화, 타임스텝 T는 config로
  - 에너지 비교 규칙: ANN과 SNN을 **같은 추정기**로, `--dump-obs`로 뽑은 실제 관측값을 입력으로, 결과는 (forward 1회 에너지) × (에피소드당 forward 횟수)로 환산. 추정기 종류, 연산당 비용, T, 발화율을 함께 보고.
- [ ] (선택) 공정한 비교를 위한 작은 ANN: hidden 256 / feedforward 1024 설정으로 한 번 더 학습해 성공률과 FLOPs 기록

> 프롬프트: `PLAN.md의 Phase 6을 수행해. HANDOFF.md는 이 저장소를 처음 보는 팀원이 그것만 읽고 Spiking ACT 작업을 시작할 수 있게 써줘.`
