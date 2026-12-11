# snn-act: ACT baseline + Spiking ACT (텀프로젝트)

## 프로젝트 한 줄 요약
MuJoCo에서 ROBOTIS AI Worker(FFW-SG2)의 오른팔로 테이블 위 큐브를 pick-and-place 하는 과제를
ACT(Action Chunking with Transformers)로 학습하고, 일부 모듈을 SNN으로 교체한 Spiking ACT와
**성공률 대 추정 추론 에너지**를 비교한다.

- 담당 A (이 저장소의 1차 작업): 시뮬레이션 환경, 자동 데이터 수집, ANN ACT, 평가 스크립트
- 담당 B (팀원): `policy/spiking_act/`, `energy/` (SpikingJelly 사용)
- 단계별 작업과 완료 기준은 `PLAN.md`에 있다. 작업 전 반드시 읽을 것.

## 절대 규칙 (인터페이스 계약)
아래 항목은 A와 B가 병렬로 일하기 위한 계약이다. 바꿔야 하면 먼저 사용자에게 묻고,
바꿨다면 `INTERFACE_VERSION`을 올리고 `HANDOFF.md`에 기록한다.

1. **관측** `obs: dict`
   - `obs["state"]`: float32 `(8,)` = 오른팔 관절각 7개(rad) + 그리퍼 개폐(0=열림, 1=닫힘)
   - `obs["images"]["wrist"]`, `obs["images"]["third"]`: uint8 `(240, 320, 3)` RGB
2. **행동** `action`: float32 `(8,)` = 오른팔 관절 **목표** 위치 7개(rad, 절대값) + 그리퍼 명령 [0, 1]
3. **제어 주기** 20 Hz (물리 timestep 0.002 s × 25 substep = 0.05 s). 에피소드 최대 300 step (15 s)
4. **데이터셋** 에피소드당 HDF5 1개. 스키마는 `PLAN.md` Phase 3. 정규화 통계 `dataset_stats.json`과
   분할 `splits.json`은 한 번 만들면 ANN/SNN이 **같은 파일**을 쓴다.
5. **정책 인터페이스** `policy/base.py`의 `Policy`
   - `forward(batch) -> dict` (학습용, `loss` 키 필수)
   - `predict_chunk(obs_batch) -> Tensor (B, K, 8)` (정규화/역정규화는 정책 내부에서 처리)
   - `reset()` (에피소드 시작 시 호출. ANN은 no-op, SNN은 뉴런 상태 초기화)
6. **평가** `eval.py`는 정책 종류와 무관하게 동일한 시드 목록, 동일한 실행 방식(`exec_horizon`,
   temporal ensembling 여부)을 쓴다. 에피소드당 forward 횟수를 반드시 기록한다.

## 코드 작성 원칙
- ACT는 **교체 가능한 모듈 4개**로 나눈다: `backbone`, `encoder`, `decoder`, `head`
  (+ 학습 전용 `cvae_encoder`). 각 모듈은 `policy/registry.py`의 `build_*`로 생성하고 config의
  문자열로 선택한다. 모듈 사이 텐서 모양은 `PLAN.md` Phase 4의 표를 따른다.
- `nn.MultiheadAttention`, `nn.TransformerEncoderLayer`, `nn.TransformerDecoderLayer`를 **쓰지 않는다.**
  attention은 q/k/v `nn.Linear` + matmul + softmax로 직접 구현한다. (팀원이 중간에 스파이킹 뉴런을
  끼워 넣어야 하기 때문)
- 모든 활성화 함수는 `policy/common.py`의 `make_activation(cfg)`를 통해 만든다. (ReLU ↔ LIF 교체 지점)
- 공유 파일(`sim/`, `data/`, `eval.py`, `policy/base.py`, `configs/task.yaml`, `configs/eval.yaml`)은 정책 구현 때문에
  수정하지 않는다. SNN 코드는 `policy/spiking_act/`와 `energy/` 안에만 둔다.
- 설정은 `configs/*.yaml`, 난수는 전부 시드로 재현 가능하게. 학습 시드와 평가 시드는 겹치지 않는다
  (수집: 0 ~ 99999, 평가: 100000 이상).
- 실험 산출물(`data/episodes/`, `runs/`, `*.hdf5`, `*.pt`, 동영상)은 git에 올리지 않는다.
- 각 Phase가 끝나면 `PLAN.md`의 체크박스를 갱신하고, 완료 기준을 실제로 실행해 확인한 결과만 적는다.
  실행하지 못한 검증은 "미검증"이라고 적는다.

## 환경
- Python 3.10+, `mujoco>=3.2` (MjSpec 사용; 4.1.0에서 모델 로드 확인), `torch`, `torchvision`,
  `h5py`, `numpy`, `pyyaml`, `imageio[ffmpeg]`, `tqdm`, `pytest`
- 헤드리스 렌더링: `MUJOCO_GL=egl` (안 되면 `osmesa`)
- 로봇 모델: `third_party/robotis_mujoco_menagerie` (git submodule,
  commit `d8344c0dbe7a00208d0301111523dde65efc174a`, Apache-2.0).
  원본 XML은 수정하지 않고 `sim/scene_builder.py`에서 MjSpec으로 불러와 가공한다.

## SG2 MuJoCo 모델에서 확인된 사실 (2026-12-09, 위 commit, mujoco 4.1.0)
- 파일: `robotis_ffw/ffw_sg2.xml` (+ 바닥만 있는 `scene_ffw_sg2.xml`)
- nq 38 / nv 37 / nu 25, timestep 0.002, integrator implicitfast, cone elliptic, impratio 10
- **카메라, site, keyframe이 하나도 없다.** 전부 직접 추가해야 한다. (Phase 1에서 `tcp_r`, `wrist`, `third` 추가)
- 베이스가 freejoint `floating_base`이고, 원본은 `base_link`를 **z = 0.15에 둔다 (바퀴 아랫면 z 0.147, 바닥에서 15 cm 뜸)**.
  이 저장소의 장면은 freejoint를 **삭제**하고 `base_link`를 **z = 0 (바닥)** 에 둔다. 바퀴 geom 충돌은 끈다
  (바닥에 3 mm 파묻히므로). 가공 후 nq 38 / nv 37 / nu 25 (freejoint 대신 큐브 freejoint).
  아래 수치는 모두 **바닥 기준**이다. 원본 XML(z 0.15) 기준 수치를 바닥 기준으로 바꾸려면 lift에 +0.15.
- 오른팔: 관절 `arm_r_joint1` ~ `arm_r_joint7`, 같은 이름의 position 액추에이터
  (kp 600, joint7만 200). 범위는 모델의 `jnt_range` / `ctrlrange`를 읽어 쓸 것.
  부호: j1(축 y) 음수 = 팔 앞으로, j2(축 x, 범위 [-3.14, 0]) 음수 = 바깥으로 벌림(0이 상한),
  j4(축 y) 음수 = 팔꿈치 앞으로 굽힘, j6(축 y, ±1.57) 음수 = 손목 앞으로. 전부 0이면 팔이 수직으로 늘어지고 그리퍼가 아래.
- 오른 그리퍼: 액추에이터 `gripper_r_joint1` 하나 (ctrlrange [0, 1.1] rad, kp 50, forcerange ±3.5).
  `gripper_r_joint2~4`는 equality로 따라 움직인다 (j2 = j3 = -j1, j4 = +j1).
  **0 rad = 완전히 열림(안쪽 간격 10.69 cm), 1.1 rad = 닫힘(간격 0.22 cm).**
  따라서 `ctrl = 1.1 * action[7]`, `state[7] = qpos(gripper_r_joint1) / 1.1`.
  힘 한계 때문에 약 0.79 rad/s로 움직인다: 완전히 닫는 데 약 1.5 s, 4 cm 파지 각까지 약 1 s.
- 손목 body `arm_r_link7`. 그리퍼는 link7의 **-z 방향**으로 뻗고, 손가락은 link7의 **y축 방향**으로 닫힌다.
  link7 +x 쪽 box geom (0.108, 0, -0.066)은 손목 카메라 하우징으로 보인다 (`wrist` 카메라를 여기 둠).
  안쪽 간격 4 cm (`gripper_r_joint1` = 0.7645 rad, action 0.695)에서 패드 안쪽 면은 link7 z -0.2207 ~ -0.1781,
  **TCP(`tcp_r`) = 패드 중앙 `(0, 0, -0.1994)`**. 손끝은 열림 -0.1945 → 4 cm 파지 -0.2207 → 완전 닫힘 -0.2229
  (닫히면서 약 2.6 cm 내려감). 완전 닫힘 손끝은 TCP보다 2.35 cm 아래. `tools/measure_gripper.py`로 재현.
  파지 TCP 높이 = 상판 + 33.5 mm → 완전히 닫아도 손끝이 상판 위 약 10 mm. 큐브(4 cm)를 쥔 상태에서 패드 안쪽 면은
  상판 위 12~55 mm, 큐브와 겹치는 높이 약 27.5 mm (`tools/grasp_clearance.py`).
- 그 외 관절: 스워브 휠 6개, `lift_joint`(범위 [-0.5, 0]), `head_joint1/2`, 왼팔 7 + 왼 그리퍼.
  이 과제에서는 전부 고정 목표값으로 유지한다.
- **액추에이터 처짐과 중력 보상** (`tools/actuator_sag.py`):
  - 원본 모델(gravcomp 없음)은 lift가 명령값보다 약 25~29 mm 내려가고 (ctrl 0, 4 s → -0.0259; frictionloss 100 /
    kp 10000 ≈ 1 cm라 자세·이력에 따라 수 mm 흔들림), 오른팔은 j1이 약 0.03 rad 처져 TCP가 23~29 mm 어긋난다.
  - 이 저장소의 장면은 `lift_link` 아래 body 전체(`arm_base_link`, head, 양팔, 양 그리퍼, 25개)에 **gravcomp = 1**을 준다
    (`robot.gravcomp_root`). 피드포워드 없이 IK 관절값을 그대로 명령해도 정지 후 TCP 오차 0.6 mm 이하(IK 허용오차 수준),
    관절 오차 4e-4 rad 이하, lift는 명령값 ±0.04 mm. 따라서 **lift 명령 = 실제 = -0.171**.
  - 이동 중에는 관절 damping 때문에 명령 대비 지연이 있다 (스크립트 전문가 기준 하강/상승 약 12 mm, 빠른 이동 최대 약 5 cm).
  - IK는 lift 등 팔 이외는 실제 qpos, 팔 관절은 **직전 명령값**에서 warm start (`sim/expert.py`).
- **손목 기구학**: j7 축은 수평이라 그리퍼 yaw를 혼자 돌리지 못한다. 파지 yaw가 기준(-60°)에서 멀면 (-15° ~ -25°)
  j5와 j7이 서로 반대로 약 1.5~2 rad 도는 손목 재배치가 필요하다. 전문가는 approach/home을 관절 공간 보간 +
  관절 최고 속도 1.0 rad/s로 처리한다 (Cartesian 직선이면 j5 변화가 경로 일부에 몰려 느려지거나 점프 판정에 걸림).
- 도달 범위와 장면 수치 (바닥 기준, 충돌 포함, `tools/scene_scan.py`): 테이블 0.70~0.78 x lift 0~-0.15 스캔 결과
  **상판 z 0.72, 실제 lift -0.171 (스캔 당시 gravcomp 없이 명령 -0.15), 큐브/목표 영역 x 0.35~0.48, y -0.42~-0.18,
  기준 yaw -60°** 에서 큐브 영역 x 큐브 yaw ±45° 전체가 충돌 없이, home에서 같은 IK branch로 연속 도달하고, 관절 한계 여유
  0.3 rad 이상. 현재 config(gravcomp, lift -0.171, 파지 TCP 상판 + 33.5 mm)로 재평가(`--check-config`): 80/80 충돌 없음·연속,
  여유 최소 0.322 rad (j6; j2 0.337, j5/j7 0.629 이상). 팔꿈치는 기준 자세에서 어깨보다 3.5 cm 아래, 최악 사례에서 1.6 cm
  위 (그리퍼 수직 + 이 높이에서는 관절 여유와 팔꿈치 높이가 상충; 팔꿈치 기준은 폐기됨).
  큐브 y를 -0.35~-0.10 (몸 쪽)으로 두면 j2가 상한 0에 붙어 여유 0.3을 만족하지 못한다.
  `tools/reach_scan.py`는 원본 XML(z 0.15) 기준의 순수 기구학 스캔이다.

## 자주 쓰는 명령 (구현 후 채울 것)
환경은 uv(`uv sync` 후 `uv run <명령>`) 또는 conda(`conda env create -f environment.yml`,
`conda activate snn-act`) 중 하나. 의존성은 `pyproject.toml`에서만 관리한다. 자세한 내용은 `HANDOFF.md`.
```
uv run python tools/inspect_model.py third_party/robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sg2.xml
python -m sim.demo --save-images out/          # 장면/카메라 확인 (reset, pre-grasp의 wrist/third)
python -m sim.demo --video out/collect_demo.mp4  # 스크립트 전문가 에피소드 영상 (wrist | third)
python tools/scene_scan.py --workers 16        # 테이블 x lift x 기준 yaw 스캔 (충돌 포함, 약 6분)
python tools/scene_scan.py --check-config      # config 값으로 80개 경우 재평가 (충돌, 연속, 관절 여유)
python tools/actuator_sag.py                   # 명령 대비 TCP/lift 오차 (gravcomp, 목표 TCP <= 2 mm, lift <= 1 mm)
python tools/third_camera.py [--search]        # third 카메라 조건 검사 (큐브 폭, 영역/그리퍼 화면 안) / 후보 탐색
python tools/measure_gripper.py                # 4 cm 파지 각, TCP, 손끝 높이
python tools/grasp_clearance.py                # 파지 높이 손끝-테이블 간격, 패드-큐브 겹침
python tools/expert_eval.py rate --seeds 1000-1049   # 전문가 성공률, 실패 유형, 성공 시점, action 매끄러움
python tools/expert_eval.py tolerance               # 파지 위치/yaw 오프셋별 성공률 (seed 2000~2049)
python tools/expert_eval.py videos                  # 성공 3개 + 실패 영상 (out/expert_*.mp4)
MUJOCO_GL=egl python -m data.collect --num 220 --workers 8   # 자동 수집 (seed 0~219, 약 30 s, 1.9 GB, 재개 가능)
python -m data.validate data/episodes          # 데이터 검증 + out/validate_*.png
python -m data.replay data/episodes            # 기록 action 재생 (결정성)
python -m data.prepare                         # splits.json / dataset_stats.json (한 번만, 이미 git에 있음)
python -m data.dataset bench                   # DataLoader 초당 샘플 수
python train.py --config configs/act.yaml [--num-episodes N] [--steps S] [--out runs/x]   # 과적합: --num-episodes 1 --steps 10000
python eval.py --policy act --ckpt runs/x/step_070000.pt [--save-success 3] [--save-fail-per-type 1] [--dump-obs 200]  # 공식 100개 (최종 보고만)
python eval.py --policy act --ckpt runs/x/step_010000.pt --seed-set dev   # dev 100개 (체크포인트 선택)
python tools/select_ckpt.py runs/x                 # step_*0000.pt 전부 dev 평가 -> ckpt_selection.{json,png}, selected.pt (규칙 v1.2 고정: 3 cm 최고-2%p 후보 중 1.5 cm)
python tools/summarize_runs.py                     # 실행별 요약 표 (HANDOFF.md 13절)
python eval.py --policy act --config configs/act.yaml --episodes 2   # 학습 안 된 정책으로 경로 확인
python eval.py --policy act --ckpt runs/x/last.pt --seeds 0         # 지정 시드 (비공식)
python tools/profile_modules.py [--ckpt ...]   # 모듈별 파라미터 / MAC / 활성화 원소 수 (HANDOFF.md 7절)
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime='2026-12-09 00:00:00Z' -cf dist/snn-act_episodes_v0.1.tar -C data episodes
pytest -q
```
