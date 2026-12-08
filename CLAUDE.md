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
- 공유 파일(`sim/`, `data/`, `eval.py`, `policy/base.py`, `configs/task.yaml`)은 정책 구현 때문에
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
- **카메라, site, keyframe이 하나도 없다.** 전부 직접 추가해야 한다.
- 베이스가 freejoint `floating_base`다. 고정해야 한다 (freejoint 제거 또는 weld).
- 오른팔: 관절 `arm_r_joint1` ~ `arm_r_joint7`, 같은 이름의 position 액추에이터
  (kp 600, joint7만 200). 범위는 모델의 `jnt_range` / `ctrlrange`를 읽어 쓸 것.
- 오른 그리퍼: 액추에이터 `gripper_r_joint1` 하나 (ctrlrange [0, 1.1] rad, kp 50, forcerange ±3.5).
  `gripper_r_joint2~4`는 equality로 따라 움직인다.
  **0 rad = 완전히 열림(안쪽 간격 약 10.6 cm), 1.1 rad = 닫힘(간격 약 0.2 cm).**
  따라서 `ctrl = 1.1 * action[7]`, `state[7] = qpos(gripper_r_joint1) / 1.1`.
- 손목 body `arm_r_link7`. 그리퍼는 link7의 **-z 방향**으로 뻗고, 손가락은 link7의 **y축 방향**으로 닫힌다.
  손가락 끝 패드는 link7 좌표계 z = -0.14 ~ -0.22 구간. 파지 중심(TCP)은 대략 `(0, 0, -0.19)`.
- 그 외 관절: 스워브 휠 6개, `lift_joint`(범위 [-0.5, 0]), `head_joint1/2`, 왼팔 7 + 왼 그리퍼.
  이 과제에서는 전부 고정 목표값으로 유지한다.
- 도달 범위 (기구학만, 충돌 미검사, TCP 근사): 그리퍼가 수직 아래를 향한 자세 기준으로
  `lift_joint = 0`이면 테이블 높이(z 0.75~0.85)에 거의 닿지 않는다.
  `lift_joint = -0.30`이면 TCP z = 0.85에서 x 0.25~0.50, y -0.45~+0.05 영역에 닿는다.
  기본값 제안: `lift_joint = -0.30`, 테이블 상판 z ≈ 0.78, 큐브 생성 영역 x 0.35~0.48, y -0.35~-0.10.
  `tools/reach_scan.py`로 재현할 수 있다. Phase 1에서 충돌 포함해 다시 확인할 것.

## 자주 쓰는 명령 (구현 후 채울 것)
환경은 uv(`uv sync` 후 `uv run <명령>`) 또는 conda(`conda env create -f environment.yml`,
`conda activate snn-act`) 중 하나. 의존성은 `pyproject.toml`에서만 관리한다. 자세한 내용은 `HANDOFF.md`.
```
uv run python tools/inspect_model.py third_party/robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sg2.xml
python -m sim.demo --save-images out/          # 장면/카메라 확인
python -m data.collect --num 100 --workers 4   # 자동 수집
python -m data.validate data/episodes          # 데이터 검증
python train.py --config configs/act.yaml
python eval.py --policy act --ckpt runs/act/best.pt --episodes 50
pytest -q
```
