# Spiking ACT: 로봇 모방학습 정책의 SNN 모듈 교체와 추론 에너지 추정

> **English summary:** A course project that replaces parts of ACT (Action Chunking with Transformers) with spiking neural network modules for a simulated ROBOTIS AI Worker pick-and-place task, and compares task success rate against theoretically estimated (45 nm) inference energy.

표기 규칙: **[측정]** 실제로 실행해서 얻은 값, **[추정]** 모델이나 가정으로 계산한 값, **[예정]** 아직 하지 않은 것.
이 문서의 에너지 값은 모두 **45nm 공정 연산 단가를 이용한 이론 추정치**다. 실제 하드웨어에서 잰 전력이 아니다.

![스크립트 전문가 시연 (seed 1000, 왼쪽 손목 카메라, 오른쪽 3인칭 카메라, 2배속)](docs/assets/expert_seed1000.gif)

*스크립트 전문가가 seed 1000에서 큐브를 집어 초록 목표 위에 놓는 장면. 왼쪽은 손목 카메라, 오른쪽은 3인칭 카메라이고 2배속이다. 학습 데이터는 이런 에피소드 220개다.*

---

## 1. 프로젝트 개요

- **목적:** 모방학습 정책 ACT의 일부 모듈을 SNN(spiking neural network)으로 바꾼다. 그래서 **성공률을 유지하면서 추론 1회당 추정 에너지를 줄일 수 있는지** 확인한다.
  - 배경은 배터리로 움직이는 로봇이 매 제어 주기마다 신경망을 돌리는 데 드는 추론 에너지다.
  - 텀프로젝트다.
- **연구 질문:** 어느 모듈(backbone, encoder, decoder, head)을 바꿀 때 성공률 대비 에너지 이득이 가장 큰가?
- **비교 대상**
  - ANN ACT: 기준선. 원 논문 하이퍼파라미터를 쓴다.
  - 작은 ANN ACT: 공정 비교용. hidden 256, feedforward 1024 ([PLAN.md](PLAN.md) Phase 6, 선택 항목).
  - Spiking ACT: encoder부터 SNN으로 바꾼다.
- 모든 정책은 같은 데이터, 같은 평가 시드와 실행 방식, 같은 에너지 추정기로 비교한다 ([HANDOFF.md 10절](HANDOFF.md#10-에너지-비교-규칙)).

## 2. 진행 상황

| Phase | 내용 | 상태 |
|---|---|---|
| 0 | 환경 세팅 (uv/conda, MuJoCo, 헤드리스 렌더링) | ✅ 완료 |
| 1 | 장면과 환경 (`PickPlaceEnv`, 카메라 2대, 중력 보상) | ✅ 완료 |
| 2 | IK와 스크립트 전문가 | ✅ 완료 |
| 3 | 자동 데이터 수집 (220 에피소드) | ✅ 완료 |
| 4-1 | ACT 뼈대, registry, 교체 가능성 검증, 인계 준비 | ✅ 완료 (`v0.1-interface`) |
| 4-2 | ANN ACT 전체 학습 (100k step, 6개 실행) | ✅ 완료 |
| 5 | 평가 (공식 100 시드, dev 시드로 체크포인트 선택, 성공률 80% 목표) | ✅ 완료 (seed 0 99%) |
| 6 | 인계 정리, 작은 ANN (seed 3개), 선택 규칙 보강과 고정 | ✅ 완료 (`v1.2-act-baseline`) |
| B | Spiking ACT, 에너지 추정 (`policy/spiking_act/`, `energy/`) | ✅ 완료: 작은 backbone-only SNN이 판정 기준 통과 (seed 3개, 6.1절) |

- **태그:**
  - `v0.1-interface` (2026-12-09): 팀원 인계 1차. 데이터와 인터페이스 뼈대가 들어 있다.
  - `v1.0-act-baseline` (2026-12-10): ANN 학습/평가 결과 (dev 20개 선택 규칙).
  - `v1.1-act-baseline` (2026-12-11): dev 100개 선택 규칙, 작은 ANN seed 3개, 영역별 성공률, SNN 판정 기준.
  - `v1.2-act-baseline` (2026-12-11): 체크포인트 선택 규칙 최종 수정·**고정**, 대표 체크포인트와 기준 수치 갱신. 체크포인트와 `obs_dump.pt`는 인계 파일로 따로 전달한다 ([HANDOFF.md 14절](HANDOFF.md#14-인계-파일-a--b-v12)).
- **SNN 최종 결과 (2026-12-14, 브랜치 `snn/small-backbone`):** 작은 ANN 위 backbone-only SNN(C0~C2)이 3 cm 95.7% [91, 99], 66.8 mJ/에피소드로 판정 기준을 통과했다.
  같은 학습량의 ANN 대조군보다는 3 cm −2.7%p, 1.5 cm −10.7%p 낮다. 상세는 6.1절과 [reports/20261214_2220_snn_final_summary.md](reports/20261214_2220_snn_final_summary.md).
- **담당**
  - A: 시뮬레이션 환경, 데이터, ANN ACT, 평가
  - B: Spiking ACT, 에너지 추정
- 단계별 완료 기준과 결과는 [PLAN.md](PLAN.md), 상세 보고서는 [reports/](reports/)에 있다.

## 3. 과제 정의

![장면: 왼쪽 손목 카메라, 오른쪽 3인칭 카메라. 위는 reset 직후, 아래는 파지 직전](docs/assets/scene_montage.png)

*seed 0의 카메라 이미지. 위는 reset 직후, 아래는 파지 직전 자세다. 왼쪽이 손목(wrist), 오른쪽이 3인칭(third) 카메라다.*

| 항목 | 값 |
|---|---|
| 시뮬레이터 / 로봇 | MuJoCo, ROBOTIS AI Worker FFW-SG2의 오른팔 (7 관절 + 그리퍼). 베이스, lift, 왼팔은 고정 |
| 과제 | 테이블 위 4 cm 큐브(50 g)를 집어 초록 목표(반지름 4 cm) 위에 놓기 |
| 관측 | `state` 8 = 오른팔 관절각 7 (rad) + 그리퍼 (0 열림 ~ 1 닫힘). 카메라 2대 (wrist, third) RGB 320×240 |
| 행동 | 관절 **목표** 위치 7 (rad, 절대값) + 그리퍼 명령 0~1 |
| 제어 | 20 Hz (0.002 s × 25 substep), 에피소드 최대 300 step (15 s) |
| 큐브/목표 생성 영역 | x 0.35~0.48 m, y -0.42~-0.18 m. 큐브 yaw ±45°. 목표는 큐브와 10 cm 이상 떨어지게 |
| 성공 판정 (공식, 3 cm) | 큐브-목표 xy 거리 < 3 cm, 큐브가 테이블 위, 그리퍼 열림, 그리퍼-큐브 접촉 없음. 이 상태가 10 step 유지 |
| 참고 기준 (1.5 cm) | 공식 성공 + 종료 시점 xy 거리 ≤ 1.5 cm |

출처: [CLAUDE.md](CLAUDE.md) 절대 규칙 1~3, [Phase 1 보고서](reports/20261209_1100_phase1_scene.md) 1절, [PLAN.md](PLAN.md) Phase 1·5

## 4. 사전 실험 결과

### 4.1 장면 설계에서 알아낸 것 (Phase 1)
- **베이스 부양:** 원본 로봇 모델은 freejoint 베이스를 바닥에서 15 cm(z 0.15) 띄워 둔다.
  - 이 저장소는 원본 XML을 고치지 않는다. 대신 MjSpec으로 불러와 freejoint를 지우고, 베이스를 바닥(z 0)에 고정하고, 바퀴 충돌을 끈다.
  - 5 s 시뮬레이션 동안 베이스 위치가 완전히 같았다. [측정]
- **액추에이터 처짐과 중력 보상:** 원본 모델은 lift와 어깨가 중력에 처진다. 그래서 IK 관절값을 그대로 명령하면 손끝이 2 cm 넘게 어긋나고, 파지 높이에서는 손끝이 테이블에 닿았다.
  - `lift_link` 아래 body 25개에 gravcomp = 1을 주자, 피드포워드 없이도 오차가 IK 허용 오차 수준으로 줄었다.

| 항목 [측정] | gravcomp 없음 | gravcomp | 목표 |
|---|---|---|---|
| home TCP 오차 | 23.0 mm | 0.00 mm | ≤ 2 mm |
| pre-grasp TCP 오차 | 22.7 ~ 29.2 mm | 0.20 ~ 0.56 mm | ≤ 2 mm |
| grasp 높이 TCP 오차 | 23.4 ~ 29.0 mm | 0.36 ~ 0.57 mm | ≤ 2 mm |
| lift 명령 대비 편차 | -25 ~ -29 mm | ≤ 0.033 mm | ≤ 1 mm |

출처: [Phase 1 보고서](reports/20261209_1100_phase1_scene.md) 6절, 11.2절 (seed 0~9, 각 자세에서 1 s 정지 후)

- **큐브 영역을 옮긴 이유:** 처음 영역은 y -0.35 ~ -0.10이었다. 이 영역에서는 20개 (테이블 높이 × lift) 조합 모두 관절 한계 여유가 0.3 rad에 못 미쳤다 (최대 0.182). [측정]
  - 제약은 어깨 외전 관절 j2의 상한 0이다. 큐브가 어깨(y -0.227)보다 몸 안쪽에 있으면 팔을 모아야 하는데, j2가 0을 넘을 수 없다.
  - 영역을 y -0.42 ~ -0.18로 옮겼다.
  - 최종 설정으로 재평가한 결과 [측정]:
    - 80개 경우 모두 충돌이 없고 home에서 연속으로 도달했다.
    - 관절 여유는 최소 0.322 rad였다.
    - 이때 상판 높이는 z 0.72, lift는 -0.171이다.
  - 출처: [Phase 1 보고서](reports/20261209_1100_phase1_scene.md) 3.3절, 11.2절

### 4.2 스크립트 전문가 (Phase 2)
- IK + waypoint 상태 기계로 데이터를 만드는 전문가를 만들었다. 경로: home → 큐브 위 → 하강 → 닫기 → 들기 → 목표 위 → 내려놓기 → 열기 → 후퇴.
  - 궤적마다 속도, 높이, 대기 시간, 접근 xy를 무작위로 바꾼다.
- **성공률:** [측정]
  - seed 1000~1049: **50/50**
  - seed 0~999: **1000/1000**
  - 성공 시점(seed 0~999): 최소 146, 중앙 182, 최대 232 step (평균 182.7)
- **손목 기구학 문제와 해결:** 관절 속도 제한(1.0 rad/s)을 넣은 첫 버전은 seed 0~999에서 973/1000이었다 (IK 실패 25, 시간 초과 2). [측정]
  - 원인: 손목 j7 축이 수평이라 그리퍼 yaw를 혼자 돌리지 못한다. 파지 yaw가 기준(-60°)에서 멀면 j5와 j7이 반대로 약 1.5~2 rad씩 도는 손목 재배치가 필요하다.
  - Cartesian 직선 경로를 따라가면 이 변화가 경로 일부에 몰린다.
  - 해결: 자유 공간 구간(approach, home 복귀)을 **관절 공간 보간**으로 바꿨다.
  - 결과: 1000/1000. 연속 step 관절 변화는 최대 0.0499 rad로, 관절 속도 한계와 같다. [측정]
- 출처: [Phase 2 보고서](reports/20261209_1350_phase2_expert.md) 2절, 2.1절, 3절

### 4.3 파지 허용 오차 (Phase 2)
파지 위치를 일부러 어긋나게 하고 전문가 성공률을 쟀다 (seed 2000~2049, 조건당 50개). 아래는 그리퍼 좌표계 기준이다. [측정]

| 오프셋 | 닫힘 수직 축 x_g (±) | 닫힘 축 y_g (±) |
|---|---|---|
| 5 ~ 25 mm | 100%. 놓은 위치 오차가 오프셋과 거의 같이 커짐 (25 mm → 22.6 ~ 23.5 mm) | 100%. 놓은 위치 오차 1.6 ~ 3.8 mm |
| 30 mm | **0%** (파지 실패) | 100% |
| 40 mm | 0% | 0% |

yaw 오프셋은 ±45°까지 100%다. 출처: [Phase 2 보고서](reports/20261209_1350_phase2_expert.md) 4.1~4.3절

- 닫힘 축 방향 오차는 손가락이 닫히면서 큐브를 가운데로 모아 저절로 보정된다.
- 닫힘 수직 축 방향 오차는 큐브가 그리퍼 안에서 치우쳐 들린다. 그 치우침이 **놓은 위치 오차로 거의 1:1 전달**된다.
- 성공 기준이 3 cm이므로, 파지 오차와 놓을 때 오차를 합쳐 3 cm 안에 들어야 한다.

> **핵심 결론: 학습된 정책에 필요한 정밀도는 닫힘 수직 축 파지 위치 약 1 cm 이하이고, yaw 정밀도는 성공에 거의 영향이 없다.**
> 3 cm 기준이 넉넉하므로, 정책 사이의 정밀도 차이는 1.5 cm 참고 성공률과 최종 xy 거리로 본다.

### 4.4 데이터셋 (Phase 3)

![데이터 분포: 큐브 초기 xy, 큐브 yaw, 목표 xy, 에피소드 길이](docs/assets/dataset_distributions.png)

| 항목 [측정] | 값 |
|---|---|
| 에피소드 | **220개** (seed 0~219), 전문가 실패 0. 수집 30.0 s (8 워커, EGL, RTX 5090) |
| 분할 | train 200 (seed 0~199), val 20 (seed 200~219, 고정). 정규화 통계는 train 200개로 계산 |
| 길이 | 최소 146, 중앙 181, 최대 228 step (평균 182.1, 합계 40,061 step) |
| 용량 | 1.90 GB (에피소드당 8.7 MB). 배포용 tar 1,903,667,200 B |
| 전문가 최종 xy 거리 | 중앙 1.6 mm, 최대 3.2 mm |
| replay (기록 action 재생) | **220/220 성공**, 모두 기록과 같은 step에 성공, 재생 state와 기록 qpos 차이 0 (비트 단위 일치) |
| 렌더링 결정성 | 같은 seed를 다시 수집하면 action/qpos는 같고, 이미지는 GPU 렌더링 비결정성으로 일부 픽셀이 ±1 다름 (다른 픽셀 비율 < 0.001%) |

출처: [Phase 3 보고서](reports/20261209_1410_phase3_data.md) 3절, 4절, 6절, [HANDOFF.md 3절](HANDOFF.md#3-데이터-받기)

### 4.5 ACT 구현 검증 (Phase 4-1)
- **과적합 테스트:** 에피소드 1개(seed 0)로 1만 step 학습했다. 하이퍼파라미터는 `configs/act.yaml` 그대로다. [측정]

| step | 100 | 500 | 1,000 | 2,000 | 5,000 | 10,000 |
|---|---:|---:|---:|---:|---:|---:|
| train L1 (정규화 단위, dropout 포함) | 0.410 | 0.149 | 0.096 | 0.065 | 0.042 | **0.031** |

- 추론 경로(z = 0) L1은 0.032다. 팔 관절 평균 오차로 0.0065 rad다.
- 같은 seed에서 롤아웃하면 **179 step에 성공**한다 (전문가 180 step). 최종 xy 거리는 3.9 mm다. [측정]
- **교체 가능성:** 더미 encoder/decoder를 registry에 등록하고 config 문자열만 바꿨다. 정책 생성, 학습 forward/backward, `predict_chunk`가 모두 동작했다 (테스트).
  - 직접 구현한 attention은 torch 표준 구현과 출력이 같다. 직접 구현한 ResNet18은 torchvision과 출력이 같다.
  - `pytest -q`: 49 passed. [측정]
- 출처: [Phase 4-1 보고서](reports/20261209_1446_phase4-1_interface.md) 2절, 5절, 9절

### 4.6 모듈별 연산량과 추정 에너지 (Phase 4-1)
추론 1회는 `predict_chunk` 한 번(B = 1)이다. MAC은 [측정] (torch `FlopCounterMode`로 셈), 에너지는 [추정]이다.

| 모듈 | 파라미터 (M) | MAC (G) | 비중 | ANN 추정 에너지 (MAC × 4.6 pJ) | SNN 교체 난이도 |
|---|---:|---:|---:|---:|---|
| backbone (ResNet18 × 카메라 2) | 11.430 | 5.6775 | 64.0% | 약 26.1 mJ | 높음: ImageNet 사전학습 가중치와 BatchNorm을 잃을 수 있음 |
| encoder (self-attention × 4) | 17.333 | 2.9103 | 32.8% | 약 13.4 mJ | 중간: attention을 직접 구현해 두어 뉴런 삽입 지점이 열려 있음 |
| decoder + head | 5.390 | 0.2874 | 3.2% | 약 1.3 mJ | 낮음 |
| **합계 (추론)** | **34.195** | **8.8753** | 100% | **약 40.8 mJ** | |
| cvae_encoder (학습 전용) | 17.375 | 0.7341 | - | 포함하지 않음 | 교체 불필요 |

- 출처:
  - MAC과 파라미터: [Phase 4-1 보고서](reports/20261209_1446_phase4-1_interface.md) 6절, [HANDOFF.md 7절](HANDOFF.md#7-모듈별-파라미터-수와-연산량)
  - decoder + head = 0.2872 + 0.0002 G, 5.386 + 0.004 M
  - 합계에는 조립용 작은 층(glue, 0.043 M, MAC ≈ 0)이 포함된다
  - 에너지는 이 README에서 MAC × 4.6 pJ로 계산했다
- **cvae_encoder는 학습 때만 쓴다.** 추론에서는 z = 0이고 이 모듈은 불리지 않는다. 그래서 추론 에너지에 넣지 않는다.
- **해석**
  - decoder + head만 SNN으로 바꾸면 그 에너지를 전부 없애도 최대 3.2% 절감이라 의미가 없다.
  - **1차 목표는 encoder다** (33%).
  - backbone은 효과가 가장 크지만(64%) 사전학습 표현을 잃을 위험이 있어 2차 목표다.
- **[추정] 예시 시나리오:** encoder를 타임스텝 T = 4, 평균 발화율 0.2의 SNN으로 바꾼다고 **가정**한다.
  ```
  SOPs_encoder = 발화율 × T × MAC_encoder = 0.2 × 4 × 2.9103 G = 2.328 G
  E_encoder    = 2.328 G × 0.9 pJ (AC)                        ≈ 2.1 mJ   (ANN 13.4 mJ)
  E_total      = 26.1 (backbone) + 2.1 (encoder) + 1.3 (decoder+head) ≈ 29.5 mJ
  감소          = 1 − 29.5 / 40.8                              ≈ 28%
  ```
  - T와 발화율은 가정값이다.
  - 실수 입력을 받는 첫 층은 MAC으로 남는다. encoder의 입력 토큰은 ANN backbone이 낸 실수다.
  - 그래서 **실제 절감은 이보다 작다.**
- **에피소드 단위 환산 (비교 규칙):** 에피소드당 에너지 = (forward 1회 에너지) × (에피소드당 forward 횟수).
  - 정책은 40 step chunk 중 20개를 실행하고 다시 추론한다 (`exec_horizon` 20).
  - 300 step을 다 쓰는 에피소드는 forward 15회다 [측정]. 성공하면 일찍 끝나서 더 적다.
  - 예: ANN이 15회 forward하면 약 15 × 40.8 ≈ 612 mJ다. [추정]

## 5. 에너지 추정 방법과 한계
- **식**
  - ANN: E = MAC × E_MAC
  - SNN: E = SOPs × E_AC + (실수 입력을 받는 층의 MAC) × E_MAC. SOPs = 발화율 × T × (해당 층 MAC)
  - E_MAC = 4.6 pJ, E_AC = 0.9 pJ (45nm 공정의 32비트 부동소수점 곱셈+덧셈 / 덧셈 단가. Horowitz, ISSCC 2014)
- **집계 범위:** conv, linear, attention matmul만 센다. 정규화, softmax, 활성화, 원소 덧셈, **메모리 접근은 제외**한다.
  - 이미지 정규화 같은 정책 밖 전처리와 cvae_encoder도 제외한다.
- **한계**
  - **실측이 아니다.** 연산 횟수에 문헌 단가를 곱한 이론값이다.
  - SNN의 이득은 스파이크 덧셈만 수행하는 **뉴로모픽 하드웨어에 배포한다는 가정**에서 나온다.
  - GPU에서 SNN을 돌리면 T번 반복 때문에 오히려 느리고 전력을 더 쓸 수 있다.
  - 메모리 접근 에너지는 실제로 연산 에너지보다 클 수 있다. 이 추정은 그것을 반영하지 않는다.
- ANN과 SNN에 같은 추정기와 같은 실제 관측 입력(`eval.py --dump-obs`)을 쓰는 규칙은 [HANDOFF.md 10절](HANDOFF.md#10-에너지-비교-규칙)에 있다.

## 6. 결과 (Phase 4-2 이후)
**[측정]** 공식 평가 시드 100000~100099 (100개), `exec_horizon` 20 (`v1.2-act-baseline`).
체크포인트는 dev 시드 200000~200099 (100개)로 골랐다 (아래 선택 규칙 v1.2).
에너지는 **[추정]** 4.6 pJ/MAC × GMAC × forward 횟수 (5절).
hard = 파지 yaw가 기준 yaw(-60°)에서 35° 이상 떨어진 시드 (공식 100개 중 28개). 정의는 [HANDOFF.md 13.2절](HANDOFF.md#132-영역별-성공률의-정의-snn도-같은-방식으로-보고)이다.
실행별 상세와 재현 명령은 [HANDOFF.md 13절](HANDOFF.md#13-ann-기준선-결과-v12-act-baseline-2026-12-11)에 있다.

| 모델 | 3 cm 성공률 | 1.5 cm 성공률 | xy 거리 중앙값 | hard 3 cm / 1.5 cm | forward/에피소드 | GMAC/forward | 추정 에너지/에피소드 |
|---|---|---|---|---|---|---|---|
| ANN ACT (D 512, 200 ep, seed 3개 평균 [최소, 최대]) | 97.0% [95, 98] | 90.3% [89, 92] | 6.8 mm [6.2, 7.2] | 91.7% / 73.8% | 9.86 [9.69, 10.07] | 8.875 | 402 mJ [396, 411] |
| **작은 ANN ACT (D 256, ff 1024, 200 ep, seed 3개 평균) = SNN 비교 기준** | **96.0% [95, 97]** | 90.0% [88, 92] | 6.5 mm [5.8, 6.9] | 86.9% / 73.8% | 9.96 [9.92, 10.00] | 6.282 | **288 mJ** [287, 289] |
| ANN ACT (50 ep, seed 0) | 85% | 63% | 12.8 mm | 93% / 61% | 11.15 | 8.875 | 455 mJ |
| ANN ACT (100 ep, seed 0) | 95% | 77% | 9.3 mm | 96% / 75% | 10.31 | 8.875 | 421 mJ |

**체크포인트 선택 규칙 (v1.2, 고정)**
1. 후보: dev 3 cm 성공률이 그 실행의 최고값에서 **2%p 이내(포함)**인 체크포인트 (최고값 기준 한 번만 적용, 쌍 비교 아님).
2. 후보 중 dev 1.5 cm 성공률 최대 → dev 최종 xy 거리 중앙값 최소 → 앞 step.

**이 규칙은 v1.2에서 고정한다. SNN 결과를 본 뒤에는 바꾸지 않는다.** ANN과 SNN 모두 이 규칙으로 고른다 (`tools/select_ckpt.py`).

| 버전 | dev 시드 | 순위 | 바꾼 이유 |
|---|---|---|---|
| v1.0 | 20개 | 3 cm → xy 중앙값 → 앞 step | 첫 규칙 |
| v1.1 | 100개 | 3 cm → 1.5 cm → xy 중앙값 → 앞 step | dev 20개가 거의 포화돼 선택이 시드 하나에 좌우됐다 (본 ANN seed 2가 10k 선택) |
| v1.2 | 100개 | 3 cm 최고 − 2%p 이내 후보 → 1.5 cm → xy 중앙값 → 앞 step | dev 100개에서도 3 cm가 97~100%에 몰려 1%p 차이가 1.5 cm 10%p 차이를 이겼다 (작은 ANN seed 0이 30k 선택: 1.5 cm 80%) |

v1.2로 바뀐 선택은 본 ANN seed 0 (70k → 90k)과 작은 ANN seed 0 (30k → 80k) 두 개다. 상세는 [HANDOFF.md 9절, 13절](HANDOFF.md#13-ann-기준선-결과-v12-act-baseline-2026-12-11).

**SNN 판정 기준 (결과를 보기 전에 정한 기준, 2026-12-10)**

작은 ANN seed 1, 2의 결과와 SNN 결과를 보기 전에 정했다. 결과를 본 뒤 바꾸지 않는다.
v1.2에서 판정 **규칙은 그대로**이고, 선택 규칙 변경으로 작은 ANN seed 0의 체크포인트가 바뀌어 **수치만 다시 계산했다**:
작은 ANN 평균 3 cm 96.3% → **96.0%**, 따라서 SNN 기준 91.3% → **91.0% 이상**. 에피소드당 에너지는 **288 mJ** 그대로 (287.9 mJ, v1.1은 288.3).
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

### 6.1 Spiking ACT 결과 (최종, 2026-12-14)
**[측정]** 성공률은 위와 같은 공식 시드 100개다. 체크포인트는 모두 dev 100개와 v1.2 규칙으로 골랐다.
**[추정]** 에너지는 4.6 pJ/MAC, 0.9 pJ/AC이고, 입력은 `small_ann/obs_dump.pt` 200개다 (같은 추정기).
값이 세 개인 행은 seed 3개 평균 [최소, 최대]다.

| 모델 | 기반 | 학습 | 3 cm | 1.5 cm | hard / easy 3 cm | forward/에피소드 | mJ/forward | **mJ/에피소드** | 판정 |
|---|---|---|---|---|---|---:|---:|---:|---|
| 작은 ANN (기준) | D 256 | ImageNet 초기값에서 100k, v1.2 선택 | 96.0% [95, 97] | 90.0% [88, 92] | 86.9% / 99.5% | 9.96 | 28.90 | 287.9 | 기준 |
| 대조군 ANN | D 256 | 작은 ANN 선택 체크포인트 + 30k (`train.py`) | 98.3% [96, 100] | 93.3% [92, 94] | 95.2% / 99.5% | 9.70 | 28.90 | 280.4 | (같은 학습량 비교용) |
| **Spiking ACT backbone-only (C0~C2)** | D 256 | 작은 ANN 선택 체크포인트 + 임계값 보정(학습 분할) + BN affine + backbone 증류 30k | **95.7% [91, 99]** | 82.7% [76, 89] | 88.1% / 98.6% | 9.94 | 6.72 | **66.8** [63.4, 68.6] | **통과** |
| Spiking ACT backbone-only, B1 | D 256 | C0와 같은 시작, 증류 없음, 30k | 46% | 31% | 21% / 56% | 12.34 | 6.08 | 75.1 | 성공률 불통과 |
| (참고, 보정 데이터 오염) B2 | D 256 | C0와 같음, 임계값을 공식 시드 관측으로 보정 | 93% | 86% | 86% / 96% | 10.12 | 6.70 | 67.8 | 판정에 쓰지 않음 |
| LIF 교체만 (A2) | D 256 | 작은 ANN 가중치 그대로, 학습 없음 | 0% | 0% | 0% / 0% | 15.0 | 5.51 | 82.6 | 불통과 |
| Spiking ACT encoder-only (박사님) | D 512 | 100k | 99% | 90% | 96% / 100% | 9.79 | 33.68 | 329.8 | 에너지 불통과 |
| Spiking ACT encoder + backbone (박사님) | D 512 | 100k | 46% | 23% | 32% / 51% | 12.67 | 10.64 | 134.8 | 성공률 불통과 |
| Spiking ACT backbone-only (박사님) | D 512 | 90k | 76% | 53% | 75% / 76% | 10.79 | 18.24 | 196.8 | 성공률 불통과 |

- **판정**: C0~C2 평균이 3 cm ≥ 91.0%, 에피소드당 < 288 mJ를 모두 만족한다 (작은 ANN 기준, 사전에 정한 규칙).
- **같은 seed 짝 차이**
  - SNN − 작은 ANN: 3 cm −0.3%p [−4, +3], 1.5 cm −7.3%p
  - SNN − 대조군 ANN(같은 학습량): **3 cm −2.7%p [−5, −1], 1.5 cm −10.7%p [−16, −5]**
- **지연 (batch 1, 워밍업 후 100회 평균, 최적화 없음)**
  - GPU(RTX 5090): 작은 ANN 1.92 ms, C0 11.0 ms (5.7배)
  - CPU(4 스레드): 작은 ANN 20.3 ms, C0 94.4 ms (4.9배)
  - 공유 GPU이지만, 측정 순간에는 다른 compute 프로세스가 없었다.
- **한계**
  1. 최저 seed(C1)가 정확히 91.0%로 기준선에 있다.
  2. 1.5 cm 정밀도가 떨어진다.
  3. SNN은 학습이 끝난 ANN에 30k를 더 학습한 것이다. 같은 학습량 대조군은 위 표에 있다.
  4. 에너지는 45 nm 이론값이고, 뉴로모픽 하드웨어를 가정한다. 메모리 접근은 빠져 있다.
  5. GPU/CPU에서는 SNN이 더 느리다.
- B2는 임계값 보정에 공식 평가 관측을 써서 결과에서 뺐다. 결과와 체크포인트는 참고용으로 남겼다.
- 보고서
  - [reports/20261214_2220_snn_final_summary.md](reports/20261214_2220_snn_final_summary.md): 대조군, 지연, 그림
  - [reports/20261214_1955_snn_small_clean_seeds.md](reports/20261214_1955_snn_small_clean_seeds.md): C0~C2
  - [reports/20261214_0957_snn_small_backbone.md](reports/20261214_0957_snn_small_backbone.md): A, B1, B2
  - [reports/20261213_0430_snn_eval_v12.md](reports/20261213_0430_snn_eval_v12.md): 박사님 3종

![성공률 대 에피소드당 추정 에너지](reports/assets/20261214_snn_final/scatter_energy_success.png)

![단계별 성공률과 tokens CKA](reports/assets/20261214_snn_final/stages_success_cka.png)

## 7. 빠른 시작
conda 설치, 상세 옵션, 출력 파일 형식은 [HANDOFF.md](HANDOFF.md)를 본다. 아래는 uv 기준이다.

```bash
# 설치
git clone --recurse-submodules https://github.com/cwseon27/spiking_act.git
cd spiking_act
uv sync --extra snn          # spikingjelly 포함. ANN만이면 uv sync
uv run pytest -q

# 데이터 (snn-act_episodes_v0.1.tar + .sha256 을 전달받아 저장소 루트에 둔다)
sha256sum -c snn-act_episodes_v0.1.tar.sha256
tar -xf snn-act_episodes_v0.1.tar -C data            # -> data/episodes/
uv run python -m data.validate data/episodes         # "validate 통과"

# 학습 / 평가 / 프로파일
uv run python train.py --config configs/act.yaml --num-episodes 1 --steps 10000 --out runs/overfit_ep1   # 과적합 테스트
uv run python eval.py --policy act --ckpt runs/overfit_ep1/last.pt --seeds 0 --save-video 1
uv run python eval.py --policy act --config configs/act.yaml --episodes 2     # 학습 안 된 정책으로 평가 경로 확인
uv run python train.py --config configs/act.yaml --steps 100000 --ckpt-every 10000 --seed 0 --out runs/act_n200_s0   # 본 학습
uv run python tools/select_ckpt.py runs/act_n200_s0                          # dev 100개로 체크포인트 선택 (v1.2 규칙)
uv run python eval.py --policy act --ckpt runs/act_n200_s0/step_090000.pt --out runs/act_n200_s0/eval_official --save-success 3 --save-fail-per-type 1 --dump-obs 200   # 공식 100개
uv run python tools/profile_modules.py                                        # 모듈별 파라미터 / MAC
```
- 데이터는 다시 수집하지 말고 압축 파일을 받는다. 다른 기계에서의 수집 재현성을 검증하지 않았고, 비교 실험은 같은 데이터 파일을 써야 한다.
- 헤드리스 렌더링은 `MUJOCO_GL=egl`이다.

## 8. 저장소 구조
```
spiking_act/
├── README.md                     # 이 문서
├── CLAUDE.md                     # 인터페이스 계약(절대 규칙 1~6), 로봇 모델에서 확인한 사실
├── PLAN.md                       # Phase별 작업, 완료 기준, 결과
├── HANDOFF.md                    # 팀원 인계: 설치, 데이터, batch/Policy 형식, 규칙
├── LICENSE                       # MIT (submodule 제외)
├── pyproject.toml                # 의존성 (uv.lock, environment.yml도 이것 기준)
├── train.py                      # [공유] 학습 (정책 종류 무관)
├── eval.py                       # [공유] 평가: 시드, exec_horizon, results.json, forward 횟수
├── configs/
│   ├── task.yaml                 # [공유] 과제/환경 설정 (계약)
│   ├── eval.yaml                 # [공유] 평가 실행 방식 (계약 6)
│   ├── eval_seeds.json           # [공유] 공식 평가 시드 100000~100099, dev 200000~200099
│   ├── act.yaml                  # [A] ANN ACT 하이퍼파라미터
│   └── act_small.yaml            # [A] 작은 ANN (hidden 256, ff 1024)
├── sim/                          # [공유] 장면, 환경, IK, 스크립트 전문가
│   ├── env.py                    # PickPlaceEnv (reset/step/is_success)
│   ├── expert.py                 # 스크립트 전문가 (데이터 생성)
│   └── ...                       # scene_builder.py, ik.py, config.py, demo.py
├── data/                         # [공유] 수집, 검증, Dataset
│   ├── collect.py                # 자동 수집 (성공 에피소드만 HDF5로)
│   ├── dataset.py                # EpisodeDataset (원시값 batch), 정규화 도구
│   ├── splits.json               # train 200 / val 20 (고정)
│   ├── dataset_stats.json        # 정규화 통계 (train 200개)
│   ├── ...                       # validate.py, replay.py, prepare.py
│   └── episodes/                 # (git 제외, 로컬 생성) 압축 파일을 여기 풀거나 수집
├── policy/
│   ├── base.py                   # [공유] Policy 인터페이스, obs_to_batch
│   ├── registry.py               # [공유] register / build_* (config 문자열로 모듈 선택)
│   ├── common.py                 # [공유] make_activation, make_norm, attention, 위치 임베딩
│   ├── checkpoint.py             # [공유] 체크포인트 저장/불러오기
│   ├── act/                      # [A] ANN ACT
│   │   ├── __init__.py           # 등록 (import 시)
│   │   ├── backbone.py           # ResNet18 + 1x1 conv + 카메라 위치 임베딩
│   │   ├── transformer.py        # encoder / decoder / cvae_encoder / head
│   │   └── policy.py             # ACTPolicy 조립, loss
│   └── spiking_act/              # [B] Spiking ACT
├── energy/                       # [B] 에너지 추정
├── tools/                        # 분석 도구: profile_modules.py, expert_eval.py, scene_scan.py, ...
├── tests/                        # pytest: test_policy.py, test_env.py, test_dataset.py, ...
├── reports/                      # Phase별 상세 보고서: 20261209_1446_phase4-1_interface.md, ...
├── docs/assets/                  # README 그림
├── third_party/robotis_mujoco_menagerie/  # (git submodule, 고정 commit d8344c0)
├── runs/                         # (git 제외, 로컬 생성) 체크포인트, 학습 로그, 평가 결과
├── out/                          # (git 제외, 로컬 생성) 그림, 영상
├── dist/                         # (git 제외, 로컬 생성) 데이터 압축 파일
└── .venv/                        # (git 제외, 로컬 생성) uv 가상환경
```
B는 **[B] 영역(`policy/spiking_act/`, `energy/`)만 수정한다**. 공유 영역을 바꿔야 하면 A와 상의한다 ([HANDOFF.md 8.1절](HANDOFF.md#81-팀원-규칙)).

## 9. 참고 자료
- **ACT:** T. Z. Zhao, V. Kumar, S. Levine, C. Finn, "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware," RSS 2023.
  하이퍼파라미터와 구조는 이 논문과 공개 구현을 따른다 (차이점은 [Phase 4-1 보고서](reports/20261209_1446_phase4-1_interface.md) 1.4절).
- **SpikingJelly:** Spiking ACT 구현에 쓸 SNN 프레임워크 (`uv sync --extra snn`).
- **MuJoCo:** 물리 시뮬레이터. `mujoco` 4.1.0에서 확인했다 (MjSpec 사용).
- **ROBOTIS robotis_mujoco_menagerie:** FFW-SG2 로봇 모델.
  - https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie (Apache-2.0)
  - git submodule이고 commit `d8344c0dbe7a00208d0301111523dde65efc174a`로 고정했다. 원본 XML은 수정하지 않는다.
- **연산 단가:** M. Horowitz, "Computing's Energy Problem (and What We Can Do About It)," ISSCC 2014. 45nm 공정 단가 E_MAC 4.6 pJ, E_AC 0.9 pJ의 출처다.

## 10. 라이선스
- 이 저장소의 코드와 문서는 [MIT License](LICENSE)를 따른다.
- `third_party/robotis_mujoco_menagerie`(git submodule)는 이 라이선스에 포함되지 않는다. 원 저작자의 Apache-2.0을 따른다.
