# 작은 backbone-only SNN 최종 판정: 깨끗한 임계값 보정 + seed 3회 (C0~C2, 2026-12-14)

- 작업 폴더 `/media/dam2/cw_ws/spiking_act_1210_jay`, 브랜치 `snn/small-backbone`
- 이어지는 보고서: `reports/20261214_0957_snn_small_backbone.md` (B1, B2)
- 원본 저장소(`/media/dam2/cw_ws/spiking_act`, 54acbc1)는 읽기만 했다.
  - 인터페이스 계약, v1.2 선택 규칙(`tools/select_ckpt.py`), 공유 파일은 바꾸지 않았다.
- 그림, 표, 원자료: `reports/assets/20261214_snn_small_clean_seeds/`

## 0. 요약

| | 공식 3 cm % | 1.5 cm % | mJ/에피소드 | 판정 (3 cm ≥ 91.0%, < 288 mJ) |
|---|---|---|---|---|
| 작은 ANN s0~s2 (기준) | 96.0 [95, 97] | 90.0 [88, 92] | 287.9 [286.7, 289.0] | - |
| **SNN C0~C2 (깨끗한 보정)** | **95.7 [91, 99]** | 82.7 [76, 89] | **66.8 [63.4, 68.6]** | **3 cm 통과, 에너지 통과** |

값은 seed 3개의 평균 [최소, 최대]다.

- **판정: 작은 backbone-only SNN(C0~C2 평균)은 두 기준을 모두 통과한다.**
  - 3 cm 성공률은 작은 ANN과 거의 같다(같은 seed 짝 차이 평균 −0.3%p [−4, +3]).
  - 에피소드당 추정 에너지는 ANN의 23%다.
- **여유는 크지 않다.** 최소 seed(C1)가 정확히 91.0%로 기준선에 있다. 정밀도(1.5 cm)는 ANN보다 평균 7.3%p 낮다.
- **보정 데이터 오염의 영향 (B2 대 C0):** 공식 평가 관측으로 보정한 B2는 93%, 학습 분할로 보정한 C0는 99%다(+6%p).
  - 임계값 차이는 17곳 중 15곳이 1% 이내이고, 마지막 두 층만 5%다.
  - 6%p 차이는 seed 간 폭(91~99%) 안에 있다. 그래서 오염이 결과를 부풀렸다는 증거는 없고, 이 차이를 오염 탓으로 돌릴 수도 없다 (5절).
- **총 학습량에 대한 주의:** SNN은 학습이 끝난 작은 ANN 가중치(80k 또는 100k step)에서 **30k step을 추가로** 학습한 것이다.
  - 따라서 총 학습량(110k 또는 130k step 상당)이 ANN보다 많다.
  - 같은 학습량에서 처음부터 학습한 SNN과 비교한 것이 아니다.
- **중간에 PC가 꺼졌다** (C1 학습 23.8k step, 15:11 무렵). 마지막 저장점 20k에서 이어 학습했고, 이어 학습한 구간의 loss가 중단 전 기록과 비트 단위로 같았다 (1.3절).

## 1. 무엇을 바꿨나

### 1.1 임계값 보정 입력 (`tools/snn_small/calib_obs.py`)

- `data/splits.json`의 train 에피소드 200개에서만 뽑았다.
  - `numpy default_rng(0)`으로 에피소드 200개를 비복원 추출했다. 개수가 같아 전부 포함되고 순서만 섞인다.
  - 각 에피소드에서 프레임 1개를 균등 추출했다. 합계 200프레임이다.
- 목록(episode, HDF5 seed, frame)은 `assets/.../calib_obs_train.json`에 있다. 에피소드 수집 seed의 최대값은 199다.
- 파일 sha256: `3c872d52474f0abea83574ddd49acc248e2485ffbfb583181eeeddf70cf16d26` (`runs/small/calib_obs_train.pt`, git 제외)
- 분위수(p99), 양수 값만 쓰는 것, 배치당 20만 표본(seed 0), 17곳은 B2와 같다.
  - 리팩터링한 보정 함수에 B2의 입력을 넣으면 B2 임계값이 그대로 재현된다 (실행 확인).

### 1.2 평가 시드 차단 검사 (`policy/spiking_act/data_guard.py`)

평가 시드는 `configs/eval_seeds.json`의 공식(100000~)과 dev(200000~), 그리고 100000 이상 전부다.

| 검사 | 어디서 | 내용 |
|---|---|---|
| `check_calibration_obs` | 보정 입력 생성 직후, 설정 생성 때 | source가 `train_split`이 아니거나 `eval.py --dump-obs` 관측이면 거부한다. 에피소드가 train 분할 밖이거나, 기록 seed와 HDF5 seed가 다르거나, 평가 시드면 거부한다. |
| `check_config_calibration` | 학습기 시작 (CUDA 초기화 전) | config 임계값에 학습 분할 보정 기록이 없으면 학습을 거부한다. B2 config는 실제로 거부됐다. |
| `check_datasets` | 학습기, 데이터셋 생성 직후 | λ 결정(처음 100 step)과 학습에 쓰는 train 데이터, val 데이터의 에피소드가 각 분할 안에 있고 seed < 100000인지 확인한다. |

- 실행 기록(각 `config.yaml`의 `meta.data_guard`)은 세 실행 모두 같다: 보정 200프레임(train_split), train 에피소드 200개(최대 seed 199), val 20개(최대 seed 219).
- 테스트는 `policy/spiking_act/tests/test_data_guard.py` 3개다.
- obs_dump(공식 시드 관측)는 **에너지와 CKA 측정 입력으로만** 썼다. 보정, λ, 학습, 체크포인트 선택에는 들어가지 않는다.

### 1.3 이어 학습 (정전 대응)

- 학습기에 `--resume` / `--resume-if-exists`를 추가했다. 박사님 학습기와 같은 방식이다.
  - 모델, optimizer, GradScaler, torch/numpy/python/CUDA 난수 상태, λ, step을 복원한다.
  - config(policy/data/seed/calibration, 학습 설정, 증류, init_ann)가 체크포인트와 다르면 거부한다.
- 데이터셋에는 무작위 요소가 없고, sampler가 step 인덱스로 순서를 정한다. 그래서 데이터 순서는 중단이 없었을 때와 같다.
- 확인
  - 20 step 시험에서, 10 step 체크포인트에서 이어 학습한 step 11~20의 L1·증류 MSE와 step 20 val이 끊김 없이 학습한 실행과 비트 단위로 같았다.
  - C1의 실제 재개(20k)에서도 20,100~20,400 step의 L1이 중단 전 기록과 같았다 (예: 20,100 step 0.089815).
- 중단 구간 기록은 `c1/metrics_interrupted_before_resume_020000.jsonl`로 보관했다.
- 중단 구간에서 덮어쓰인 `best.pt`(23k)는 `best_interrupted_step023000.pt`로 이름을 바꿨다. 선택에는 `step_*.pt`만 쓴다.

## 2. 실행 설정

모두 B2와 같다: BN affine 학습(통계 고정), layer1~4 증류, 30k step, micro-batch 2 × 4(effective 8), FP16, 5k 간격 체크포인트, lr 1e-5, T 4. 초기값과 증류 교사는 같은 ANN이다.

| 실행 | 초기값 / 교사 ANN (원본 저장소, 읽기만) | sha256 | 학습 seed | λ (처음 100 step: 평균 L1 / 평균 MSE) |
|---|---|---|---:|---|
| C0 | `runs/act_small_n200_s0/step_080000.pt` | `dca77c2fc170b7e2b187fb590d17621e97e03616152ede0e2d0ede689d51fdd4` | 0 | 0.3876 (0.4964 / 1.2805) |
| C1 | `runs/act_small_n200_s1/step_100000.pt` | `4dfa26d7e396224c2ab18b95b705cba2fca5bb39e2e290999a8cbfda1ddc27ba` | 1 | 0.2702 (0.4438 / 1.6424) |
| C2 | `runs/act_small_n200_s2/step_080000.pt` | `4e714a89ad740ff083f9fec75ce5b8bfd35f9b6ea3512aebf9d9f531cad7c5e3` | 2 | 0.2327 (0.4922 / 2.1155) |

- C0의 ANN은 v1.2 인계 tar의 `act_small_n200_s0_step080000.pt`(B2 초기값)와 sha256이 같다.
- 실행마다 자기 ANN으로 보정한 임계값은 `c?_calibration.json`에 있다.
  - 마지막 층 layer4.1.act2는 14.76 / 15.77 / 17.04이고, 나머지 16곳은 0.58~2.31이다.
- 학습 시간
  - C0: 10:33~13:04 (GPU를 silo 작업과 나눠 써서 초반 0.42 s/step)
  - C1: 13:22~15:11에 23.8k에서 정전, 16:41에 20k에서 재개해 17:25 완료
  - C2: 17:35~19:46
- 할당기 최대는 1.62 GB(세 실행 모두)다. FP16 건너뛴 업데이트는 C0 6, C1 6, C2 5회다.
- 메모리 오류는 0건이었다. GPU 작업은 한 번에 하나씩, 3.2 GB 상한과 nice/ionice로 돌렸고 완료 파일로 기다렸다. silo_v2 세션의 파일과 프로세스는 건드리지 않았다.

![학습 곡선](assets/20261214_snn_small_clean_seeds/curves_c.png)

- 회색 계열(ANN)은 **ImageNet 초기값에서 시작한 처음 30k**다.
- C0~C2와 B2는 **학습이 끝난 ANN에서 이어 시작한 추가 30k**다. 같은 x축이지만 총 학습량이 다르다.

## 3. 실행별 결과

### 3.1 체크포인트 선택 (`select_ckpt.py`, dev 100, v1.2 규칙 그대로)

5k 간격이라 **후보가 6개**(5k~30k)다. 기준선의 10k 간격 10개와 다르고, 순위 규칙은 그대로다.

| 실행 | 5k | 10k | 15k | 20k | 25k | 30k | 선택 |
|---|---|---|---|---|---|---|---|
| C0 | 1 / 0 | 52 / 19 | 61 / 37 | 92 / 71 | 96 / 78* | **98 / 85*** | 30k |
| C1 | 0 / 0 | 32 / 11 | 77 / 49 | 85 / 66 | **93 / 81*** | 95 / 66* | 25k (후보 중 1.5 cm 최고) |
| C2 | 0 / 0 | 47 / 18 | 57 / 26 | 89 / 72 | 95 / 83 | **98 / 83*** | 30k (후보 1개) |

표 값은 dev 3 cm / 1.5 cm %이고, \*는 후보(3 cm ≥ 실행 최고 − 2%p)다.

### 3.2 공식 100, 반복, 에너지

| 실행 | 선택 체크포인트 sha256 (앞 16자) | 공식 3 cm | 1.5 cm | 반복 3 cm (뒤집힘) | hard / easy 3 cm | 실패 | forward/ep | mJ/forward | mJ/ep |
|---|---|---:|---:|---|---|---|---:|---:|---:|
| C0 | step_030000 `b8ac6a918f4470b8` | 99 | 89 | 99 (0) | 96 / 100 | grasp 1 | 9.46 | 6.70 | 63.4 |
| C1 | step_025000 `40e2a9c29e6d7a8d` | 91 | 83 | 91 (0) | 79 / 96 | grasp 8, drop 1 | 10.28 | 6.67 | 68.6 |
| C2 | step_030000 `b7c51f0716de6056` | 97 | 76 | 96 (1) | 89 / 100 | grasp 3 | 10.08 | 6.79 | 68.4 |

- 첫 결과가 공식값이다. 반복은 같은 체크포인트, 같은 시드로 한 번 더 돌린 것이다.
- 에너지는 `energy/`, small_ann/obs_dump.pt 200개(측정용)로 쟀다. 에피소드당 값은 forward당 × 공식 평가의 에피소드당 forward 수다.
- 실패 seed (유형, 영역, 파지 yaw 오프셋)
  - C0: 100086 (grasp, hard, 43°)
  - C1: 100031, 100038, 100052, 100071, 100084, 100092 (grasp, hard, 42~45°); 100003, 100073 (grasp, easy, 21~22°); 100006 (drop, easy, 34°)
  - C2: 100038, 100046, 100084 (grasp, hard, 41~44°)
- 실패는 손목을 크게 돌려야 하는 hard 영역(yaw 오프셋 41~45°)에 몰린다. ANN과 같은 양상이고, 박사님 D512 backbone-only의 영역 무관 파지 실패와는 다르다.
  - C1은 hard 79%로 ANN s1(86%)보다 낮고, 이것이 C1이 가장 낮은 이유다.

### 3.3 단계별 CKA (각자의 교사 ANN 기준, obs_dump 200개)

| 실행 | stem | layer1 | layer2 | layer3 | layer4 | tokens |
|---|---:|---:|---:|---:|---:|---:|
| C0 | 0.89 | 0.76 | 0.77 | 0.64 | 0.93 | 0.88 |
| C1 | 0.86 | 0.73 | 0.69 | 0.46 | 0.93 | 0.80 |
| C2 | 0.87 | 0.74 | 0.72 | 0.50 | 0.93 | 0.84 |
| (참고) B2 | 0.89 | 0.76 | 0.78 | 0.66 | 0.93 | 0.90 |
| (참고) 박사님 backbone-only, D512 | 0.93 | 0.41 | 0.21 | 0.12 | 0.13 | 0.10 |

- 세 실행 모두 layer4는 0.93이다. 가장 낮은 곳은 layer3(0.46~0.64)이고, 성공률이 가장 낮은 C1이 layer3·tokens CKA도 가장 낮다.

### 3.4 층별 발화율 (%, obs_dump 200개)

| LIF | C0 | C1 | C2 |
|---|---:|---:|---:|
| stem act1 | 7.2 | 8.0 | 7.8 |
| layer1.0.act1 | 41.6 | 42.3 | 42.5 |
| layer1.0.act2 | 22.2 | 22.5 | 22.8 |
| layer1.1.act1 | 26.5 | 27.2 | 27.7 |
| layer1.1.act2 | 21.1 | 21.3 | 21.3 |
| layer2.0.act1 | 5.7 | 3.9 | 4.6 |
| layer2.0.act2 | 11.3 | 8.8 | 10.3 |
| layer2.1.act1 | 5.4 | 3.9 | 5.2 |
| layer2.1.act2 | 9.7 | 8.4 | 9.5 |
| layer3.0.act1 | 5.3 | 5.2 | 6.6 |
| layer3.0.act2 | 8.2 | 7.1 | 7.8 |
| layer3.1.act1 | 4.7 | 4.7 | 6.9 |
| layer3.1.act2 | 6.3 | 6.0 | 6.0 |
| layer4.0.act1 | 4.9 | 6.4 | 7.0 |
| layer4.0.act2 | 3.9 | 4.5 | 3.7 |
| layer4.1.act1 | 2.4 | 3.1 | 3.5 |
| layer4.1.act2 | 4.5 | 5.0 | 5.9 |

죽은 층(1% 미만)과 포화 층(50% 이상)은 없다. 세 실행의 분포가 거의 같다.

## 4. 최종 판정

| | 3 cm % | 1.5 cm % | mJ/에피소드 |
|---|---|---|---|
| 작은 ANN s0~s2 | 96.0 [95, 97] | 90.0 [88, 92] | 287.9 [286.7, 289.0] |
| SNN C0~C2 | **95.7 [91, 99]** | 82.7 [76, 89] | **66.8 [63.4, 68.6]** |
| 판정 기준 | ≥ 91.0 → **통과** | (참고 기준) | < 288 → **통과** |

값은 평균 [최소, 최대]다.

**같은 seed 짝 (공식)**

| 짝 | ANN 3 cm | SNN 3 cm | 차이 | ANN 1.5 cm | SNN 1.5 cm | 차이 | ANN mJ/ep | SNN mJ/ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ANN s0 대 C0 | 96 | 99 | +3 | 92 | 89 | −3 | 286.7 | 63.4 |
| ANN s1 대 C1 | 95 | 91 | −4 | 88 | 83 | −5 | 288.1 | 68.6 |
| ANN s2 대 C2 | 97 | 97 | 0 | 90 | 76 | −14 | 289.0 | 68.4 |
| 평균 [최소, 최대] | | | **−0.3 [−4, +3]** | | | −7.3 [−14, −3] | | |

- ANN 에피소드당 에너지는 forward당 28.90 mJ × 각 seed의 공식 forward 수다. ANN은 구조가 같아 forward당 값이 seed와 무관하다.
- 3 cm 판정은 평균으로 통과한다. 개별 seed로 보면 C1이 기준선(91.0%)에 딱 걸린다. C1은 반복에서도 91%였다.
- 1.5 cm는 세 짝 모두 SNN이 낮다(−3 ~ −14%p). 큐브는 목표 3 cm 안에 놓지만 1.5 cm 안에는 덜 정확히 놓는다.
- 에너지는 세 seed 모두 ANN의 22~24%다 (encoder/decoder ANN 2.88 mJ + SNN backbone 약 3.8 mJ per forward).

**표기상 주의**
- SNN은 학습이 끝난 작은 ANN(80k / 100k / 80k)에서 30k를 추가 학습했다. 총 학습량이 ANN보다 30k 많고, 증류 교사로 그 ANN을 쓴다.
- 이 결과는 "ANN을 SNN으로 바꿔 미세조정한 모델"의 성능이다. "같은 예산으로 처음부터 학습한 SNN"이 아니다.

## 5. 보정 데이터 오염의 영향: B2 대 C0

두 실행은 보정 입력만 다르다. 초기값과 교사 ANN(같은 sha256), 학습 seed 0, 설정, 학습기 논리는 같다. config 차이는 `thresholds`, `calibration`(출처 기록), `note`뿐이다 (실행 확인).

| | 보정 입력 | 선택 step | 공식 3 cm | 1.5 cm | 반복 3 cm (뒤집힘) | hard / easy | 실패 | mJ/ep | CKA layer4 / tokens | val l1_infer 30k |
|---|---|---:|---:|---:|---|---|---|---:|---|---:|
| B2 (오염, 참고) | obs_dump (공식 시드 200) | 30k | 93 | 86 | 94 (3) | 86 / 96 | grasp 5, place 1, timeout 1 | 67.8 | 0.93 / 0.90 | 0.0672 |
| C0 (깨끗) | 학습 분할 200 | 30k | 99 | 89 | 99 (0) | 96 / 100 | grasp 1 | 63.4 | 0.93 / 0.88 | 0.0674 |
| 차이 (C0 − B2) | | | **+6** | +3 | | | | −4.4 | | |

| dev 3 cm / 1.5 cm | 5k | 10k | 15k | 20k | 25k | 30k |
|---|---|---|---|---|---|---|
| B2 | 3 / 1 | 62 / 23 | 83 / 46 | 96 / 79* | 98 / 77* | 96 / 82* |
| C0 | 1 / 0 | 52 / 19 | 61 / 37 | 92 / 71 | 96 / 78* | 98 / 85* |

임계값 차이 (C0 / B2 − 1)

| 층 | 차이 |
|---|---|
| stem과 layer1~3 (12곳) | −0.6% ~ +0.2% |
| layer4.0.act1 | +0.7% |
| layer4.0.act2 | +2.1% |
| layer4.1.act1 | +5.3% |
| layer4.1.act2 | +5.0% |

**해석**
- 오염된 보정(B2)이 공식 성공률을 높였다는 증거는 없다. 오히려 깨끗한 C0가 6%p 높다.
- 그러나 이 6%p를 보정 데이터 차이 때문이라고 할 수도 없다.
  - 임계값 차이가 작고(최대 5%), val l1_infer는 사실상 같다(0.0672 대 0.0674).
  - 차이 크기는 seed만 다른 C0~C2 사이의 폭(91~99%, 8%p)보다 작다.
  - 같은 체크포인트 반복의 흔들림(최대 3개)보다는 크다.
- 즉 **이번 측정에서 오염의 영향은 학습 실행 간 변동에 묻혀 구분되지 않는다.** 크기의 상한도 이 실험으로는 정할 수 없다.
- B2의 결과와 체크포인트는 지우지 않았다 (`runs/small/b2/`, `NOTE_CONTAMINATED.txt`). 이전 보고서 맨 위에 참고용이라는 표시를 더했다.

## 6. 실행으로 확인한 것 / 확인하지 못한 것

**확인함 (실행)**
- 학습 분할 200프레임 보정 입력 생성과 검사 통과. obs_dump는 검사에서 거부됐다.
- 리팩터링한 보정 함수가 B2 임계값을 정확히 재현한다.
- 학습기가 보정 기록 없는 B2 config를 거부한다.
- 세 실행의 data_guard 기록 (1.2절)
- 이어 학습 동등성: 20 step 시험과 C1 실제 재개 구간 모두에서 loss가 비트 단위로 같았다.
- C0~C2 각 30k 학습, dev 6개, v1.2 선택, 공식 100과 반복, 에너지, CKA, 발화율 (3~5절의 모든 수치)
- ANN 체크포인트 sha256. C0의 ANN은 v1.2 tar 사본과 같다.
- 테스트 92개 통과 (기존 89 + data_guard 3). 공유 파일과 선택 규칙 변경 없음.

**확인하지 못함 / 주의**
- seed는 3개다. 평균 95.7%의 신뢰구간은 넓다 (최소 seed가 기준선 91.0%).
- B2 대 C0의 차이를 오염과 실행 변동으로 나누지 못했다. 같은 보정으로 같은 seed를 다시 학습해 실행 간 변동을 재는 실험은 하지 않았다.
- C1은 정전 때문에 20k에서 재개했다. 재개 구간 중 확인한 400 step은 중단 전과 같았지만, 20k~30k 전체가 끊김 없는 실행과 같은지는 확인할 수 없다 (중단 전 기록이 23.8k까지만 있다).
- SNN은 ANN 학습 후 30k를 더 학습했다(총 학습량이 많다). 같은 총 학습량으로 처음부터 학습한 비교는 없다.
- 에너지는 이론적 연산 에너지(45 nm 가정)다. 정규화, 뉴런 갱신, 덧셈, 메모리 접근은 빠져 있다.
- 지난 보고서의 D 후보(T 8, layer2~4만 교체)는 실행하지 않았다.

## 7. 재현

```
export MUJOCO_GL=egl TORCH_HOME=$PWD/runs/torch_cache MPLCONFIGDIR=$PWD/runs/matplotlib_cache SJ_LIF_CUDA_IMPLEMENTATION=torch
O=/media/dam2/cw_ws/spiking_act/runs
.venv/bin/python tools/snn_small/calib_obs.py --out runs/small/calib_obs_train.pt
.venv/bin/python tools/snn_small/make_clean_config.py --ann $O/act_small_n200_s0/step_080000.pt  --calib-obs runs/small/calib_obs_train.pt --train-seed 0 --name c0
.venv/bin/python tools/snn_small/make_clean_config.py --ann $O/act_small_n200_s1/step_100000.pt --calib-obs runs/small/calib_obs_train.pt --train-seed 1 --name c1
.venv/bin/python tools/snn_small/make_clean_config.py --ann $O/act_small_n200_s2/step_080000.pt  --calib-obs runs/small/calib_obs_train.pt --train-seed 2 --name c2
tools/snn_small/run_C_chain.sh        # C0 -> C1 -> C2. 완료 파일로 건너뛰고, 중단 뒤에는 last.pt에서 이어 학습
.venv/bin/python tools/snn_small/collect_c.py     # runs/small/tables_c.{md,json}
```
