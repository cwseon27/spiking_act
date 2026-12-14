# 작은 ANN 기반 backbone-only SNN: 임계값 보정, BN affine 학습, backbone 증류 (2026-12-14)

> **참고(보정 데이터 오염):** 이 보고서의 A3/B1/B2 임계값은 공식 평가 시드의 관측(obs_dump)으로 보정했다. 최종 결과는
> `reports/20261214_1955_snn_small_clean_seeds.md` (C0~C2, 학습 분할로 보정, seed 3회)를 본다. B2 결과와 체크포인트는 참고용으로 남긴다.

- 작업 폴더 `/media/dam2/cw_ws/spiking_act_1210_jay`. 브랜치 `snn/small-backbone`은 `snn/eval-v1.2`(09cbaa0, 이번에 push함)에서 갈라졌다.
- 이어지는 보고서: `reports/20261213_0430_snn_eval_v12.md` (박사님 SNN 3종 v1.2 재평가와 진단)
- 원본 저장소(`/media/dam2/cw_ws/spiking_act`, 54acbc1)는 읽기만 했다.
  - 인터페이스 계약, v1.2 선택 규칙(`tools/select_ckpt.py`), 공유 파일은 바꾸지 않았다. `git diff snn/eval-v1.2 -- sim data eval.py train.py policy/base.py policy/act configs tools/select_ckpt.py` 결과는 비어 있다.
- 그림, 표, 원자료: `reports/assets/20261214_snn_small_backbone/`

## 0. 요약

| 모델 | 공식 3 cm | 1.5 cm | 반복 3 cm | mJ/forward | mJ/에피소드 | 판정 (3 cm ≥ 91.0%, < 288 mJ) |
|---|---:|---:|---:|---:|---:|---|
| 작은 ANN (v1.2, 80k) | 96 | 92 | - | 28.90 | 286.7 | 기준 |
| **B2** (A3 + BN affine + 증류, 30k) | **93** | **86** | 94 | **6.70** | **67.8** | **통과 / 통과** |
| B1 (A3 + BN affine, 30k) | 46 | 31 | 46 | 6.08 | 75.1 | 실패 / 통과 |
| 박사님 backbone-only (D512, 90k) | 76 | 53 | 77 | 18.24 | 196.8 | 실패 / 통과 |

- **B2는 이 프로젝트에서 판정 기준 두 가지를 모두 넘은 첫 SNN이다.**
  - 에피소드당 에너지는 작은 ANN의 24%(67.8 / 286.7 mJ)다.
  - 기준과의 여유는 2%p로 작다. 공식 93%, 같은 체크포인트 반복 94%로, 3개 에피소드가 뒤집혔다.
  - 학습 seed는 0 하나뿐이다. seed 반복은 하지 않았다(7절, D).
- **학습 없이는 성공률이 0%다** (A2, A3). 작은 ANN의 ReLU를 LIF로 바꾸기만 하면 임계값을 1.0으로 두든 p99로 보정하든 dev 100개가 전부 파지 실패다.
- **증류가 차이를 만들었다.** 같은 출발점, 같은 30k step에서 결과는 다음과 같다.
  - B1(증류 없음): dev 56%, 공식 46%. backbone 출력의 CKA(ANN과 같은 정보를 담는 정도, 1이 같음)는 0.12다.
  - B2(증류): dev 96%, 공식 93%. CKA는 0.90이다.
  - 지난 보고서에서 박사님 backbone-only의 특징이 layer1부터 ANN과 크게 달라진다는 진단(CKA 0.41 → 0.10)이 있었다. 증류로 그 차이가 메워졌다 (layer4 0.93, tokens 0.90).
- 확인하지 못한 것은 8절에 모았다. 큰 것은 세 가지다.
  - seed 반복을 하지 않았다.
  - 임계값 보정에 공식 평가 관측(obs_dump)을 썼다(지시대로). 학습 영상으로 보정하면 임계값이 최대 5.4% 달라지는데, 그렇게 다시 학습한 결과는 없다.
  - T 8과 layer2~4만 교체하는 실험은 하지 않았다.

## 1. 실행 환경과 GPU 공유

- 같은 계정의 다른 Claude Code 세션(`/home/dam2/cw_ws/bpp_ws/IR_BPP`, silo_v2)이 같은 GPU에서 Isaac 작업을 돌렸다.
  - 06:10 무렵 `silo_isaac51` 프로세스 4개, 약 17 GB가 있었다.
  - **지난 보고서에서 "다른 사용자의 silo 프로세스"라고 적은 것도 이 세션의 프로세스였다** (소유자 dam2). 바로잡는다.
  - 그 세션의 파일과 프로세스는 건드리지 않았다.
- 보호 조치는 다음과 같다.
  - 모든 GPU 작업은 `tools/snn_small/queue_lib.sh`를 거쳐 한 번에 1개씩 돌렸다.
  - 작업마다 시작 전에 `nvidia-smi`로 여유 4,500 MiB 이상을 확인했다. 부족하면 최대 60분 기다리게 했다.
  - `torch.cuda.set_per_process_memory_fraction`으로 3.2 GB 상한을 걸었다 (`tools/snn_small/capped.py`, 학습기 `--gpu-mem-gb 3.2`).
  - 메모리 부족이 나면 재시도는 2번까지로 했다.
  - `nice -n 10`, `ionice -c2 -n7`, CPU 스레드 4개, DataLoader worker 2개로 제한했다.
  - 기다릴 때는 완료 파일(`*_DONE`, `results.json`, `TRAIN_DONE`) 조건만 썼다. pgrep은 쓰지 않았다.
- 결과
  - 메모리 오류는 0건이었다. 모든 작업이 attempt 0에서 끝났다 (`queue.log`).
  - 학습 중 PyTorch 할당기 최대치는 B1 1.55 GB, B2 1.62 GB였다.
  - 학습 시작 시점 GPU 전체 사용량은 B1 19.8 GB, B2 3.3 GB였다.
- 실패와 수정
  - (1) 학습기에서 `torch.device("cuda")`에 index가 없어 메모리 상한 설정이 실패했다. `cuda:0`으로 고쳤다 (시험 학습에서 발견, 본 학습 전).
  - (2) B1 마무리 단계에서 `tools/snn_v12/diag_backbone.py`의 가중치 이동량 계산이 실패했다. BN affine이 파라미터가 되면서 이름이 아니라 순서로 짝을 지은 부분이 어긋났기 때문이다. 이름으로 짝을 짓게 고치고 큐를 다시 걸었다. 끝난 단계는 완료 파일 덕분에 건너뛰었다.
  - 이전 모델(conv만 학습 파라미터)은 순서가 원래 맞았으므로, 지난 보고서의 수치는 바뀌지 않는다.

## 2. 구현 (새 코드는 `policy/spiking_act/`, `tools/snn_small/`에만 둠)

- `policy/spiking_act/small_backbone.py`
  - **backbone `spiking_resnet18_cal`**: 박사님 `SpikingBackbone`(T 4, LIF tau 2, hard reset, ATan, stem conv 1회 계산)에 LIF 17곳의 층별 임계값 θ를 더했다. θ는 config에 저장된다.
  - **threshold balancing**은 가중치 스케일링과 정확히 같은 계산이다.
    - LIF 입력을 z/θ로 나누고 임계값 1로 발화시킨다. 결과는 임계값 θ인 LIF와 spike가 같다 (테스트로 확인).
    - 그 spike를 받는 쪽은 θ를 곱한다.
      - conv는 `conv(s, θ·W) + b`로 계산한다. 그래서 에너지 계수기가 보는 입력은 {0, 1} 그대로다.
      - identity shortcut은 θ·s를 더한다. 이것은 덧셈이라 MAC이나 AC로 세지 않는다.
    - θ = 1이면 박사님 `spiking_resnet18`과 출력이 비트 단위로 같다 (테스트로 확인).
  - **norm `affine_frozen_batchnorm2d`**: running mean/var는 고정 버퍼로 두고, weight/bias만 학습한다. state_dict 키가 같아 ANN 체크포인트를 strict load할 수 있다. 추론 때는 conv에 접을 수 있으므로 에너지가 늘지 않는다.
  - 증류용으로, 단계별(layer1~4) T 평균을 ANN 단위(θ × 발화율)로 기록하는 기능(`record_stages`)이 있다.
- `policy/spiking_act/train_small.py`: 박사님 저사양 학습기(`policy/spiking_act/train.py`)와 같은 절차다.
  - microbatch 누적, L1은 유효 action 수로, KL은 표본 수로 가중한다.
  - FP16 + GradScaler(init 1024), AdamW, step 인덱스 기반 epoch 순열(`StepBatches` 재사용), 같은 val/ckpt 주기를 쓴다.
  - 더한 것은 메모리 상한, `--init-ann` strict load, `--distill`이다.
- `tools/snn_small/`
  - `calibrate.py`: A2/A3 설정과 체크포인트를 만든다.
  - `run_A.sh`, `run_B.sh`, `run_B_chain.sh`: 큐 스크립트다.
  - `capped.py`, `val_l1.py`, `make_b_configs.py`, `plot_curves.py`, `collect.py`
  - `train_obs.py`: 학습 영상으로 보정을 확인하는 데 쓴다.
- 테스트는 `policy/spiking_act/tests/test_small_backbone.py` 4개를 추가했다. 전체 89개(기존 85 + 4)가 통과한다.

## 3. A: 학습 없이 출발점 측정 (dev 100)

공통: 작은 ANN `act_small_n200_s0_step080000.pt`의 가중치를 strict load했다(step 0, 학습 없음). encoder, decoder, head는 ANN 그대로다. 에너지는 obs_dump 200개로 쟀다.

| 설정 | dev 3 cm | dev 1.5 cm | 실패 | val l1_infer | mJ/forward (backbone) | CKA stem / layer1 / 2 / 3 / 4 / tokens |
|---|---:|---:|---|---:|---:|---|
| A1 작은 ANN | 99 | 91 | drop 1 | 0.059 | 28.90 (26.02) | 기준 |
| A2 LIF 임계값 1.0 | 0 | 0 | grasp 100 | 0.691 | 5.51 (2.63) | 0.94 / 0.60 / 0.30 / 0.11 / 0.11 / 0.10 |
| A3 LIF 임계값 p99 보정 | 0 | 0 | grasp 100 | 0.636 | 5.61 (2.73) | 0.94 / 0.56 / 0.32 / 0.08 / 계산 불가* / 0.00 |

- \* A3의 layer4 출력은 spike가 하나도 없어 분산이 0이고, CKA가 정의되지 않는다(NaN). 그래서 tokens에는 input_proj의 bias만 남고 영상 정보가 없다.
- A1 dev 1.5 cm는 v1.2 선택 기록(99 / 89)과 2개 에피소드가 다르다. 같은 체크포인트이고 실행 환경만 다르다.
- encoder, decoder 에너지는 셋 모두 2.59와 0.29 mJ(ANN MAC)로 같다.

**보정 방법 (A3)**
- 각 LIF 위치에 대응하는 작은 ANN의 ReLU 출력을 obs_dump 200개 × 카메라 2개에서 모았다. 양수 값만 쓰고, 배치마다 최대 20만 개를 고정 seed로 뽑았다.
- θ는 그 **99 분위수**다 (snntoolbox의 robust normalization과 같은 "0이 아닌 활성값의 분위수").
- 사용한 값은 아래 표에 있다 (`calibration.json`에 p50, p90, p95, p99.9, max도 있다).

| LIF 위치 | 양수 비율 | p50 | **θ = p99** | p99.9 | max | A2 발화율 % | A3 발화율 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| stem act1 | 0.72 | 0.30 | 1.076 | 2.02 | 4.33 | 5.5 | 4.5 |
| layer1.0.act1 | 0.72 | 0.20 | 0.588 | 1.02 | 5.13 | 13.6 | 35.9 |
| layer1.0.act2 | 0.83 | 0.44 | 1.625 | 2.55 | 5.55 | 16.9 | 7.8 |
| layer1.1.act1 | 0.60 | 0.19 | 0.750 | 1.27 | 3.26 | 8.2 | 25.2 |
| layer1.1.act2 | 0.72 | 0.57 | 2.169 | 3.22 | 7.59 | 21.7 | 7.2 |
| layer2.0.act1 | 0.30 | 0.18 | 1.072 | 1.55 | 4.92 | 0.6 | 1.4 |
| layer2.0.act2 | 0.47 | 0.29 | 1.489 | 2.45 | 5.50 | 8.8 | 2.5 |
| layer2.1.act1 | 0.20 | 0.15 | 1.074 | 1.64 | 3.47 | 0.1 | 0.3 |
| layer2.1.act2 | 0.43 | 0.30 | 1.756 | 2.89 | 9.95 | 4.9 | 0.9 |
| layer3.0.act1 | 0.26 | 0.21 | 1.288 | 2.05 | 5.25 | 0.4 | 0.1 |
| layer3.0.act2 | 0.43 | 0.24 | 1.416 | 2.57 | 7.76 | 0.5 | 0.0 |
| layer3.1.act1 | 0.20 | 0.16 | 1.052 | 1.74 | 3.82 | 0.7 | 0.6 |
| layer3.1.act2 | 0.37 | 0.25 | 1.629 | 2.74 | 7.98 | 1.6 | 0.5 |
| layer4.0.act1 | 0.16 | 0.16 | 1.031 | 1.69 | 3.53 | 0.1 | 0.1 |
| layer4.0.act2 | 0.14 | 0.32 | 2.248 | 4.06 | 10.02 | 0.9 | 0.0 |
| layer4.1.act1 | 0.14 | 0.13 | 1.205 | 2.13 | 4.89 | 0.1 | 0.0 |
| layer4.1.act2 | 0.32 | 1.34 | **14.058** | 24.71 | 71.85 | 43.9 | 0.0 |

**해석**
- T = 4이고 누설이 있는 LIF(tau 2, 입력 감쇠 없음, hard reset)는 입력이 일정할 때 평균 출력이 {0, 0.25, 0.5, 1}배밖에 되지 않는다.
- 입력이 θ의 0.53배 미만이면 아예 발화하지 않는다.
- p99 기준이면 대부분의 활성값(p50 ≈ 0.1~0.2 θ)이 0이 된다. 특히 마지막 층은 θ가 14라 전혀 발화하지 않는다.
- p99 보정은 긴 T와 누설 없는 뉴런을 전제로 한 방법이라 이 설정에는 맞지 않는다.

**B1 출발점 선택**
- 두 설정의 dev가 0 / 0으로 같다. 그래서 결과를 보기 전에 정해 둔 순서(dev 3 cm → dev 1.5 cm → val l1_infer가 낮은 쪽)를 적용했다.
- A3(0.636)가 A2(0.691)보다 낮아 A3로 정했다. CKA는 참고로만 보고 판단에 쓰지 않았다.
- A3가 마지막 층이 꺼진 상태로 출발한다는 점은 위와 같다. A2에서 출발한 B 실험은 하지 않았다.

## 4. B: 학습 (30k, micro-batch 2 × 4, 5k마다 체크포인트, seed 0)

**공통**
- config는 `configs/b1.yaml`, `configs/b2.yaml`이다. A3 설정에 `backbone_norm: affine_frozen_batchnorm2d`를 더했다.
- 모든 파라미터를 학습한다. lr과 lr_backbone 1e-5, weight decay 1e-4, kl 10, 스케줄과 grad clipping 없음으로, 작은 ANN과 같은 학습 설정이다.
- 정밀도는 FP16, effective batch는 8이다. 초기값은 작은 ANN 80k이고, θ는 고정(학습하지 않음)이다.
- val은 학습기와 같은 400개, 1k마다 쟀다.

| | B1 | B2 |
|---|---|---|
| 추가 손실 | 없음 | λ · mean_{layer1..4} MSE(SNN θ·발화율 T 평균, ANN 출력) |
| λ | - | **0.3875** = 처음 100 step 평균 L1 0.4964 / 평균 MSE 1.2808 (그동안은 λ = 0으로 학습) |
| 증류 MSE 추이 | - | 1.28 (시작) → 0.96 (5k) → 0.58 (10k) → 0.43 (20k) → 0.39 (30k) |
| 시간 (step당) | 06:12~08:05, 1시간 53분 (0.227 s) | 08:13~09:49, 1시간 36분 (0.191 s) |
| 할당기 최대 | 1.55 GB | 1.62 GB |
| FP16 건너뛴 업데이트 | 6회 | 6회 |
| 마지막 train L1 (1k 평균) / val l1_infer | 0.096 / 0.082 | 0.070 / 0.067 (최소 0.0646, 29k) |

- 증류 교사는 작은 ANN backbone(80k, 고정, eval)의 trunk다.
- 처음 100 step의 L1 평균이 B1과 B2에서 소수점 끝자리까지 같다 (0.49637747). λ를 정하는 동안 두 실행이 같은 경로였다는 뜻이다.

![학습 곡선](assets/20261214_snn_small_backbone/curves.png)

그림을 읽을 때 주의할 점이 있다.
- 검정선(작은 ANN)과 초록선(박사님 backbone-only)은 **ImageNet 초기값에서 시작한 처음 30k**다.
- B1과 B2는 **작은 ANN 80k에서 이어** 시작한다. 같은 x축이지만 출발점이 다르다.
- B1의 val은 30k에서 0.082로 ANN의 30k(0.074)에 가깝다. 그런데 dev는 56% 대 ANN 30k 100%다. val L1만으로는 정밀 파지 성능을 가늠하기 어렵다는 지난 보고서의 관찰이 반복된다.

## 5. C: 평가

### 5.1 체크포인트 선택 (`tools/select_ckpt.py`, dev 100, v1.2 규칙 그대로)

이번 학습은 5k 간격이라 **후보가 6개**(5k~30k)다. 기준선의 10k 간격 10개와 다르다. 순위 규칙은 그대로다.

| step | 5k | 10k | 15k | 20k | 25k | 30k | 선택 |
|---|---|---|---|---|---|---|---|
| B1 dev 3 cm / 1.5 cm | 0 / 0 | 2 / 1 | 8 / 3 | 31 / 17 | 39 / 31 | **56 / 43*** | 30k (후보 1개) |
| B2 dev 3 cm / 1.5 cm | 3 / 1 | 62 / 23 | 83 / 46 | 96 / 79* | 98 / 77* | **96 / 82*** | 30k (후보 20k, 25k, 30k 중 1.5 cm 최고) |

\* 후보 (3 cm ≥ 실행 최고 − 2%p)

- B1은 30k에서도 dev가 오르는 중이었다.
- B2는 20k부터 평탄하다.
- 그림: `assets/.../b1/ckpt_selection.png`, `assets/.../b2/ckpt_selection.png`

### 5.2 공식 100개, 반복, 에너지, 판정

| 모델 | 선택 step | 공식 3 cm | 1.5 cm | 반복 3 cm (뒤집힌 수) | hard / easy 3 cm | 실패 | forward/ep | mJ/forward | mJ/ep | 판정 |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---|
| 작은 ANN (v1.2) | 80k | 96 | 92 | - | 86 / 100 | grasp 2, drop 1, timeout 1 | 9.92 | 28.90 | 286.7 | - |
| B1 | 30k | 46 | 31 | 46 (0) | 21 / 56 | grasp 52, drop 2 | 12.34 | 6.08 | 75.1 | 3 cm X, 에너지 O |
| **B2** | 30k | **93** | 86 | 94 (3) | 86 / 96 | grasp 5, place 1, timeout 1 | 10.12 | 6.70 | **67.8** | **3 cm O, 에너지 O** |
| 박사님 backbone-only (D512) | 90k | 76 | 53 | 77 (1) | 75 / 76 | grasp 22, place 1, timeout 1 | 10.79 | 18.24 | 196.8 | 3 cm X, 에너지 O |

- 첫 결과가 공식값이다. 반복은 같은 체크포인트, 같은 시드로 한 번 더 돌린 것이다.
- B2에서 뒤집힌 에피소드는 3개다: 100039(실패 → 성공), 100056(성공 → 실패), 100094(실패 → 성공). 흔들림은 ±3 에피소드 정도다.
- 에너지는 `energy/`(박사님 추정기)로 쟀다. 입력은 small_ann/obs_dump.pt 200개, 에피소드당 값은 forward당 × 공식 평가의 에피소드당 forward 수다. 4.6 pJ/MAC, 0.9 pJ/AC 기준이다.
- B2 에너지 6.70 mJ/forward의 구성
  - backbone 3.82 mJ: stem conv 아날로그 MAC 1.66 + spike AC 2.16
  - encoder 2.59 mJ, decoder 0.29 mJ (ANN)
  - B1은 backbone AC가 적어(발화율이 낮아) 6.08이다.
- 판정 기준은 v1.2 문서의 값(3 cm ≥ 91.0%, 에피소드당 287.9 mJ 미만, 작은 ANN 3 seed 평균 기준)이다.

**B2 실패 7개**

| seed | 유형 | 영역 | 파지 yaw 오프셋 | 최종 xy 거리 |
|---:|---|---|---:|---:|
| 100009 | timeout | easy | 31° | 3.5 cm |
| 100031 | grasp | hard | 44° | 11.6 cm |
| 100039 | place | easy | 32° | 5.2 cm |
| 100046 | grasp | hard | 41° | 14.6 cm |
| 100058 | grasp | hard | 36° | 9.2 cm |
| 100068 | grasp | hard | 44° | 11.1 cm |
| 100094 | grasp | easy | 34° | 10.5 cm |

- 실패는 yaw 오프셋이 큰 경우(31~44°)에 몰려 있다. 영역으로는 hard 4, easy 3이다.
- 작은 ANN의 실패 4개(전부 hard)와 겹치는 것은 100031 하나다.
- 박사님 backbone-only와 B1은 실패가 영역과 상관없이 퍼져 있었다. B2는 ANN처럼 어려운 자세 쪽으로 실패가 모인다.
- 영상(성공 3개, 유형별 실패 1개)은 `runs/small/b2/eval_official/`에 있다(git 제외).

### 5.3 backbone 단계별 CKA (기준 ANN과 같은 obs_dump 200개, SNN은 T 평균)

| 모델 | stem | layer1 | layer2 | layer3 | layer4 | tokens | 기준 ANN |
|---|---:|---:|---:|---:|---:|---:|---|
| A2 (학습 전, θ 1) | 0.94 | 0.60 | 0.30 | 0.11 | 0.11 | 0.10 | 작은 ANN s0 |
| A3 (학습 전, p99) | 0.94 | 0.56 | 0.32 | 0.08 | 계산 불가 | 0.00 | 작은 ANN s0 |
| B1 | 0.92 | 0.45 | 0.20 | 0.15 | 0.15 | 0.12 | 작은 ANN s0 |
| **B2** | 0.89 | **0.76** | **0.78** | **0.66** | **0.93** | **0.90** | 작은 ANN s0 |
| 박사님 backbone-only | 0.93 | 0.41 | 0.21 | 0.12 | 0.13 | 0.10 | D512 ANN s0 (지난 보고서) |

- 참고로 seed만 다른 D512 ANN 두 개 사이는 layer4 0.83, tokens 0.78이었다 (지난 보고서).
- B2의 backbone 출력은 그 수준을 넘어 교사와 비슷하다.
- B1과 박사님 모델은 L1만으로 학습하면 다른 표현으로 흘러간다는 점에서 같은 양상이다.

### 5.4 층별 발화율 (공식 obs 200개, %)

| 모델 | stem | l1.0.a1 | l1.0.a2 | l1.1.a1 | l1.1.a2 | l2.0.a1 | l2.0.a2 | l2.1.a1 | l2.1.a2 | l3.0.a1 | l3.0.a2 | l3.1.a1 | l3.1.a2 | l4.0.a1 | l4.0.a2 | l4.1.a1 | l4.1.a2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 6.4 | 35.4 | 10.6 | 22.2 | 10.4 | 2.3 | 5.8 | 1.6 | 4.3 | 2.8 | 4.2 | 3.5 | 5.8 | 4.6 | 4.0 | 5.2 | 6.3 |
| B2 | 7.4 | 41.2 | 22.8 | 26.0 | 21.0 | 5.8 | 11.8 | 5.7 | 9.7 | 5.4 | 8.5 | 4.5 | 6.5 | 4.4 | 3.6 | 2.4 | 4.7 |

- 학습 후에는 1% 미만(죽은 층)도, 50% 이상(포화)도 없다.
- A3에서 꺼져 있던 layer3~4가 BN affine 학습으로 다시 발화한다 (B1, B2 공통).

## 6. 해석

- **임계값을 맞추는 것만으로는 부족하고, 표현을 맞추는 것이 결정적이다.** A2 → A3(보정)는 학습 전 성능을 바꾸지 못했다(둘 다 0%). B1(BN affine 학습)은 발화를 되살렸지만, 표현은 ANN과 다른 곳으로 갔다(CKA 0.12).
  - B2는 같은 조건에 단계별 증류만 더해 표현(CKA 0.90)과 성공률(93%)을 함께 회복했다.
  - 지난 보고서의 진단 c(특징이 layer1부터 갈라짐)가 원인이었다는 것을 개입으로 확인한 결과다.
- **p99 보정의 역할은 증류의 단위를 맞추는 것이다.** θ × 발화율이 ANN 활성값과 같은 단위가 되어, MSE 증류가 그대로 성립한다.
  - θ를 1로 둔 채 증류하면(A2 출발) 어떤 결과가 나올지는 시험하지 않았다.
- **에너지**
  - 작은 설정(D256)으로 encoder와 decoder가 작아지고(2.88 mJ), backbone이 SNN(3.82 mJ)이 되면서 forward당 6.70 mJ가 됐다.
  - 이는 박사님 backbone-only(18.24, D512)의 37%, 작은 ANN(28.90)의 23%다.
  - forward 수(10.1)도 ANN(9.9)과 비슷해, 에피소드당 이득이 그대로 유지된다.
- **여유가 작다.** 공식 93%는 기준 91%보다 2개 에피소드 높고, 같은 체크포인트의 흔들림은 ±3개 정도다. 작은 ANN(96%)에도 3%p 못 미친다.
  - "기준을 넘는다"고 말하려면 seed 반복이 먼저다.

## 7. D: 다음 단계 제안 (실행하지 않음)

| 순위 | 실험 | 목적 | 예상 시간 (이 GPU, 공유 중) | 예상 메모리 | 예상 에너지 |
|---|---|---|---|---|---|
| 1 | **seed 반복 1, 2** (B2와 같은 설정, 학습 seed만 변경) | 93%가 우연인지 확인. 3 seed 평균으로 판정 | run당 학습 약 1.6시간 + 평가 약 10분 → 순서대로 약 3.6시간 | B2와 같음 (할당기 약 1.6 GB) | B2와 비슷 (약 65~70 mJ/ep) |
| 2 | (추가 제안) 학습 영상으로 θ를 다시 보정하고 B2를 재학습 | 공식 관측을 보정에 쓴 영향 제거. θ 차이는 최대 5.4% (8절) | 약 1.8시간 | 같음 | 같음 |
| 3 | layer2~4만 교체 (stem과 layer1은 ANN) | seed 반복에서 91%를 자주 못 넘을 때의 대안 (B2 CKA가 낮은 층은 layer1 0.76, layer3 0.66) | 약 1.8시간 (+ 코드 소량) | 약간 감소 | ANN stem+layer1 8.17 mJ로 바뀌어 약 11.9 mJ/forward, 약 120 mJ/ep (< 288) |
| 4 | T 8 | 정밀도(1.5 cm) 개선 시도. 기준은 이미 넘으므로 우선순위가 낮다 | 약 3.2시간 (step당 약 2배) | 약 2.8~3.2 GB로 추정, 상한 3.2 GB에 걸릴 수 있음 (미측정) | backbone AC 약 2배, 약 8.9 mJ/forward, 약 90 mJ/ep |

- 1번은 판정의 근거를 만드는 실험이라 맨 앞에 둔다.
  - 1번에서 두 seed가 모두 91% 이상이면 2번만 더하면 된다. 3, 4번은 보고서용 비교로만 의미가 있다.
  - 1번에서 91%를 못 넘는 seed가 있으면 3번(표현 손실이 큰 층을 ANN으로 남김)을 먼저, 4번을 그다음에 한다.
- "seed"는 학습 seed(데이터 순서, dropout, CVAE 표본)를 뜻한다. 초기값은 작은 ANN s0 그대로다.
  - 작은 ANN s1, s2(v1.1)에서 출발하는 반복은 ANN 쪽 변동까지 포함하는 더 강한 확인이다. 시간은 같다.

## 8. 실행으로 확인한 것 / 확인하지 못한 것

**확인함 (실행)**
- `snn/eval-v1.2` push (원격 새 브랜치), `snn/small-backbone` 생성
- 테스트 89개 통과. θ = 1 동등성, NormLIF와 임계값 θ LIF의 spike 일치, 에너지 계수기의 이벤트 입력 검사, affine BN의 키와 학습 여부를 포함한다.
- A1~A3 dev 100, 에너지, CKA, val l1_infer (3절의 모든 수치)
- B1, B2 30k 학습, dev 6개씩, `select_ckpt.py` v1.2 선택, 공식 100과 반복, 에너지, CKA (4~5절의 모든 수치)
- 학습 영상 200프레임으로 보정했을 때의 θ 차이 (`calibration_train_check.json`)
  - 대부분 1.6% 이내다.
  - layer4.0.act2는 +1.6%, layer4.1.act1은 +5.4%, layer4.1.act2는 +5.0%다.
- 원본 저장소 변경 없음(54acbc1, clean). 공유 파일과 선택 규칙 변경 없음. 메모리 오류 0건.

**확인하지 못함 / 주의**
- **seed 반복이 없다.** 학습 seed 0 한 번의 결과다. 93%의 신뢰 범위를 말할 수 없다.
- **θ 보정에 공식 평가 시드의 관측(obs_dump, seed 100000~)을 썼다.** 지시대로이고 라벨 없는 영상 통계 17개 값이지만, 시험 데이터를 본 셈이다.
  - 학습 영상으로 보정한 θ로 다시 학습한 결과는 없다. 위의 차이만 쟀다.
- A2에서 출발한 B1/B2, θ 학습, 다른 분위수(p99.9 등)는 시험하지 않았다. 출발점은 동점 규칙으로 정했다.
- 학습 곡선의 작은 ANN과 박사님 곡선은 ImageNet 초기값에서 시작한 실행이다. B1과 B2는 작은 ANN 80k에서 이어 학습한 것이라, 같은 step에서도 총 학습량이 다르다.
- T 8, layer2~4만 교체, T 8의 메모리는 실행하지 않았다(추정만).
- 에너지는 이론적 연산 에너지(45 nm 가정)다. 정규화, 뉴런 갱신, 덧셈, 메모리 접근은 빠져 있다.
  - identity shortcut의 θ 배율은 덧셈 크기만 바꾸는 것으로 보고 세지 않았다.
- A1 dev 1.5 cm가 원본 기록과 2개 다른 원인(환경별 비결정성)은 따로 조사하지 않았다.

## 9. 재현

```
export MUJOCO_GL=egl TORCH_HOME=$PWD/runs/torch_cache MPLCONFIGDIR=$PWD/runs/matplotlib_cache SJ_LIF_CUDA_IMPLEMENTATION=torch
REF=runs/v12/ref/snn-act_act_baseline_v1.2/small_ann     # v1.2 인계 tar
.venv/bin/python tools/snn_small/calibrate.py --ann $REF/act_small_n200_s0_step080000.pt --obs $REF/obs_dump.pt --out runs/small
tools/snn_small/run_A.sh                                     # -> runs/small/A_DONE
.venv/bin/python tools/snn_small/val_l1.py --ckpt runs/small/a2/step_000000.pt --ckpt runs/small/a3/step_000000.pt --out runs/small/diag/val_A.json
.venv/bin/python tools/snn_small/make_b_configs.py --start a3
tools/snn_small/run_B_chain.sh                               # B1 -> B2, 각각 학습 -> dev 6 -> 선택 -> 공식 -> 반복 -> 에너지 -> CKA
.venv/bin/python tools/snn_small/collect.py                  # runs/small/tables.{md,json}
.venv/bin/python tools/snn_small/plot_curves.py --ann <원본>/runs/act_small_n200_s0/metrics.jsonl \
    --run B1=runs/small/b1/metrics.jsonl --run "B2 (증류)=runs/small/b2/metrics.jsonl" \
    --run "박사님 backbone-only (D512)=runs/v12/backbone_only/metrics.jsonl" --out runs/small/curves.png
```

산출물(`runs/small/`, 체크포인트, 영상)은 git에 올리지 않았다. B2 선택 체크포인트는 `runs/small/b2/step_030000.pt`다.
