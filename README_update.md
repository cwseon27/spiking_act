# 2026-12-10 담당 B 업데이트 — `1210_jay`

담당 B 범위의 Spiking ACT 구현, 두 케이스의 학습·평가 및 추론 에너지 비교를 완료했다.
두 모델 모두 **T=4 hybrid SNN**이며, decoder/head/CVAE는 ANN을 사용한다.

## 완료한 작업

- **Encoder만 SNN**: signed LIF 기반 attention projection/FFN과 상태 초기화를 구현했다.
- **Encoder + backbone SNN**: ResNet18 활성화를 LIF로 교체하고 ImageNet 가중치와 FrozenBatchNorm을 보존했다.
- 각 모델의 **1개 에피소드 과적합 10k iteration + seed 0 롤아웃**을 통과했다.
  - Encoder: 176 step 성공, 최종 xy 오차 2.95 mm.
  - Encoder + backbone: 175 step 성공, 최종 xy 오차 2.02 mm.
- 공통 데이터 **train 200 / val 20**, 학습 seed 0으로 각각 **30k iteration** 본 학습을 완료했다.
  - AdamW, lr/backbone lr=1e-5, weight decay=1e-4, L1+10 KL.
  - hidden 512 / heads 8 / FFN 3200 / encoder 4층 / decoder 1층 / chunk 40.
  - RTX 3050 Laptop GPU 4 GB, FP16, microbatch 2, gradient 누적으로 유효 배치 8.
  - 각 실행에서 AMP overflow로 6회 update를 건너뛰어 실제 optimizer update는 각각 29,994회다.
- **Dev 20개 시드**로 체크포인트를 선택·고정한 뒤 **공식 100개 시드**로 평가했다.
  - 두 케이스 모두 30,000-step 체크포인트가 선택됐다.
  - Dev: 200000~200019, 공식: 100000~100099.
  - 공용 `eval.py`, `exec_horizon=20`, temporal ensembling=false를 사용했다.
- 동일한 실제 관측 **64개**로 ANN/SNN 공통 에너지 추정기를 실행했다.
- 학습 전 기존+신규 **71개 테스트 통과**, 원본 데이터 220개 검증 오류 0.

## 최종 결과

| 항목 | Encoder만 SNN | Encoder + backbone SNN |
|---|---:|---:|
| 공식 성공률, 3 cm | **96/100 (96%)** | 41/100 (41%) |
| 참고 성공률, 1.5 cm | **76/100 (76%)** | 29/100 (29%) |
| 최종 xy 거리 중앙값, 전체 100개 | **9.03 mm** | 110.73 mm |
| 평균 forward/에피소드 | 10.09 | 12.82 |
| 추정 에너지/forward | 33.818 mJ | **10.608 mJ** |
| 추정 에너지/에피소드 | 341.224 mJ | **135.996 mJ** |
| GPU forward 지연 평균 | **23.81 ms** | 35.47 ms |

backbone 추가 변환 시 추정 에너지는 forward당 **68.63%**, 에피소드당 **60.14%** 감소했지만,
성공률은 **55%p 하락**했다. 이번 설정에서 성공률을 우선하면 encoder만 SNN인 구성이 적합하다.
에너지는 45 nm/32-bit 연산 단가(MAC 4.6 pJ, AC 0.9 pJ)를 적용한 **이론 추정**이며 GPU 전력 실측이 아니다.
ANN은 미학습 구조의 연산량 기준(40.826 mJ/forward)만 사용했고, 학습된 ANN 성공률과는 비교하지 않았다.

## 보고서와 구현 경로

| 내용 | 이 브랜치에 포함된 경로 |
|---|---|
| 최종 비교 보고서·실패 분석 | [policy/spiking_act/RESULTS.md](policy/spiking_act/RESULTS.md) |
| 구현 구조·학습/평가 재현 명령·검증 기록 | [policy/spiking_act/EXPERIMENTS.md](policy/spiking_act/EXPERIMENTS.md) |
| 학습 곡선·성공률/에너지 그래프 | [policy/spiking_act/assets/results_t4_seed0.png](policy/spiking_act/assets/results_t4_seed0.png) |
| 그래프 및 실패 프레임 생성 코드 | [policy/spiking_act/plot_results.py](policy/spiking_act/plot_results.py) |
| 정량 비교 요약 JSON | [policy/spiking_act/results/1210_jay/comparison.json](policy/spiking_act/results/1210_jay/comparison.json) |
| 원본 경로·공개 경로·SHA-256 대응표 | [policy/spiking_act/results/1210_jay/sources.json](policy/spiking_act/results/1210_jay/sources.json) |
| 학습 당시 코드/설정/통계 33개 해시 | [policy/spiking_act/results/1210_jay/training_manifest.json](policy/spiking_act/results/1210_jay/training_manifest.json) |
| 두 모델 설정 | [encoder.yaml](policy/spiking_act/configs/encoder.yaml), [encoder_backbone.yaml](policy/spiking_act/configs/encoder_backbone.yaml) |
| SNN 정책·모듈·학습/선택 실행기 | [policy/spiking_act/](policy/spiking_act/) |
| 공통 에너지 추정기 | [energy/profile.py](energy/profile.py), [energy CLI](energy/__main__.py) |

![학습 곡선과 성공률·추정 에너지 비교](policy/spiking_act/assets/results_t4_seed0.png)

## 그래프·표·실패 장면의 소스와 출처

아래 공개용 파일은 `runs/b_t4/`에서 완료된 실제 실행의 작은 결과 파일을 복사한 것이다.
텍스트 메타데이터의 로컬 workspace 절대 경로 접두사만 제거했으며 수치는 바꾸지 않았다.
변환 전·후 SHA-256과 원본 경로는 [sources.json](policy/spiking_act/results/1210_jay/sources.json)에 기록했다.

| 보고서 자료 | 공개된 수치/소스 경로 | 실행 당시 원본 경로 및 사용 필드 |
|---|---|---|
| Encoder 학습 곡선 | [encoder/metrics.jsonl](policy/spiking_act/results/1210_jay/encoder/metrics.jsonl) | `runs/b_t4/encoder/metrics.jsonl`: `step`, train의 `l1`, val의 `l1_infer` |
| Encoder+backbone 학습 곡선 | [encoder_backbone/metrics.jsonl](policy/spiking_act/results/1210_jay/encoder_backbone/metrics.jsonl) | `runs/b_t4/encoder_backbone/metrics.jsonl`: 같은 필드 |
| 공식 성공률·거리·forward 횟수 | [Encoder 평가](policy/spiking_act/results/1210_jay/encoder/official_results.json), [Encoder+backbone 평가](policy/spiking_act/results/1210_jay/encoder_backbone/official_results.json) | `runs/b_t4/<case>/eval_official/results.json`: `summary`와 100개 `episodes` |
| 추정 에너지·모듈별 연산량·층별 발화율 | [Encoder 에너지](policy/spiking_act/results/1210_jay/encoder/energy.json), [Encoder+backbone 에너지](policy/spiking_act/results/1210_jay/encoder_backbone/energy.json) | `runs/b_t4/<case>/energy.json`: `total`, `modules`, `layers`, `firing_rates`, `energy_per_episode_mj` |
| ANN 구조 연산량 기준 | [ann_energy.json](policy/spiking_act/results/1210_jay/ann_energy.json) | `runs/b_t4/ann_energy.json`: 미학습 ANN, 8.875266048 GMAC |
| Dev 체크포인트 선택 이력 | [Encoder 선택](policy/spiking_act/results/1210_jay/encoder/selection.json), [Encoder+backbone 선택](policy/spiking_act/results/1210_jay/encoder_backbone/selection.json) | `runs/b_t4/<case>/selection.json`: dev 성공률 → 동률이면 xy 거리 중앙값 |
| 실제 적용된 학습 설정 | [Encoder config](policy/spiking_act/results/1210_jay/encoder/config.yaml), [Encoder+backbone config](policy/spiking_act/results/1210_jay/encoder_backbone/config.yaml) | `runs/b_t4/<case>/config.yaml`: CLI 덮어쓰기를 반영한 설정과 실행 버전 |
| 과적합 검증 | [Encoder 과적합](policy/spiking_act/results/1210_jay/encoder/overfit_results.json), [Encoder+backbone 과적합](policy/spiking_act/results/1210_jay/encoder_backbone/overfit_results.json) | `runs/b_t4/overfit_<case>/eval_seed0/results.json`: 비공식 학습 seed 0 검증 |
| 실패 장면 seed 100001 | [failure_seed100001_frames.png](policy/spiking_act/assets/failure_seed100001_frames.png) | `runs/b_t4/encoder_backbone/eval_official/video_seed100001_fail.mp4`의 frame 0/60/100/140/200/300 |
| 실패 장면 seed 100002 | [failure_seed100002_frames.png](policy/spiking_act/assets/failure_seed100002_frames.png) | 같은 폴더의 `video_seed100002_fail.mp4`, 같은 frame index |

에너지 비교 입력은 두 모델 모두 `runs/b_t4/encoder/eval_official/obs_dump.pt`의 같은 실제 관측 64개다.
입력 파일 SHA-256은 `70c3a4e0f9fdfd59ea0816bd79d72713e89b71c56cabe374bef27104a4917291`이다.
에피소드 에너지는 **공통 관측의 평균 에너지/forward × 해당 정책의 공식 평가 평균 forward 횟수**로 계산했다.
추정 범위와 제외 항목은 [최종 보고서](policy/spiking_act/RESULTS.md)와 [공통 비교 규칙](HANDOFF.md#10-에너지-비교-규칙)에 있다.

## 그래프 재생성

저장소 루트에서 실행한다. 공개된 수치 파일만으로 그래프를 다시 만들 수 있다.

```bash
uv sync --extra snn
uv run python policy/spiking_act/plot_results.py
```

출력: `policy/spiking_act/assets/results_t4_seed0.png`.
게시 전 원본 그래프와 재생성 그래프의 SHA-256이 완전히 같음을 확인했다.

원본 실패 영상이 있는 로컬 환경에서는 실패 장면도 재생성할 수 있다.

```bash
uv run python policy/spiking_act/plot_results.py \
  --failure-video \
  runs/b_t4/encoder_backbone/eval_official/video_seed100001_fail.mp4 \
  runs/b_t4/encoder_backbone/eval_official/video_seed100002_fail.mp4
```

전체 학습 재현에는 공용 HDF5 데이터와 GPU 환경이 필요하다. 새 출력 폴더를 사용한다.

```bash
uv run python -m policy.spiking_act.run \
  --out runs/b_t4_reproduce_1210_jay --micro-batch-size 2 --device cuda
```

## 로컬 전용 원본 위치

체크포인트, 원본 관측 `.pt`, HDF5 및 영상은 기존 저장소 규칙에 따라 git에 포함하지 않는다.

| 원본 | 로컬 경로 |
|---|---|
| 공용 에피소드 데이터 | `data/episodes/episode_000000.hdf5` ~ `episode_000219.hdf5` |
| 선택된 Encoder 모델 | `runs/b_t4/encoder/selected.pt` |
| 선택된 Encoder+backbone 모델 | `runs/b_t4/encoder_backbone/selected.pt` |
| 공통 실제 관측 64개 | `runs/b_t4/encoder/eval_official/obs_dump.pt` |
| 원본 종합 결과·상태 | `runs/b_t4/summary.json`, `runs/b_t4/status.json` |
| 정책별 원본 영상 3개 | `runs/b_t4/<case>/eval_official/video_seed*.mp4` |

이번 결과는 학습 seed 1개, T=4, 30k iteration 조건의 비교다. 보고서와 생성 코드·작은 수치 파일·PNG는 이 브랜치에 함께 포함했다.
