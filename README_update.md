# 담당 B 학습 결과 업데이트 — `1210_jay`

## 2026-12-12 추가: 세 케이스 100k 비교 완료

**Backbone-only의 10k 과적합 검증과 100k 본 학습·평가·에너지 계산까지 완료했다.**
Backbone-only 완료 시각은 2026-12-12 09:54 한국시간이다. 세 모델 모두 총 100k iteration 학습 예산을 완료했다.

| 케이스 | Backbone | Policy encoder | Decoder / head / CVAE |
|---|---|---|---|
| Encoder-only | ANN | SNN, T=4 | ANN |
| Encoder+backbone | SNN, T=4 | SNN, T=4 | ANN |
| Backbone-only | **SNN, T=4** | **ANN** | ANN |

ANN 모듈은 기존 구조를 사용하며 각 실험에서 함께 학습했다. 학습된 ANN ACT 가중치를 가져와 변환한 실험은 아니다.

### 학습·선택·SNN/ANN 경계

- 공통 조건: train 200 / val 20, seed 0, hidden 512, heads 8, FFN 3200, encoder 4층, decoder 1층, latent 32, chunk 40.
- AdamW lr/backbone lr=1e-5, weight decay=1e-4, L1+10 KL, FP16, microbatch 2, 유효 배치 8, RTX 3050 Laptop 4 GB.
- Encoder-only / Encoder+backbone은 기존 30k 상태에서 optimizer·AMP scaler·RNG·sampler를 복원해 70k를 추가했다.
- Backbone-only는 **1개 에피소드 10k 과적합 검사**를 통과한 뒤, **별도 초기화한 모델**을 100k 학습했다.
  - 과적합 seed 0: 175 step 성공, forward 9회, 최종 xy 오차 **4.21 mm**. 이 가중치를 본 학습에 넘기지 않았다.
- 모든 backbone에 ImageNet 초기화를 사용했다. 본 학습 종료는 고정 100k이며 loss 기반 early stopping은 없다.
- Dev 200000~200019 성공률 우선, 동률이면 xy 중앙값으로 선택한 후 같은 공식 100000~100099로 평가했다.
- SNN backbone은 `mean_t(input_proj(spikes_t))`로 시간축을 제거한 실수 토큰을 반환한다.
  Backbone-only의 ANN encoder는 이 `(B,N,D)` 토큰을 받는다. SNN encoder도 `mean_t(hidden_t)`를 ANN decoder에 전달한다.
  이 평균 readout은 기존부터 구현된 동작이며, 이번 비교에서 readout 방식을 바꿔 성공률 개선을 검증한 것은 아니다.

### 선택 모델의 성공률·추정 에너지

성공률과 에너지는 **dev에서 선택된 체크포인트** 기준이며, 마지막 100k 모델의 loss와 구분한다.
공용 `eval.py`, exec_horizon=20, temporal ensembling=false를 사용했다.

| 항목 | Encoder-only | Encoder+backbone | Backbone-only |
|---|---:|---:|---:|
| 공식 성공률, 3 cm | **99/100 (99%)** | **55/100 (55%)** | **76/100 (76%)** |
| 참고 성공률, 1.5 cm | 90% | 23% | 55% |
| 선택 체크포인트 | 80k | 100k | 90k |
| 최종 xy 거리 중앙값, 전체 100개 | 7.06 mm | 25.65 mm | 13.57 mm |
| 평균 forward/에피소드 | 9.97 | 12.26 | 10.95 |
| 추정 에너지/forward | 33.730 mJ | 10.630 mJ | 18.241 mJ |
| 추정 에너지/에피소드 | 336.292 mJ | 130.321 mJ | 199.740 mJ |
| GPU forward 지연 평균 | 23.37 ms | 34.06 ms | 23.44 ms |

이번 조건에서 Backbone-only는 **성공률과 추정 에너지 모두 다른 두 케이스 사이**에 위치했다.
모든 행에 같은 실제 관측 64개를 사용했다. 에피소드 에너지는 평균 mJ/forward × 공식 평가 평균 forward 횟수다.
45 nm/32-bit MAC 4.6 pJ, AC 0.9 pJ의 산술 이론 추정이며 GPU 전력 실측이 아니다.
정규화·softmax·bias·뉴런 갱신·원소 덧셈·메모리 접근·전처리·CVAE는 집계에서 제외했다.
공통 입력은 로컬 `runs/b_t4/encoder/eval_official/obs_dump.pt`이며 SHA-256은
`70c3a4e0f9fdfd59ea0816bd79d72713e89b71c56cabe374bef27104a4917291`이다.
학습된 ANN baseline 성공률은 포함하지 않았고, 학습 seed 1개 결과로 모듈별 차이의 원인을 분리해 검증하지 않았다.

### 마지막 100k 모델의 loss

총 loss = `L1 + 10 × KL`. 아래는 각 모델의 **마지막 100k iteration** 로그다.

| 지표 | Encoder-only | Encoder+backbone | Backbone-only |
|---|---:|---:|---:|
| Train 총 loss | 0.034482 | 0.052672 | 0.056246 |
| Train L1 | 0.034071 | 0.052268 | 0.055779 |
| Validation 총 loss | 0.058871 | 0.078843 | 0.072405 |
| Validation 추론 L1 | 0.058584 | 0.078648 | 0.072205 |
| 실제 optimizer update | 99,959 | 99,962 | 99,965 |

### 세 케이스 보고서·그래프와 소스 경로

| 자료 | 이 브랜치에 포함된 경로 | 원본/출처 |
|---|---|---|
| 세 케이스 종합 보고서 | [세 케이스 RESULTS.md](policy/spiking_act/results/1210_jay_three_case_100k/RESULTS.md) | 아래 각 실행의 공개된 수치 스냅샷에서 생성 |
| 세 케이스 학습 곡선·성공률/에너지 그래프 | [comparison.png](policy/spiking_act/results/1210_jay_three_case_100k/comparison.png) | 세 metrics.jsonl의 train `l1` / val `l1_infer`, 공식 `summary.success_rate`, `energy_per_episode_mj` |
| 종합 보고서·그래프 생성 코드 | [compare_three_cases.py](policy/spiking_act/compare_three_cases.py) | GPU·checkpoint 없이 공개된 수치만 읽어 생성 |
| 세 케이스 비교 수치·최종 loss | [comparison.json](policy/spiking_act/results/1210_jay_three_case_100k/comparison.json) | 세 모델의 선택·공식 평가·에너지·학습 로그를 검증 후 집계 |
| 종합 그래프 입력·코드·PNG SHA-256 | [종합 sources.json](policy/spiking_act/results/1210_jay_three_case_100k/sources.json) | 입력별 repository 경로와 실제 runs 원본 경로 |
| Backbone-only 원본 실행 보고서 | [Backbone-only RESULTS.md](policy/spiking_act/results/1210_jay_backbone_only_100k/RESULTS.md) | `runs/b_t4_backbone_only_100k/RESULTS.md` |
| Backbone-only 원본 실행 그래프 | [Backbone-only results.png](policy/spiking_act/results/1210_jay_backbone_only_100k/results.png) | `runs/b_t4_backbone_only_100k/results.png`; [three_case.py](policy/spiking_act/three_case.py) `write_report()` |
| Backbone-only 학습 곡선 수치 | [metrics.jsonl](policy/spiking_act/results/1210_jay_backbone_only_100k/backbone_only/metrics.jsonl) | `runs/b_t4_backbone_only_100k/backbone_only/metrics.jsonl` |
| Backbone-only 공식 평가 | [eval_official/results.json](policy/spiking_act/results/1210_jay_backbone_only_100k/backbone_only/eval_official/results.json) | 같은 실행 폴더의 공식 100개 결과 |
| Backbone-only 에너지 | [energy.json](policy/spiking_act/results/1210_jay_backbone_only_100k/backbone_only/energy.json) | 같은 실행 폴더의 공통 관측 64개 에너지 추정 |
| Backbone-only 선택·실제 설정 | [selection.json](policy/spiking_act/results/1210_jay_backbone_only_100k/backbone_only/selection.json), [config.yaml](policy/spiking_act/results/1210_jay_backbone_only_100k/backbone_only/config.yaml) | 같은 실행 폴더의 dev 선택 및 CLI 반영 설정 |
| Backbone-only 10k 과적합 검증 | [seed 0 결과](policy/spiking_act/results/1210_jay_backbone_only_100k/overfit_backbone_only/eval_seed0/results.json) | `runs/b_t4_backbone_only_100k/overfit_backbone_only/eval_seed0/results.json` |
| Backbone-only 소스·단계·완료 기록 | [suite_manifest.json](policy/spiking_act/results/1210_jay_backbone_only_100k/suite_manifest.json), [status.json](policy/spiking_act/results/1210_jay_backbone_only_100k/status.json) | 실행 시작의 소스 42개 SHA-256, 10k/100k 계획, 최종 완료 상태 |
| Backbone-only 원본/공개 체크섬 대응표 | [Backbone-only sources.json](policy/spiking_act/results/1210_jay_backbone_only_100k/sources.json) | 로컬 workspace 절대 경로 접두사만 제거하고 수치는 그대로 공개 |
| 기존 두 모델의 원본 수치 | [Encoder 자료](policy/spiking_act/results/1210_jay_100k/encoder/), [Encoder+backbone 자료](policy/spiking_act/results/1210_jay_100k/encoder_backbone/) | `runs/b_t4_100k/<case>/` (아래 12/11 기록 참조) |
| 세 케이스 설정·실행기·경계 검증 | [설명서](policy/spiking_act/THREE_CASE_100K.md), [설정](policy/spiking_act/configs/three_case_100k/), [three_case.py](policy/spiking_act/three_case.py), [tests](policy/spiking_act/tests/test_three_case.py) | Backbone-only 실제 실행은 `--cases backbone_only --common-obs ...` 사용 |

![세 케이스 100k 학습 곡선과 성공률·에너지 비교](policy/spiking_act/results/1210_jay_three_case_100k/comparison.png)

종합 보고서와 그래프 재생성:

```bash
uv sync --extra snn
uv run python -m policy.spiking_act.compare_three_cases
# 원본 산출물을 보존하며 재생성 결과만 확인할 때
uv run python -m policy.spiking_act.compare_three_cases --out /tmp/three_case_replot
```

선택 모델은 로컬 `runs/b_t4_100k/encoder/selected.pt`, `runs/b_t4_100k/encoder_backbone/selected.pt`,
`runs/b_t4_backbone_only_100k/backbone_only/selected.pt`에 있다.
모델·HDF5·원본 관측 `.pt`·영상은 기존 규칙에 따라 git에 포함하지 않는다.

---

## 2026-12-11 추가: Encoder-only / Encoder+backbone 총 100k 완료

**두 모델의 100k 학습, dev 체크포인트 선택, 공식 100개 시드 평가, 공통 관측 기반 에너지 비교를 완료했다.**
완료 시각은 2026-12-11 19:38 한국시간이다. 이 업데이트에는 완료된 두 케이스의 결과만 포함한다.

### 학습·평가 방식

- 기존 `runs/b_t4/`의 **30k `last.pt`에서 각 70k iteration을 추가**해 총 100k까지 진행했다.
- 모델·optimizer·AMP scaler·CPU/CUDA RNG·sampler 위치를 복원했다. 새 초기화 100k 실험과 구분한다.
- 기존 T=4 hybrid SNN 구조, train 200 / val 20, seed 0, AdamW lr/backbone lr=1e-5, L1+10 KL을 유지했다.
- RTX 3050 Laptop 4 GB에서 FP16, microbatch 2, 유효 배치 8을 사용했다. 종료 조건은 고정 100k iteration이다.
- Dev 200000~200019로 성공률 우선, 동률이면 최종 xy 거리 중앙값으로 선택했다. 선택을 고정한 뒤 공식 100000~100099를 평가했다.
- **선택 모델은 Encoder-only 80k, Encoder+backbone 100k**다. 아래 성공률·에너지는 이 선택 모델 기준이다.
- 실제 optimizer update는 각각 **99,959 / 99,962회**다. AMP로 update를 건너뛴 iteration은 각각 41 / 38회다.

### 30k → 100k 학습 예산 비교

| 항목 | Encoder만 SNN | Encoder + backbone SNN |
|---|---:|---:|
| 공식 성공률, 3 cm | **96% → 99%** | **41% → 55%** |
| 참고 성공률, 1.5 cm | 76% → 90% | 29% → 23% |
| 선택 체크포인트 | 30k → 80k | 30k → 100k |
| 최종 xy 거리 중앙값, 전체 100개 | 9.03 → 7.06 mm | 110.73 → 25.65 mm |
| 평균 forward/에피소드 | 10.09 → 9.97 | 12.82 → 12.26 |
| 추정 에너지/forward | 33.818 → 33.730 mJ | 10.608 → 10.630 mJ |
| 추정 에너지/에피소드 | 341.224 → 336.292 mJ | 135.996 → 130.321 mJ |
| GPU forward 지연 평균 | 23.81 → 23.37 ms | 35.47 → 34.06 ms |

3 cm 성공률은 각각 **+3%p / +14%p** 높아졌다. Encoder+backbone의 1.5 cm 참고 성공률은 하락했으므로,
더 엄격한 위치 기준에서도 성능이 함께 개선됐다고 해석하지 않는다.

### 100k 마지막 iteration의 loss

아래는 **마지막 100k 모델**의 로그 값이다. 위 선택 모델의 성공률과 구분한다. 총 loss = `L1 + 10 × KL`.

| 지표 | Encoder만 SNN | Encoder + backbone SNN |
|---|---:|---:|
| Train 총 loss | 0.034482 | 0.052672 |
| Train L1 | 0.034071 | 0.052268 |
| Validation 총 loss | 0.058871 | 0.078843 |
| Validation 추론 L1 | 0.058584 | 0.078648 |

### 100k 보고서·그래프·수치 파일과 출처

| 자료 | 이 브랜치에 포함된 경로 | 실행 당시 원본 |
|---|---|---|
| 100k 보고서·30k 비교 | [100k RESULTS.md](policy/spiking_act/results/1210_jay_100k/RESULTS.md) | `runs/b_t4_100k/RESULTS.md` |
| 학습 곡선·성공률/에너지 그래프 | [results_t4_100k_seed0.png](policy/spiking_act/assets/results_t4_100k_seed0.png) | `runs/b_t4_100k/results.png` |
| 그래프 생성 함수 | [run.py](policy/spiking_act/run.py) `write_report()` | 같은 코드로 원본·재생성 그래프 생성 |
| 30k/100k 정량 비교·최종 loss | [comparison_30k_100k.json](policy/spiking_act/results/1210_jay_100k/comparison_30k_100k.json) | `runs/b_t4_100k/comparison_30k_100k.json` |
| 100k 종합 결과 | [summary.json](policy/spiking_act/results/1210_jay_100k/summary.json) | `runs/b_t4_100k/summary.json` |
| Encoder 학습 곡선 원본 수치 | [encoder/metrics.jsonl](policy/spiking_act/results/1210_jay_100k/encoder/metrics.jsonl) | `runs/b_t4_100k/encoder/metrics.jsonl`: `step`, train `l1`, val `l1_infer` |
| Encoder+backbone 학습 곡선 원본 수치 | [encoder_backbone/metrics.jsonl](policy/spiking_act/results/1210_jay_100k/encoder_backbone/metrics.jsonl) | `runs/b_t4_100k/encoder_backbone/metrics.jsonl`: 같은 필드 |
| 공식 성공률·거리·forward 횟수 | [Encoder 평가](policy/spiking_act/results/1210_jay_100k/encoder/eval_official/results.json), [Encoder+backbone 평가](policy/spiking_act/results/1210_jay_100k/encoder_backbone/eval_official/results.json) | `runs/b_t4_100k/<case>/eval_official/results.json` |
| 공통 관측으로 계산한 에너지 | [Encoder 에너지](policy/spiking_act/results/1210_jay_100k/encoder/energy.json), [Encoder+backbone 에너지](policy/spiking_act/results/1210_jay_100k/encoder_backbone/energy.json) | `runs/b_t4_100k/<case>/energy.json` |
| Dev 선택 이력 | [Encoder 선택](policy/spiking_act/results/1210_jay_100k/encoder/selection.json), [Encoder+backbone 선택](policy/spiking_act/results/1210_jay_100k/encoder_backbone/selection.json) | `runs/b_t4_100k/<case>/selection.json` |
| 실제 학습 설정 | [Encoder config](policy/spiking_act/results/1210_jay_100k/encoder/config.yaml), [Encoder+backbone config](policy/spiking_act/results/1210_jay_100k/encoder_backbone/config.yaml) | `runs/b_t4_100k/<case>/config.yaml` |
| 재개·소스 기록 | [continuation.json](policy/spiking_act/results/1210_jay_100k/continuation.json), [training_manifest.json](policy/spiking_act/results/1210_jay_100k/training_manifest.json), [completion.json](policy/spiking_act/results/1210_jay_100k/completion.json) | 원본 재개 설정·manifest·최종 완료 상태 |
| 재개·비교 실행기 | [continue_training.py](policy/spiking_act/continue_training.py) | 실제 30k→100k 실행 및 공통 관측 에너지 재계산 코드 |
| MuJoCo 데이터셋 초기 상태 데모 | [데모 결과 JSON](policy/spiking_act/results/1210_jay_100k/dataset_rollout/results.json), [dataset_rollout.py](policy/spiking_act/dataset_rollout.py) | `runs/b_t4_100k/dataset_rollout/results.json`: 검증 에피소드 200/201/202에서 두 모델 모두 3/3 성공 |
| 원본·공개 경로 및 SHA-256 | [100k sources.json](policy/spiking_act/results/1210_jay_100k/sources.json) | 텍스트의 workspace 절대 경로 접두사만 제거, 수치는 그대로 |

![100k 학습 곡선과 성공률·에너지 비교](policy/spiking_act/assets/results_t4_100k_seed0.png)

에너지는 30k 비교와 같은 실제 관측 64개인 `runs/b_t4/encoder/eval_official/obs_dump.pt`로 계산했다.
SHA-256: `70c3a4e0f9fdfd59ea0816bd79d72713e89b71c56cabe374bef27104a4917291`.
에피소드 에너지 = 공통 관측의 평균 에너지/forward × 해당 정책의 공식 평가 평균 forward 횟수다.
45 nm/32-bit MAC 4.6 pJ, AC 0.9 pJ의 이론 추정이며 GPU 전력 실측이 아니다.
학습된 ANN 성공률과의 비교는 포함하지 않는다. 이번 결과는 학습 seed 1개의 비교다.

### 100k 그래프 재생성

공개된 작은 수치 파일만 사용한다. 임시 디렉터리에서 보고서 함수를 호출하므로 원본 스냅샷은 보존된다.

```bash
uv sync --extra snn
uv run python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
from policy.spiking_act.run import write_report
source = Path("policy/spiking_act/results/1210_jay_100k")
with TemporaryDirectory() as temp:
    target = Path(temp) / "results"
    shutil.copytree(source, target)
    write_report(target, target / "ann_energy.json")
    shutil.copyfile(target / "results.png", "policy/spiking_act/assets/results_t4_100k_seed0.png")
PY
```

모델·원본 관측·HDF5·영상·행동 trace는 git에 포함하지 않는다. 선택 모델은 로컬
`runs/b_t4_100k/encoder/selected.pt`, `runs/b_t4_100k/encoder_backbone/selected.pt`에 있다.
원본 데모 영상은 `runs/b_t4_100k/dataset_rollout/<case>/episode_00020{0,1,2}.mp4`에 있다.

---

## 2026-12-10 기록: 두 케이스의 30k 실험

담당 B 범위의 Spiking ACT 구현, 두 케이스의 학습·평가 및 추론 에너지 비교를 완료했다.
두 모델 모두 **T=4 hybrid SNN**이며, decoder/head/CVAE는 ANN을 사용한다.

### 완료한 작업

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

### 최종 결과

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

### 보고서와 구현 경로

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

### 그래프·표·실패 장면의 소스와 출처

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

### 그래프 재생성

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

### 로컬 전용 원본 위치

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
