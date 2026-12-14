# 담당 B: 구현과 실험

`CLAUDE.md`, `HANDOFF.md`, `PLAN.md`, `README.md`를 기준으로 작업한다. 공유 파일은 수정하지 않고
구현·설정·테스트는 `policy/spiking_act/`, 에너지 추정은 `energy/`에 둔다. 인터페이스 버전은 0.1이다.

## 두 케이스

| 설정 | backbone | encoder | decoder / head / CVAE |
|---|---|---|---|
| `configs/encoder.yaml` | ANN ResNet18 | LIF encoder, T=4 | ANN |
| `configs/encoder_backbone.yaml` | LIF ResNet18, T=4 | 같은 LIF encoder, T=4 | ANN |

경로는 이 문서가 있는 디렉터리 기준이다. encoder는 signed LIF로 q/k/v/out projection과 FFN 입력을
부호화하고 FFN 활성화도 LIF로 교체한다. signed LIF는 양·음 두 뉴런의 차(-1/0/1)다.
softmax attention matmul, LayerNorm, residual과 최종 평균 readout은 실수 연산인 **hybrid SNN**이다.
encoder/backbone의 T는 각각 적용되며 T²회 backbone을 실행하지 않는다.

backbone은 ImageNet ResNet18 가중치와 FrozenBatchNorm을 보존한다. RGB 첫 convolution은 실수 입력을
받는다. 같은 이미지의 전류를 한 번 계산해 T 동안 재사용하고, 뒤 convolution은 binary spikes를 받는다.
각 모듈 호출 시작과 정책 `reset()`에서 막전위를 초기화한다. 반복 호출 및 체크포인트 복원 후 결과가 같다.

## 고정 비교 조건

- 데이터: 전달받은 220개 그대로, train 200 / val 20. `splits.json`, `dataset_stats.json` 재생성 없음.
- 학습: seed 0, D=512, FF=3200, encoder 4층, chunk 40, L1+10 KL, AdamW lr=1e-5, 유효 배치 8, 본 학습 30k step.
- RTX 3050 4 GB용 실행기는 FP16, microbatch 2의 gradient 누적으로 유효 배치 8을 유지한다.
  패딩 수가 다를 때도 L1은 유효 target 수, KL은 표본 수로 가중한다. Gaussian moment와 KL은 FP32다.
- 샘플 순서, optimizer, AMP scaler, CPU/CUDA RNG를 저장하므로 중단 후 `--resume`할 수 있다.
- 체크포인트 선택: dev 200000~200019 성공률, 동률이면 최종 xy 거리 중앙값. 선택은 `selection.json`으로 고정한다.
- 최종 평가: 선택한 체크포인트만 공식 100000~100099, 공용 `eval.py`, exec_horizon=20, ensembling=false.
- ANN 학습은 A 범위다. 학습된 ANN이 없으면 ANN 성공률을 만들지 않고 ANN 구조의 연산량 기준만 따로 표시한다.

## 실행

저장소 루트에서 실행한다. 일반적인 GPU 환경에서는 기존 `train.py --config ...`도 그대로 쓸 수 있다.
4 GB GPU에는 아래 실행기를 사용한다.

```bash
uv sync --extra snn

# 과적합 10k/seed 0 검증 → 두 케이스 각각 30k → dev 선택 → 공식 100개 → 같은 obs로 에너지 비교
uv run python -m policy.spiking_act.run --out runs/b_t4 --micro-batch-size 2 --device cuda

# 개별 학습 / 재개
uv run python -m policy.spiking_act.train --config policy/spiking_act/configs/encoder.yaml --out runs/snn_encoder --micro-batch-size 2
uv run python -m policy.spiking_act.train --config policy/spiking_act/configs/encoder.yaml --out runs/snn_encoder --micro-batch-size 2 --resume

# 개별 선택 및 최종 평가
uv run python -m policy.spiking_act.select --run runs/snn_encoder --final

# 두 정책에 반드시 같은 --obs 파일을 사용
uv run python -m energy --ckpt runs/snn_encoder/selected.pt --obs runs/snn_encoder/eval_official/obs_dump.pt --results runs/snn_encoder/eval_official/results.json --out runs/snn_encoder/energy.json

uv run python -m pytest -q tests policy/spiking_act/tests energy/tests
```

SpikingJelly 2.1은 CUDA에서 Triton을 자동 선택하며 C 컴파일러가 필요하다.
컴파일러가 없는 환경은 프로세스를 시작하기 전에 `SJ_LIF_CUDA_IMPLEMENTATION=torch`로 지정하면 된다.
현재 PC에서는 `runs/toolchain/`의 Zig 0.15.2로 Triton을 구성했다. 시스템 파일이나 프로젝트 의존성은 바꾸지 않았다.
Codex 샌드박스 안에서는 CUDA/EGL 장치 접근이 제한되어 GPU 실행은 샌드박스 밖에서 검증했다.

## 산출물과 에너지 해석

`runs/b_t4/`에 `manifest.json`(코드·설정·통계 SHA-256), `status.json`, 단계별 `.log`,
두 정책의 체크포인트/선택 이력/공식 `results.json`/영상 3개/실제 관측 dump/`energy.json`이 남는다.
전체 단계가 완료된 뒤에만 `RESULTS.md`, `summary.json`, `results.png`를 만든다.
과적합 seed 0 실패 또는 학습 오류가 나면 공식 평가 전에 멈추고 원인을 로그에 남긴다.

동일 추정기가 ANN/SNN의 실제 Conv2d/Linear/attention matmul 호출을 센다. T를 다시 곱하지 않는다.
명시적으로 spike 입력을 받는 층만 실제 nonzero fanout을 AC로 세며, 일반 ANN의 0 activation은 MAC이다.
convolution의 stride/padding/dilation/groups를 반영한다. 층별 발화율과 입력 파일 SHA-256을 기록한다.
에피소드 에너지 = dump 평균 mJ/forward × 해당 정책 공식 평가의 평균 forward 수다.

에너지는 MAC=4.6 pJ, AC=0.9 pJ의 45 nm **이론 추정**이다. GPU 전력 실측이 아니다.
정규화·softmax·bias·뉴런 갱신·원소 덧셈·메모리 접근·전처리·CVAE는 제외한다.

## 검증 및 완료 (2026-12-10)

- [x] 원본 tar SHA-256 일치, data.validate 220개 오류 0.
- [x] 두 케이스의 학습 gradient, 상태 초기화, padding, (B,K,8) 반환, 원시 관측 240×320, 체크포인트 복원 검증.
- [x] ANN MAC을 PyTorch FlopCounter와 대조, signed event/conv 경계/그룹/T 반복/AMP 누적 loss/재개 sampler 검증.
- [x] RGB 전류 재사용의 출력·gradient가 T회 독립 convolution과 같음.
- [x] 기존 + 담당 B 테스트 **71 passed (24.23 s)**. CPU CLI에서 학습·재개 모델이 연속 학습과 완전히 같음 (GPU bitwise 재개는 미검증).
- [x] RTX 3050에서 전체 크기 encoder+backbone 20 step 학습 및 val 실행 (동작 검증; 본 학습 결과 아님).
- [x] 20-step 진단 모델의 실제 dev 관측 15개로 공용 eval.py → obs_dump → energy CLI 연결 검증. 공식 시드는 사용하지 않음.
- [x] 같은 실제 관측에서 전체 ANN 추론 **8.875266048 GMAC**으로 PyTorch FLOPs/2와 정확히 일치 (40.826 mJ/forward 추정; ANN 학습 성능 아님).
- [x] 두 케이스 각각 과적합 10k 및 seed 0 성공 (encoder 176 step / 2.95 mm, encoder+backbone 175 step / 2.02 mm).
- [x] 두 케이스 각각 train 200, 30k iteration 학습 완료 (AMP 건너뜀 6회씩, 실제 optimizer update 29,994회씩).
- [x] dev 선택 후 공식 100개 결과와 공통 실제 관측 64개 기반 에너지 비교 완료.

`runs/b_t4/`의 정식 파이프라인이 모두 완료됐다. 최종 비교와 해석은 [RESULTS.md](RESULTS.md)에 정리했다.
공식 성공률은 encoder 96%, encoder+backbone 41%다. 추정 에너지는 각각 33.818 / 10.608 mJ per forward,
341.224 / 135.996 mJ per episode다. 원본 설정·체크포인트·평가·프로파일은 `runs/b_t4/`에 있다.

구현 참고: [SpikingJelly 상태와 reset](https://spikingjelly.readthedocs.io/zh-cn/latest/tutorials/en/basic_concept.html),
[SpikingJelly 2 실행 경로](https://spikingjelly.readthedocs.io/zh-cn/latest/tutorials/en/migrate_from_legacy.html).
