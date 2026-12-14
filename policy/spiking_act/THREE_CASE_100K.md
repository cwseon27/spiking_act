# 세 케이스: 10k 과적합 검증 → 100k 본 학습 설정

| 케이스 | Backbone | Policy encoder | Decoder / head / CVAE |
|---|---|---|---|
| `encoder_only` | ANN ResNet18 | SNN, T=4 | ANN |
| `encoder_backbone` | SNN ResNet18, T=4 | SNN, T=4 | ANN |
| `backbone_only` | SNN ResNet18, T=4 | **ANN Transformer** | ANN |

설정은 [configs/three_case_100k/](configs/three_case_100k/)에 있다.
기존 두 케이스의 30k→100k 재개 실험은 `runs/b_t4_100k/`에 완료됐다.
세 케이스를 한꺼번에 새로 실행하는 설정과 기존 완료 실험은 별개다.
2026-12-11 사용자 요청으로 **backbone-only만** `runs/b_t4_backbone_only_100k/`에 실행을 시작했다.
2026-12-12 09:54 한국시간에 과적합 검증·100k 본 학습·공식 평가·에너지 계산을 완료했다.
Dev 선택은 90k, 공식 성공률은 76/100이다. 세 모델의 종합 결과는
[세 케이스 보고서](results/1210_jay_three_case_100k/RESULTS.md)에 있다.
최신 단계와 결과는 해당 폴더의 `status.json`과 학습 로그에서 확인한다. 주기 모니터링·알림은 설정하지 않았다.

## SNN → ANN 경계는 이미 시간 평균으로 구현되어 있다

[modules.py](modules.py)의 `SpikingBackbone.forward()`는 마지막 ResNet LIF 출력 `s_t`를
시점마다 `input_proj`(1×1 convolution)에 넣고, 생성된 실수 토큰을 T에 대해 평균한다.

```text
이미지 → SNN ResNet → s_t ∈ {0,1}
                     ↓
             f_t = input_proj(s_t)
                     ↓
      tokens = (1/T) Σ_t f_t     # float (B,N,D), 시간축 제거
```

마지막 투영은 affine이므로 `mean_t(W*s_t+b) = W*mean_t(s_t)+b`다.
따라서 현재 방식은 **마지막 spike feature의 발화율 평균을 실수 토큰으로 투영하는 readout**과 수학적으로 같다.
이는 막전위를 읽는 방식과 구분된다. 이번 세 케이스는 기존의 이 평균 readout을 고정한다.
평균 readout 자체가 성공률을 개선한다는 결론은 아직 검증하지 않았다.

- `backbone_only`: 위 실수 토큰 → ANN encoder → ANN decoder.
- `encoder_only`: ANN backbone의 실수 토큰 → SNN encoder → **encoder 시간 평균 실수 memory** → ANN decoder.
- `encoder_backbone`: backbone 시간 평균 실수 토큰 → SNN encoder의 입력 LIF → encoder 시간 평균 실수 memory → ANN decoder.

`SpikingEncoder.forward()`도 T번의 마지막 hidden feature를 평균한다.
두 SNN 모듈은 각각 자신의 T=4를 실행하며, backbone이 T²번 실행되는 구조가 아니다.
매 모듈 호출과 에피소드 경계에서 뉴런을 reset한다.
Softmax attention, LayerNorm, residual은 실수 연산인 hybrid SNN이다.

## 10k와 100k의 의미

1. 각 케이스의 **1개 학습 에피소드(seed 0) 과적합 검증 10,000 iteration**.
2. 공용 `eval.py`의 seed 0 롤아웃 성공을 확인한다. 한 케이스라도 실패하면 본 학습 전에 중단한다.
3. 세 케이스 모두 통과한 뒤, **별도로 초기화한 모델**을 train 200 / val 20으로 각각 **100,000 iteration** 학습한다.
4. Dev 200000~200019의 성공률 우선, 동률이면 xy 거리 중앙값으로 체크포인트를 선택한다.
5. 선택을 고정한 뒤 공용 평가 시드 100000~100099로 평가하고, 모든 케이스에 동일한 실제 관측 dump 64개를 사용해 에너지를 계산한다.

10k는 기존 실험의 사전 **과적합 검사**이며, 이 한 에피소드에 맞춘 가중치를 100k 모델에 넘기지 않는다.
따라서 한 모델을 110k 연속 학습하거나, 기존 30k 모델에서 이어 학습하는 설정이 아니다.
Backbone의 ImageNet 초기화는 세 케이스에 공통으로 적용한다.
본 학습 종료는 고정 100k iteration이고 loss 기반 early stopping은 없다.
선택된 체크포인트의 step은 100k보다 작을 수 있으며 보고서에 별도로 기록된다.

## 고정 조건

- seed 0, T=4, hidden 512, heads 8, FFN 3200, encoder 4층, decoder 1층, latent 32, chunk 40.
- AdamW lr/backbone lr=1e-5, weight decay=1e-4, loss=L1+10 KL.
- FP16, microbatch 2, gradient 누적으로 유효 배치 8, workers 2.
- 1k마다 검증, 5k마다 체크포인트, 기존 splits/statistics 사용.
- 공용 eval: 20 Hz, exec_horizon=20, temporal ensembling=false, 최대 300 step.
- 에너지: MAC 4.6 pJ / AC 0.9 pJ의 45 nm 산술 추정. GPU 전력 실측과 구분한다.

## 실행 계획 확인 (학습을 시작하지 않음)

```bash
uv run python -m policy.spiking_act.three_case --dry-run
# --execute를 생략한 기본 동작도 계획 출력뿐이다.
```

계획 확인은 GPU를 사용하거나 출력 폴더를 만들거나 학습 subprocess를 시작하지 않는다.
기본 출력 폴더는 기존 결과와 분리된 `runs/b_t4_three_case_100k/`다.

아래 명령은 **추후 학습 시작을 결정했을 때만** 사용한다. 먼저 이 PC의 컴파일러/캐시 환경을 지정한다.

이 PC에서 사용하는 Triton 컴파일러/캐시 설정은 기존 학습 실행기와 같다.

```bash
export CC="$PWD/runs/toolchain/zig-cc"
export TRITON_CACHE_DIR="$PWD/runs/triton_cache"
export ZIG_GLOBAL_CACHE_DIR="$PWD/runs/zig_cache"
export TORCH_HOME="$PWD/runs/torch_cache"
```

```bash
MUJOCO_GL=egl uv run python -m policy.spiking_act.three_case --execute
# 중단 후 같은 설정·소스에서 재개
MUJOCO_GL=egl uv run python -m policy.spiking_act.three_case --execute --resume
# backbone-only만 별도 실행할 때
MUJOCO_GL=egl uv run python -m policy.spiking_act.three_case \
  --execute --cases backbone_only --out runs/b_t4_backbone_only_100k \
  --common-obs runs/b_t4/encoder/eval_official/obs_dump.pt
```

`--common-obs`는 기존 두 100k 모델과 같은 실제 관측 64개를 사용하기 위한 옵션이다.
지정한 입력의 SHA-256을 실험 manifest에 기록한다. 옵션을 생략하면 해당 실행에서 수집한 dump를 사용한다.

산출물은 각 케이스의 `metrics.jsonl`, `config.yaml`, `selection.json`, `selected.pt`,
`eval_official/results.json`, 영상 3개, `energy.json`과 루트의 `summary.json`, `RESULTS.md`, `results.png`다.
과적합 검사와 본 학습은 순차 실행하며 주기 모니터링·알림을 만들지 않는다.

## 검증

[tests/test_three_case.py](tests/test_three_case.py)는 CPU 합성 입력으로 다음을 검사한다.

- 세 케이스의 모듈 범위, ANN encoder/decoder 유지, ANN과 같은 파라미터 이름·shape.
- Backbone의 평균 투영 출력과 `projection(mean(spikes))`가 일치하고, 이 토큰이 encoder에 그대로 전달됨.
- SNN encoder의 시간 평균이 ANN decoder memory로 그대로 전달됨.
- Backbone-only의 240×320 관측, reset 결정성, 평균 경계를 가로지르는 gradient 연결.
- 기본 CLI의 미실행 보장, 세 과적합 성공 게이트가 모든 본 학습보다 먼저 배치됨.
- 세 번째 과적합 검사 실패 시 본 학습이 하나도 시작되지 않음 (학습 subprocess는 모의 처리).

테스트는 optimizer update나 실제 실험 학습·롤아웃을 수행하지 않는다.

CPU 경계·구조 검증: 관련 테스트 28 passed (6.88 s).
공통 관측 입력 옵션 추가 후 실행 계획·기본 미실행·실패 게이트 검증: 4 passed (1.76 s).
