# T=4 / 100k 세 케이스 비교

세 모델 모두 train 200 / val 20, seed 0, 총 100k iteration의 학습 예산을 완료했다.
Encoder-only와 Encoder+backbone은 30k에서 optimizer·AMP scaler·RNG·sampler를 복원해 70k를 추가했다.
Backbone-only는 10k 단일 에피소드 과적합 검증(seed 0 성공) 후 별도로 초기화해 100k를 학습했다.
10k 과적합 가중치는 본 학습에 넘기지 않았다. 모든 backbone은 ImageNet 초기화를 사용했다.

Dev 20개 시드로 선택한 모델을 같은 공식 100개 시드로 평가했다. 선택 step은 학습 예산과 다를 수 있다.
공식 성공은 xy 3 cm 외에 큐브 높이, 그리퍼 열림, 접촉 없음, 10 step 유지 조건을 모두 만족한다.
1.5 cm 참고 성공은 공식 성공 중 종료 xy 거리가 1.5 cm 이내인 경우다.
Decoder/head/CVAE는 ANN이며, SNN 모듈의 시간 평균 실수 출력을 다음 모듈에 전달하는 hybrid 구조다.

## 선택 모델의 평가·에너지

| 모델 | 선택 step | 성공률 3 cm | 참고 1.5 cm | xy 중앙값 (mm) | mJ/forward | mJ/episode |
|---|---:|---:|---:|---:|---:|---:|
| Encoder-only | 80000 | 99% | 90% | 7.06 | 33.730 | 336.292 |
| Encoder+backbone | 100000 | 55% | 23% | 25.65 | 10.630 | 130.321 |
| Backbone-only | 90000 | 76% | 55% | 13.57 | 18.241 | 199.740 |

Backbone-only는 이번 조건에서 성공률과 추정 에너지 모두 다른 두 구성 사이에 위치했다.
이는 학습 seed 1개의 결과이며, readout 방식이나 특정 모듈이 성능 차이를 일으켰다는 인과 검증은 아니다.

![학습 곡선 및 성공률·추정 에너지](comparison.png)

## 마지막 100k 모델의 loss

위 선택 모델과 구분한다. 총 loss는 L1 + 10 KL이다.

| 모델 | Train 총 loss | Train L1 | Val 총 loss | Val 추론 L1 | 실제 optimizer update |
|---|---:|---:|---:|---:|---:|
| Encoder-only | 0.034482 | 0.034071 | 0.058871 | 0.058584 | 99,959 |
| Encoder+backbone | 0.052672 | 0.052268 | 0.078843 | 0.078648 | 99,962 |
| Backbone-only | 0.056246 | 0.055779 | 0.072405 | 0.072205 | 99,965 |

## 에너지와 경계 처리

모든 행은 같은 실제 관측 64개를 사용했다. 에피소드 에너지는 평균 mJ/forward × 공식 평가 평균 forward 수다.
공통 관측 SHA-256: `70c3a4e0f9fdfd59ea0816bd79d72713e89b71c56cabe374bef27104a4917291`.
45 nm/32-bit MAC=4.6 pJ, AC=0.9 pJ의 이론 산술 추정이며 GPU 전력 실측이 아니다.
정규화·softmax·bias·뉴런 갱신·원소 덧셈·메모리 접근·전처리·CVAE는 집계에서 제외했다.
학습된 ANN baseline의 성공률과는 비교하지 않았다.

Backbone readout은 mean_t(input_proj(spikes_t)), SNN encoder readout은 mean_t(hidden_t)다.
Backbone-only의 ANN encoder는 시간축이 제거된 실수 (B,N,D) 토큰을 받는다.

## 그래프·표의 소스

그래프 생성 코드는 `policy/spiking_act/compare_three_cases.py`다.
학습 곡선은 metrics.jsonl의 step / train l1 / val l1_infer를 사용한다.
산점도는 공식 평가 summary.success_rate와 energy.json의 energy_per_episode_mj를 사용한다.

- Encoder-only: [metrics](../1210_jay_100k/encoder/metrics.jsonl), [config](../1210_jay_100k/encoder/config.yaml), [selection](../1210_jay_100k/encoder/selection.json), [official](../1210_jay_100k/encoder/eval_official/results.json), [energy](../1210_jay_100k/encoder/energy.json)
- Encoder+backbone: [metrics](../1210_jay_100k/encoder_backbone/metrics.jsonl), [config](../1210_jay_100k/encoder_backbone/config.yaml), [selection](../1210_jay_100k/encoder_backbone/selection.json), [official](../1210_jay_100k/encoder_backbone/eval_official/results.json), [energy](../1210_jay_100k/encoder_backbone/energy.json)
- Backbone-only: [metrics](../1210_jay_backbone_only_100k/backbone_only/metrics.jsonl), [config](../1210_jay_backbone_only_100k/backbone_only/config.yaml), [selection](../1210_jay_backbone_only_100k/backbone_only/selection.json), [official](../1210_jay_backbone_only_100k/backbone_only/eval_official/results.json), [energy](../1210_jay_backbone_only_100k/backbone_only/energy.json)

[정량 비교 JSON](comparison.json), [원본 경로·체크섬](sources.json).

재생성: `uv run python -m policy.spiking_act.compare_three_cases`.
모델 checkpoint, HDF5, 관측 이미지 dump, 영상은 로컬 runs/에 보존하고 git에 포함하지 않는다.
