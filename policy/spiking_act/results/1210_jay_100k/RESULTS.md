# 담당 B: T=4 실험 결과

train 200 / val 20, 학습 seed 0. dev 20개로 체크포인트를 고정한 후 공식 100개로 평가했다.
exec_horizon=20, temporal ensembling=false. 두 SNN과 ANN에 같은 obs_dump를 사용했다.

| 케이스 | 성공률 3 cm | 성공률 1.5 cm | xy 중앙값 (mm) | forward/ep | 에너지/forward (mJ) | 에너지/ep (mJ) |
|---|---:|---:|---:|---:|---:|---:|
| encoder | 99.0% | 90.0% | 7.06 | 9.97 | 33.730 | 336.292 |
| encoder_backbone | 55.0% | 23.0% | 25.65 | 12.26 | 10.630 | 130.321 |

ANN 연산량 기준 에너지: 40.826 mJ/forward.
ANN 학습 체크포인트가 제공되지 않은 경우 이 값은 미학습 ANN 구조의 연산량 기준이며 ANN 성공률은 보고하지 않는다.

에너지는 45 nm 산술 연산 추정값이다 (MAC 4.6 pJ, AC 0.9 pJ). 실제 GPU 전력이 아니다.
analog attention matmul과 RGB 입력 첫 convolution은 MAC으로 남는다. 실제 T회 호출과 층별 이벤트를 센다.
정규화·softmax·뉴런 갱신·메모리 접근·CVAE는 집계에서 제외한다.

설정, 시드, 체크포인트 선택 이력, 입력 SHA-256, 층별 발화율은 summary.json과 각 energy.json에 있다.

## 30k → 100k 학습 예산 비교

기존 30k 상태에서 optimizer·AMP scaler·RNG·sampler를 복원해 총 100k까지 학습했다.
최종 선택은 dev 20개 시드만 사용한다. 선택된 step은 학습 예산과 다를 수 있다.
에너지는 30k 때의 같은 실제 관측 64개로 다시 측정했다.

| 모델 | 학습 예산 | 선택 step | 성공률 | mJ/forward | mJ/episode |
|---|---:|---:|---:|---:|---:|
| encoder | 30000 | 30000 | 96.0% | 33.818 | 341.224 |
| encoder | 100000 | 80000 | 99.0% | 33.730 | 336.292 |
| encoder_backbone | 30000 | 30000 | 41.0% | 10.608 | 135.996 |
| encoder_backbone | 100000 | 100000 | 55.0% | 10.630 | 130.321 |
