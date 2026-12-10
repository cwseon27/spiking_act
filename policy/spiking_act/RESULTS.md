# 담당 B: Spiking ACT 두 케이스의 학습·평가 결과

2026-12-10 완료. T=4, 학습 seed 0, train 200 / val 20, 동일한 30k iteration 예산으로 비교했다.

**이번 설정에서는 encoder만 SNN인 모델이 과제 성공률에 유리했다.** encoder+backbone으로 변환하면 추정 에너지는 forward당 68.63%, 에피소드당 60.14% 감소했지만, 공식 성공률이 96%에서 41%로 **55%p 하락**했다.

## 공식 평가 결과

두 체크포인트 모두 dev 시드 20개로 선택한 30,000-step 모델이다. 선택을 고정한 뒤 공식 시드 100000~100099를 각각 한 번 평가했다.

| 항목 | Encoder만 SNN | Encoder + backbone SNN |
|---|---:|---:|
| 공식 성공률: 3 cm | 96/100 (96%) | 41/100 (41%) |
| 참고 성공률: 1.5 cm | 76/100 (76%) | 29/100 (29%) |
| 최종 xy 거리 중앙값, 전체 100개 | 9.03 mm | 110.73 mm |
| 평균 에피소드 길이 | 192.28 step | 253.29 step |
| 평균 forward 횟수/에피소드 | 10.09 | 12.82 |
| 추정 에너지/forward | 33.818 mJ | 10.608 mJ |
| 추정 에너지/에피소드 | 341.224 mJ | 135.996 mJ |
| GPU forward 지연 평균, RTX 3050 | 23.81 ms | 35.47 ms |

공식 성공은 xy 거리뿐 아니라 큐브 높이, 그리퍼 열림, 접촉 없음, 10 step 유지 조건을 모두 만족해야 한다. 1.5 cm 참고 성공은 공식 성공 중 종료 xy 거리가 1.5 cm 이내인 경우다.

![학습 곡선과 성공률·에너지 비교](assets/results_t4_seed0.png)

## 학습 조건과 검증

- 공용 데이터 220개, 고정 train 200 / val 20, 기존 splits/statistics 파일을 그대로 사용했다.
- hidden 512, heads 8, FFN 3200, encoder 4층, decoder 1층, latent 32, chunk 40. decoder/head/CVAE는 ANN이다.
- 두 모델 모두 hybrid SNN이다. LIF 기반 projection/FFN 및 backbone 활성화를 사용하며 softmax attention, LayerNorm, residual과 평균 readout은 실수 연산이다.
- LIF tau=2, 내부 timestep T=4. encoder 임계값 0.5, backbone 임계값 1.0. signed LIF는 양·음 두 뉴런의 차로 부호화한다.
- ImageNet ResNet18 가중치와 FrozenBatchNorm을 보존했다. RGB 첫 convolution의 전류를 한 번 계산해 T 동안 재사용한다.
- L1+10 KL, AdamW, lr/backbone lr=1e-5, weight decay=1e-4. FP16, 유효 배치 8, microbatch 2, 학습 seed 0.
- 두 실행 모두 30,000 iteration 중 AMP overflow로 6회 optimizer update를 건너뛰었다. 실제 optimizer update는 각각 29,994회다.
- dev 200000~200019: 성공률 우선, 동률이면 최종 xy 거리 중앙값으로 선택. 공식 평가에는 exec_horizon=20, temporal ensembling=false를 고정했다.
- 원본 tar 체크섬 및 data.validate 220개 오류 0, 기존+신규 테스트 71 passed. 학습에 사용한 코드/설정/통계 원본 33개의 SHA-256이 실행 시작 이후 그대로임을 확인했다.
- 선택 체크포인트의 실제 파일 SHA-256, 공식 100개 시드 일치, forward 횟수, 공통 관측 해시 및 에피소드 에너지 환산을 검증했다.

과적합 검증은 두 모델 각각 10k step 후 학습 seed 0으로 진행했다. encoder는 176 step / 2.95 mm, encoder+backbone은 175 step / 2.02 mm로 모두 성공했다. 이는 학습·상태 초기화·롤아웃 경로 검증이며 새 시드 일반화 성능과 구분한다.

## 에너지 추정과 해석

동일한 실제 관측 dump 64개를 두 모델과 ANN 구조 기준에 입력했다. 실제 Conv2d/Linear/attention matmul 호출과 각 연결의 nonzero event fanout을 센다. T는 이미 호출 횟수에 반영되어 있어 다시 곱하지 않는다.

`E_forward(mJ) = MAC × 4.6e-9 + AC × 0.9e-9`

`E_episode = 공통 dump의 평균 E_forward × 해당 정책 공식 평가의 평균 forward 횟수`

| 모듈별 에너지/forward | Encoder만 SNN | Encoder + backbone SNN |
|---|---:|---:|
| Backbone | 26.117 mJ | 3.097 mJ |
| Encoder | 6.379 mJ | 6.190 mJ |
| Decoder + head + glue | 1.322 mJ | 1.322 mJ |
| 합계 | 33.818 mJ | 10.608 mJ |

추가 절감의 대부분은 backbone에서 발생한다. 실패로 300 step을 채우는 에피소드가 늘어 평균 forward 횟수가 10.09에서 12.82로 증가했기 때문에, 에피소드 기준 절감률은 forward 기준보다 작다.

ANN 구조의 연산량 기준은 8.875266048 GMAC, 40.826 mJ/forward다. 이 기준 대비 추정 절감률은 encoder만 17.17%, encoder+backbone 74.02%다. ANN은 미학습 구조의 연산량 기준이며, 학습된 ANN 성공률과의 비교는 수행하지 않았다.

에너지는 45 nm/32-bit 연산 단가를 적용한 **이론 추정**이다. 뉴로모픽 하드웨어에서 이벤트를 add/subtract로 처리한다는 가정이며, GPU 전력 실측이 아니다. 정규화, softmax, bias, 뉴런 갱신, 원소 덧셈, 메모리 접근, 전처리와 CVAE는 제외했다. 실제 GPU forward 지연은 backbone 추가 변환 시 48.94% 증가했다.

## 성능 차이에 대한 관찰

encoder+backbone은 최종 train L1=0.0881 / val 추론 L1=0.0920으로, encoder만의 0.0536 / 0.0707보다 높다. val L1 차이보다 롤아웃 성공률 차이가 훨씬 커서, offline action 오차만으로 과제 성공 여부를 판단하기 어렵다.

저장된 실패 영상 seed 100001, 100002에서는 파지/들기 구간에서 큐브를 운반하지 못한 채 빈 그리퍼가 목표 쪽으로 이동하는 장면을 확인했다. 전체 59개 실패의 원인을 모두 분류한 결과는 아니다.

- [seed 100001 실패 장면](assets/failure_seed100001_frames.png)
- [seed 100002 실패 장면](assets/failure_seed100002_frames.png)

backbone의 LIF 치환과 짧은 T=4 부호화가 시각 표현 및 정밀도에 영향을 줬을 가능성이 있다. 이는 원인을 분리한 실험으로 검증한 결론이 아니다. 현재 결과는 학습 seed 1개, T=4, 30k iteration 조건에 한정된다. 성공률을 우선하면 이번 두 설정에서는 encoder만 변환한 모델이 적합하다.

## 재현 자료

그래프 생성 코드는 [plot_results.py](plot_results.py), 공개용 수치 파일과 원본 경로·체크섬 대응표는 [results/1210_jay/](results/1210_jay/)와 [sources.json](results/1210_jay/sources.json)에 있다.


- [구현·실행 명령](EXPERIMENTS.md), [정량 요약 JSON](results/1210_jay/comparison.json)
- [실행 manifest](results/1210_jay/training_manifest.json), [원본 종합 결과](results/1210_jay/comparison.json)
- [Encoder 공식 평가](results/1210_jay/encoder/official_results.json), [에너지](results/1210_jay/encoder/energy.json), [체크포인트 선택](results/1210_jay/encoder/selection.json)
- [Encoder+backbone 공식 평가](results/1210_jay/encoder_backbone/official_results.json), [에너지](results/1210_jay/encoder_backbone/energy.json), [체크포인트 선택](results/1210_jay/encoder_backbone/selection.json)

모델 파일은 각각 `runs/b_t4/<case>/selected.pt`다. HDF5, 체크포인트, 영상은 git에 추가하지 않는다.

공통 관측 SHA-256: `70c3a4e0f9fdfd59ea0816bd79d72713e89b71c56cabe374bef27104a4917291`
