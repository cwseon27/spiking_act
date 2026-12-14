# HANDOFF: Spiking ACT 작업 시작 안내 (`v1.2-act-baseline`)

이 문서는 저장소를 처음 받는 팀원 B를 위한 것이다. 이 문서만 읽고 Spiking ACT 작업을 시작할 수 있게 썼다.
배경과 전체 계획은 `CLAUDE.md`(인터페이스 계약)와 `PLAN.md`(단계별 계획)에 있다.

**과제**: MuJoCo에서 ROBOTIS AI Worker(FFW-SG2)의 오른팔로 테이블 위 큐브(4 cm)를 집어 초록 목표 위에 놓는다.
- A는 ANN ACT를 학습한다.
- B는 ACT의 일부 모듈을 SNN으로 바꾼 Spiking ACT를 만든다.
- 두 정책을 **같은 평가(성공률)와 같은 에너지 추정기**로 비교한다.

**지금 상태 (v1.2-act-baseline, 2026-12-11)**
- 있는 것: 데이터 220 에피소드, ACT 구현, `train.py`, `eval.py`, 모듈별 연산량 표, **학습된 ANN ACT와 공식 평가 결과**.
- ANN 기준선 (공식 시드 100개, dev 100개로 체크포인트 선택, 13절)
  - 본 ANN (D 512) seed 3개: 3 cm 97.0% [95, 98], 402 mJ/에피소드.
  - **작은 ANN (D 256, ff 1024) seed 3개: 3 cm 96.0% [95, 97], 288 mJ/에피소드 → SNN의 비교 기준** (판정 기준은 13.1절).
- **체크포인트 선택 규칙은 v1.2에서 고정했다. SNN 결과를 본 뒤에는 바꾸지 않는다** (9절, 변경 이력 포함).
- SNN 교체의 주 목표는 **backbone**이다 (작은 ANN에서 연산의 90%, 8.0절).
- **SNN 최종 결과 (2026-12-14, 8.4절):** 작은 ANN 위 backbone-only SNN(C0~C2, seed 3개)이 3 cm 95.7% [91, 99], 66.8 mJ/에피소드로 **판정 기준 통과**.
  같은 학습량 ANN 대조군 대비 3 cm −2.7%p, 1.5 cm −10.7%p. B2는 참고(보정 데이터 오염).
- 팀원에게 줄 파일: 본 ANN / 작은 ANN 대표 체크포인트, 각각의 `obs_dump.pt` (200개), 공식 results.json, 선택 곡선 (14절).
- `v0.1-interface` 이후 바뀐 것
  - v1.0: 공식 평가 100개 + dev 시드 (1절), 실패 유형 분류와 영상 옵션 (9절), 13~14절 추가
  - v1.1: dev 100개와 새 선택 규칙 (9절), 영역별 성공률 (13.2절), 작은 ANN seed 3개와 SNN 판정 기준 (13.1절), 8.0절, 인계 파일 갱신
  - v1.2: 선택 규칙 최종 수정·고정 (3 cm 최고값 − 2%p 이내 후보 중 1.5 cm 최대, 9절). 대표 체크포인트 2개가 바뀌어 13절 표, 판정 기준 수치, 인계 파일(14절)을 갱신

---

## 1. 인터페이스 버전
`INTERFACE_VERSION = 0.1` (`configs/task.yaml`의 `interface_version`)
- 체크포인트에 이 값이 들어간다.
- 체크포인트를 불러올 때 현재 값과 다르면 오류가 난다.

| 버전 | 날짜 | 변경 |
|---|---|---|
| 0.1 | 2026-12-09 | CLAUDE.md의 계약 그대로 (obs/action/20 Hz/300 step/Policy API). Phase 3~4-1에서 batch 형식(원시값, 아래 4절)과 평가 방식(`configs/eval.yaml`)을 구체화했다. 계약 자체는 바뀌지 않았다 |
| 0.1 (버전 유지) | 2026-12-09 | **평가 시드 보강.** 공식 평가를 50개에서 **100개** (`configs/eval_seeds.json` `seeds` 100000~100099의 앞 100개, `official_episodes: 100`)로 늘렸다. 체크포인트 선택용 **dev 시드** 200000~200019 (`dev_seeds`, `eval.py --seed-set dev`)를 따로 두고, 공식 시드는 최종 보고에만 쓴다. 실행 방식(exec_horizon 20, ensembling 꺼짐)과 Policy API는 그대로라서 버전은 올리지 않았다. 이전 공식 50개는 새 100개의 앞부분이다 |
| 0.1 (버전 유지) | 2026-12-10 | **선택 규칙 보강 (`v1.1-act-baseline`).** dev 시드를 20개에서 **100개** (200000~200099, 앞 20개는 그대로)로 늘렸다. 체크포인트 순위는 dev 3 cm 성공률 → **1.5 cm 성공률** → xy 거리 중앙값 → 앞 step이다. 결과에 영역(hard/easy) 기록을 더했다 (13절). 실행 방식과 Policy API는 그대로다 |
| 0.1 (버전 유지) | 2026-12-11 | **선택 규칙 고정 (`v1.2-act-baseline`).** 후보 = dev 3 cm 성공률이 실행 최고값에서 2%p 이내인 체크포인트, 후보 중 1.5 cm 최대 → xy 중앙값 → 앞 step (9절). 평가 방식, 시드, Policy API는 그대로다 |

계약(관측, 행동, 제어 주기, 데이터셋, Policy API, 평가 방식)을 바꿔야 하면 먼저 A와 상의한다.
바꾸면 버전을 올리고 이 표에 적는다.

## 2. 설치
의존성은 `pyproject.toml` 하나로 관리한다. uv와 conda 중 편한 쪽을 쓰면 된다.

```bash
git clone --recurse-submodules <repo>    # 이미 clone했다면: git submodule update --init
git checkout v0.1-interface
```

**uv (권장, 결과 재현 기준)**
```bash
uv sync --extra snn          # .venv 생성 (Python 3.11), spikingjelly 포함
uv run pytest -q
```

**conda**
```bash
conda env create -f environment.yml    # 저장소 루트에서. env 이름 snn-act
conda activate snn-act
pip install -e ".[snn]"
pytest -q
```

참고 사항
- 헤드리스 렌더링은 `MUJOCO_GL=egl`을 쓴다 (안 되면 `osmesa`, 미검증). `eval.py`와 테스트는 지정이 없으면 egl을 쓴다.
- ROS를 source한 셸은 `PYTHONPATH`에 ROS 패키지가 앞에 끼어든다. 이상한 import 오류가 나면 `unset PYTHONPATH` 후 다시 실행한다.
- 첫 실행 때 torchvision이 ResNet18 ImageNet 가중치(45 MB)를 내려받는다 (`~/.cache/torch`).
- 확인한 버전 (A의 기계, uv): Python 3.11.14, mujoco 4.1.0, torch 2.15.0+cu132, RTX 5090.

## 3. 데이터 받기
에피소드 데이터(1.9 GB)는 git에 없다. A에게서 압축 파일을 받아서 푼다.

| 파일 | 크기 | SHA-256 |
|---|---|---|
| `snn-act_episodes_v0.1.tar` | 1,903,667,200 B (1.8 GiB) | `8ab1a93bed72e1a68446b2fc2f0477a16cf97cb710ec424dc527a6fd0fccf0a6` |
| `snn-act_episodes_v0.1.tar.sha256` | 92 B | 위 체크섬 한 줄 |

내용은 `episodes/episode_000000.hdf5` ~ `episode_000219.hdf5` (220개)와 `episodes/collect_log.jsonl`이다.
HDF5 안의 이미지가 이미 gzip이라 추가 압축은 하지 않았다.

```bash
# 저장소 루트에서. tar와 sha256 파일을 같은 곳에 둔다
sha256sum -c snn-act_episodes_v0.1.tar.sha256       # "OK"
tar -xf snn-act_episodes_v0.1.tar -C data            # -> data/episodes/
uv run python -m data.validate data/episodes         # 마지막 줄 "validate 통과"
uv run pytest -q                                     # test_env_obs_matches_dataset_sample도 이제 실행된다
```

- `data/splits.json`(val 20 = seed 200~219, train 200 = seed 0~199)과 `data/dataset_stats.json`은 git에 있다.
  - 정규화 통계는 train 200개로 계산했다.
  - **ANN/SNN 모두 이 두 파일을 그대로 쓴다. 다시 만들지 않는다** (`python -m data.prepare`는 덮어쓰기를 거부한다).
- **재수집(`python -m data.collect`)은 권하지 않는다.**
  - 같은 기계에서는 action/qpos가 비트 단위로 재현된다.
  - 다른 기계(다른 CPU, MuJoCo 빌드)에서의 재현성은 검증하지 않았다.
  - 이미지는 같은 기계에서도 GPU 렌더링 비결정성으로 ±1 다르다.
  - 비교 실험은 A와 같은 데이터 파일로 해야 한다.
- `validate`는 각 에피소드의 첫 qpos가 이 기계에서 시뮬레이션한 home 정착 상태와 1e-3 rad 안에서 같은지도 본다.
  - 이 검사가 실패하면 MuJoCo 버전이나 빌드 차이일 수 있으니 A에게 알려준다.
  - 데이터 자체는 그대로 써도 된다.

**(A용) 압축 파일 만들기.** 같은 파일에서 만들면 체크섬이 같게 나오도록 정렬, 소유자, 시각을 고정한다.
```bash
mkdir -p dist
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime='2026-12-09 00:00:00Z' \
    -cf dist/snn-act_episodes_v0.1.tar -C data episodes
(cd dist && sha256sum snn-act_episodes_v0.1.tar > snn-act_episodes_v0.1.tar.sha256)
```
- 2026-12-09에 실제로 만들었다 (0.6 s). 두 번 만들어도 체크섬이 같았다.
- 다른 곳에 풀어서 `validate`를 통과했고, `diff -r`로 원본과 같음을 확인했다.

## 4. batch 형식 (학습과 평가가 같다)
Dataset과 env 모두 **원시값**을 준다. 정규화와 역정규화는 정책 내부에서 한다 (계약 5).

| 키 | 모양 | dtype | 내용 |
|---|---|---|---|
| `qpos` | (B, 8) | float32 | 오른팔 관절각 7 (rad) + 그리퍼 (0 = 열림, 1 = 닫힘) = `obs["state"]` |
| `images` | (B, 2, 3, 240, 320) | uint8 | [wrist, third] RGB, CHW |
| `action` | (B, K, 8) | float32 | 학습 batch만. action[t : t+K]: 관절 **목표** 7 (rad, 절대값) + 그리퍼 명령 [0, 1] |
| `is_pad` | (B, K) | bool | 학습 batch만. True = 에피소드 끝을 넘은 패딩 (마지막 action으로 채움, loss에서 뺀다) |
| `episode`, `t` | (B,) | int64 | 학습 batch만. 디버그용 |

- 학습 batch: `data.dataset.make_datasets(K, num_episodes)` → `EpisodeDataset`을 `DataLoader`로 묶은 것.
  - `--num-episodes N`은 `splits["train"][:N]`이다.
- 평가 obs batch: `policy.base.obs_to_batch(obs)` → `{"qpos", "images"}`.
  - env obs(`state` (8,), `images[cam]` (240, 320, 3))를 위 형식으로 바꾸는 **공용 함수**다.
  - env.reset(0)의 obs_to_batch는 데이터 episode 0, t = 0 샘플과 qpos가 완전히 같다. 이미지는 ±1 이내다 (테스트).
- 정규화 도구:
  - `data.dataset.images_to_float` (/255 + ImageNet mean/std)
  - `policy.common.StatsNormalizer(load_stats())` (mean/std를 buffer로 가져서 체크포인트에 같이 저장된다)
- HDF5의 `/extras/phase`, `/extras/cube_pos`는 분석용이다. 정책 입력이나 학습 target으로 쓰지 않는다.

## 5. Policy 인터페이스 (`policy/base.py`)
```python
class Policy(nn.Module):
    chunk_size: int                                    # K
    def forward(self, batch) -> dict                    # 학습. "loss" (스칼라 텐서) 필수, 나머지 키는 기록용 스칼라
    def predict_chunk(self, obs_batch) -> Tensor        # (B, K, 8) 원시 단위 action. 역정규화까지 정책 안에서. CPU 입력도 받는다
    def reset(self) -> None                             # 에피소드 시작. ANN은 no-op, SNN은 뉴런 상태 초기화
```

호출하는 쪽
- `eval.py`는 에피소드마다 `policy.reset()` → `env.reset(seed)` 순서로 시작한다.
  - 큐가 비면 `predict_chunk(obs_to_batch(obs))`를 부르고, 앞의 `exec_horizon`(20)개 action을 실행한다.
  - 300 step 에피소드면 forward는 15회다. 성공하면 에피소드가 일찍 끝나서 더 적다.
- `train.py`는 batch마다 `policy.reset()` → `policy(batch)` → `loss.backward()`.
  - val은 `forward`의 loss들과 함께 `predict_chunk` 경로의 L1(`l1_infer`)을 계산한다.
  - `l1_infer`는 정책과 무관하게 같은 공식(정규화 공간 masked L1)이라 ANN/SNN을 바로 비교할 수 있다.
- 체크포인트는 `policy/checkpoint.py`가 저장하고 불러온다 (`model` state_dict, `config` 전체, `interface_version`, `step`).
  - `load_policy(path)`는 config의 `policy.name`으로 registry에서 정책을 다시 만든다. 그래서 SNN도 같은 `eval.py`로 평가된다.

## 6. ACT 구조와 모듈 경계
B = batch, D = hidden_dim (512), K = chunk_size (40), 이미지 토큰 N = 2 카메라 × 8 × 10 = 160, 인코더 토큰 S = 2 + N = 162.

| 모듈 (`config` 키) | 입력 | 출력 | ANN 구현 (등록 이름) |
|---|---|---|---|
| `backbone` | images float (B, 2, 3, 240, 320), ImageNet 정규화 후 | tokens (B, N, D), pos (1, N, D) | `resnet18`: ResNet18(사전학습, 카메라 간 공유, BN 고정) + 1×1 conv, 2D 사인 위치 |
| `encoder` | x (B, S, D) = [z, state, 이미지 토큰], pos (1, S, D), key_padding_mask None | (B, S, D) | `transformer`: post-norm self-attention 층 × 4 |
| `decoder` | query_pos (K, D), memory (B, S, D), memory_pos (1, S, D) | (B, K, D) | `transformer`: 층(self-attn + cross-attn + FFN) × 1 + LayerNorm. 쿼리 내용은 0에서 시작 |
| `head` | (B, K, D) | (B, K, 8) 정규화 action | `linear` |
| `cvae_encoder` (학습 전용) | qpos_n (B, 8), action_n (B, K, 8), is_pad (B, K) | mu, logvar (B, 32) | `transformer`: [CLS, state, action × K] self-attention × 4 |

조립은 `ACTPolicy` (`policy/act/policy.py`)가 한다.
- 위 모듈 밖에 정책이 직접 갖는 작은 층(glue)이 있다: `state_proj` (8→D), `latent_proj` (32→D), `extra_pos` (2, D), `query_embed` (K, D).
- 이미지 토큰은 카메라 순서 [wrist 80개, third 80개]다.
  - 위치 임베딩은 두 카메라를 가로로 이어 붙인 8 × 20 격자에서 계산한다. 그래서 카메라끼리 위치가 겹치지 않는다.
- 추론 때 z = 0이고 `cvae_encoder`는 불리지 않는다.
- loss = masked L1(정규화 action, 패딩 제외) + 10 · KL.

공용 부품 (`policy/common.py`, ANN/SNN 공통)
- `make_activation(spec)`: 모든 활성화(ResNet의 ReLU 17개, FFN의 ReLU)를 이것으로 만든다. 사용 위치마다 새 모듈이라 상태가 공유되지 않는다.
- `make_norm(spec, n)`: 모든 정규화 층(LayerNorm, ResNet의 FrozenBatchNorm2d)을 이것으로 만든다.
- `MultiHeadAttention`: q/k/v/out `nn.Linear` + matmul + softmax로 직접 구현했다.
  - `nn.MultiheadAttention`, `nn.Transformer*Layer`는 쓰지 않는다 (테스트로 확인).
  - torch 표준 구현과 출력이 같다 (테스트).
- `FeedForward`, `sine_pos_1d/2d`, `masked_l1`.

설정은 `configs/act.yaml`의 `policy` 절이다.
- 모듈과 활성화/정규화는 전부 문자열로 고른다: `backbone: resnet18`, `activation: relu`, `norm: layernorm`, `backbone_norm: frozen_batchnorm2d`.
- 문자열 대신 `{name: ..., 인자: 값}` dict를 쓰면 나머지 키가 builder의 keyword 인자로 넘어간다.

## 7. 모듈별 파라미터 수와 연산량
`python tools/profile_modules.py` (configs/act.yaml)
- 추론 1회 = `predict_chunk` 한 번, B = 1.
- MAC = FLOPs/2. torch 내장 `FlopCounterMode`로 conv/linear/matmul만 센다. 정규화, softmax, 활성화, 덧셈 같은 원소 연산은 세지 않는다.
- 활성화 원소 수 = `make_activation`으로 만든 모듈의 출력 원소 수 합이다. SNN으로 바꾸면 타임스텝당 뉴런 수에 해당한다.

| 모듈 | 파라미터 (M) | MAC (G) | 비율 | conv | linear | attn matmul | 활성화 원소 수 |
|---|---:|---:|---:|---:|---:|---:|---:|
| backbone | 11.430 | 5.6775 | 64.0% | 5.6775 | 0 | 0 | 7,086,080 |
| encoder | 17.333 | 2.9103 | 32.8% | 0 | 2.8028 | 0.1075 | 2,073,600 |
| decoder | 5.386 | 0.2872 | 3.2% | 0 | 0.2789 | 0.0083 | 128,000 |
| head | 0.004 | 0.0002 | 0.0% | 0 | 0.0002 | 0 | 0 |
| glue | 0.043 | 0.0000 | 0.0% | 0 | 0.0000 | 0 | 0 |
| **추론 합계** | **34.195** | **8.8753** | 100% | 5.6775 | 3.0819 | 0.1158 | 9,287,680 |
| cvae_encoder (학습 전용) | 17.375 | 0.7341 | - | 0 | 0.7269 | 0.0072 | 537,600 |

- 전체 파라미터는 51.57 M이다. 그중 17.4 M이 학습 때만 쓰이는 cvae_encoder다.
- 검산 (encoder 층당):
  - linear 4·D²·S + 2·D·ff·S = 0.170 + 0.531 = 0.700 GMAC, 4층이면 2.80 G
  - attention matmul 2·S²·D = 0.027 GMAC, 4층이면 0.108 G
- backbone(ResNet18 × 2 카메라)이 추론 연산의 64%, encoder가 33%다. decoder와 head는 합쳐 3%다.
  - SNN으로 바꿀 모듈을 고를 때 이 비율을 참고한다.
- **cvae_encoder는 학습 때만 쓰인다.** 추론에서는 z = 0이고 이 모듈은 불리지 않는다 (`profile_modules.py`가 확인).
  - 그래서 **추론 에너지에 포함하지 않는다.** SNN에서 이 모듈을 바꿀 필요도 없다.
- 측정값: RTX 5090에서 B = 1 forward 약 3 ms (eval 로그의 `forward_ms_mean`). 에너지 추정의 근거로 쓰지는 않는다.
  - 공식 평가 results.json의 `forward_ms_mean` 6~7 ms는 평가 6개를 동시에 돌린 값이라 단독 측정보다 크다.

**작은 ANN** (`configs/act_small.yaml`: hidden 256, feedforward 1024, 나머지 동일. `tools/profile_modules.py --ckpt runs/act_small_n200_s0/step_100000.pt`)

| 모듈 | 파라미터 (M) | MAC (G) | 비율 | conv | linear | attn matmul | 활성화 원소 수 |
|---|---:|---:|---:|---:|---:|---:|---:|
| backbone | 11.298 | 5.6566 | 90.0% | 5.6566 | 0 | 0 | 7,086,080 |
| encoder | 3.159 | 0.5634 | 9.0% | 0 | 0.5096 | 0.0537 | 663,552 |
| decoder | 1.054 | 0.0621 | 1.0% | 0 | 0.0579 | 0.0041 | 40,960 |
| head | 0.002 | 0.0001 | 0.0% | 0 | 0.0001 | 0 | 0 |
| glue | 0.022 | 0.0000 | 0.0% | 0 | 0.0000 | 0 | 0 |
| **추론 합계** | **15.535** | **6.2821** | 100% | 5.6566 | 0.5676 | 0.0579 | 7,790,592 |
| cvae_encoder (학습 전용) | 3.180 | 0.1358 | - | 0 | 0.1322 | 0.0036 | 172,032 |

- transformer 쪽 MAC은 3.20 → 0.63 G로 1/5이 됐지만, backbone(ResNet18, 1×1 conv만 512 → 256)은 거의 그대로라 전체는 8.88 → 6.28 G (71%)다.
- 성공률은 기본과 같은 수준이다 (13절, 3 cm 98%). 즉 이 과제에서 transformer 폭은 성능의 병목이 아니고, **연산은 backbone이 지배한다**.

## 8. Spiking ACT 작업 시작

### 8.0 무엇을 바꿀 것인가 (비교 기준은 작은 ANN)
SNN의 비교 기준은 **작은 ANN** (`configs/act_small.yaml`: hidden 256, feedforward 1024, seed 3개)이다. 판정 기준은 13.1절에 있다.
작은 ANN의 연산은 backbone이 지배한다. 그래서 **SNN 교체의 주 목표는 backbone**이다.
- encoder만 SNN으로 바꾸면, 연산을 0으로 만든다고 해도 줄일 수 있는 것은 전체의 **9% (encoder)**, decoder까지 바꿔도 **10%** 미만이다.
- backbone(ResNet18 × 2 카메라)이 **90%**다. 에너지 이득을 보려면 backbone의 conv 층을 스파이킹으로 바꿔야 한다.

작은 ANN 모듈별 MAC과 forward 1회 추정 에너지 (`tools/profile_modules.py --ckpt runs/act_small_n200_s0/step_080000.pt`, B = 1, 4.6 pJ/MAC. seed와 step에 무관)

| 모듈 | 파라미터 (M) | MAC (G) | 비율 | 추정 에너지/forward (mJ) |
|---|---:|---:|---:|---:|
| backbone | 11.298 | 5.6566 | 90.0% | 26.02 |
| encoder | 3.159 | 0.5634 | 9.0% | 2.59 |
| decoder | 1.054 | 0.0621 | 1.0% | 0.29 |
| head | 0.002 | 0.0001 | 0.0% | 0.00 |
| glue | 0.022 | 0.0000 | 0.0% | 0.00 |
| **추론 합계** | **15.535** | **6.2821** | 100% | **28.90** |

- 참고로 본 ANN(D 512)은 8.8753 GMAC = 40.83 mJ/forward이고 backbone 64% / encoder 33%다 (7절).
  본 ANN 기준으로는 encoder 교체만으로도 여지가 크게 보이지만, 같은 성능의 작은 ANN이 있으므로 비교 기준은 작은 ANN이다.
- 에피소드당 에너지 = forward당 × 에피소드당 forward 횟수 (작은 ANN seed 3개 평균 9.96회 → 288 mJ, 13절).
- SNN 쪽 추정식(SOP × E_AC + 실수 입력 층 MAC × E_MAC)은 README 5절, 규칙은 10절이다.
  첫 conv처럼 실수 이미지를 받는 층은 스파이킹으로 바꿔도 MAC으로 센다.

### 8.1 팀원 규칙
1. **`policy/spiking_act/`와 `energy/` 안만 수정한다.**
   - 나머지(`sim/`, `data/`, `train.py`, `eval.py`, `policy/base.py`, `policy/common.py`, `policy/registry.py`, `policy/act/`, `configs/`)는 공유 파일이다.
   - 바꿔야 하면 A에게 말한다.
   - 필요한 ANN 부품은 import해서 재사용하거나 상속한다.
2. registry에 **`spiking_*` 이름**으로 등록한다 (모듈, 활성화, 정규화, 정책). `policy/spiking_act/__init__.py`에서 등록 모듈을 import하면 된다.
   - registry가 `policy.spiking_act`를 자동으로 import한다.
   - 이 import가 실패하면(예: spikingjelly 미설치) 경고만 내고 ANN은 계속 동작한다.
   - 이름을 찾지 못하면 KeyError에 import 오류가 같이 나온다.
3. **`reset()`에서 뉴런 상태(막전위 등)를 초기화한다** (계약 5).
   - eval은 에피소드 시작에만 `reset()`을 부른다.
   - forward 한 번 안에서 T 스텝을 돌리는 방식이면 forward 시작에서도 상태를 지우는 것을 권한다.
     그렇지 않으면 forward 사이에 상태가 남아 결과가 호출 순서에 따라 달라진다.
4. **타임스텝 T, 뉴런 종류, 임계값 같은 SNN 하이퍼파라미터는 config로 둔다.** 모듈 spec dict 인자나 `policy` 절의 키로 둔다.
   - config는 체크포인트에 그대로 저장되므로 결과와 함께 남는다.
5. config 파일은 `policy/spiking_act/configs/` 안에 둔다. `configs/act.yaml`을 복사해 바꾼다 (상속 기능은 없다).
   - `data` 절(`stats`, `splits`)은 그대로 둔다.
   - `train` 절은 실험에 맞게 바꿔도 되지만, 바꾼 값은 결과와 함께 보고한다.
6. 평가는 반드시 `eval.py`로 한다. `configs/eval.yaml`(시드, `exec_horizon` 20, temporal ensembling 꺼짐)을 바꾸지 않는다.
   - 체크포인트 선택과 설정 결정은 **dev 시드** (`--seed-set dev`, 200000~200099의 100개)로만 한다.
     순위 규칙은 9절 `tools/select_ckpt.py`와 같다.
   - 공식 시드 100개 (`eval.py` 기본)는 고른 체크포인트 하나의 최종 보고에만 쓴다. ANN도 같은 절차를 따랐다.
7. 산출물(`runs/`, `*.pt`, 동영상)은 git에 올리지 않는다 (`.gitignore`).

### 8.2 새 모듈 등록: 최소 예시
아래 코드를 `policy/spiking_act/` 아래에 두면 바로 동작한다. 실제로 이 저장소에 붙여 돌려 봤다:
생성, forward/backward, reset, predict_chunk가 모두 동작했다. `ToyLIF`는 설명용이다.
실제 구현은 SpikingJelly 뉴런(surrogate gradient 포함)과 `functional.reset_net`을 쓰면 된다.

```python
# policy/spiking_act/__init__.py
from policy.spiking_act import modules  # noqa: F401  (import하면 등록된다)

# policy/spiking_act/modules.py
import torch
from torch import nn

from policy.act.policy import ACTPolicy
from policy.act.transformer import TransformerEncoder
from policy.registry import register


class ToyLIF(nn.Module):
    """설명용 LIF. 실제로는 SpikingJelly 뉴런을 쓴다 (Heaviside에는 gradient가 없음)."""

    def __init__(self, tau=2.0, v_th=1.0):
        super().__init__()
        self.tau, self.v_th, self.v = tau, v_th, None

    def forward(self, x):
        if self.v is None:
            self.v = torch.zeros_like(x)
        self.v = self.v + (x - self.v) / self.tau
        spike = (self.v >= self.v_th).to(x.dtype)
        self.v = self.v * (1 - spike)            # hard reset
        return spike

    def reset_state(self):
        self.v = None


@register("activation", "spiking_toy_lif")      # make_activation({"name": "spiking_toy_lif", "tau": 2.0})
def build_toy_lif(tau=2.0, v_th=1.0):
    return ToyLIF(tau, v_th)


class SpikingEncoder(nn.Module):
    """입출력 모양은 ANN encoder와 같다: (x (B, S, D), pos, key_padding_mask) -> (B, S, D)."""

    def __init__(self, pcfg, T, neuron):
        super().__init__()
        self.T = T
        self.inner = TransformerEncoder(pcfg["hidden_dim"], pcfg["nheads"], pcfg["dim_feedforward"],
                                        pcfg["enc_layers"], pcfg.get("dropout", 0.1), act=neuron)

    def reset_state(self):
        for m in self.inner.modules():
            if hasattr(m, "reset_state"):
                m.reset_state()

    def forward(self, x, pos=None, key_padding_mask=None):
        self.reset_state()                       # forward 한 번 = 독립된 T 타임스텝
        out = 0
        for _ in range(self.T):                  # 같은 입력을 T번 넣는다 (직접 부호화)
            out = out + self.inner(x, pos, key_padding_mask)
        return out / self.T                      # 발화율 -> 다음 모듈(ANN decoder)로


@register("encoder", "spiking_transformer")     # builder(pcfg, **spec의 나머지 키)
def build_spiking_encoder(pcfg, T=4, neuron="spiking_toy_lif"):
    return SpikingEncoder(pcfg, T, neuron)


@register("policy", "spiking_act")              # 클래스도 등록할 수 있다: SpikingACTPolicy(cfg)
class SpikingACTPolicy(ACTPolicy):
    def reset(self):                             # 계약 5: 에피소드 시작마다 eval.py가 부른다
        for m in self.modules():
            if m is not self and hasattr(m, "reset_state"):
                m.reset_state()
```

config (`policy/spiking_act/configs/spiking_act.yaml` = `configs/act.yaml` 복사 후 아래만 변경):
```yaml
policy:
  name: spiking_act
  encoder: {name: spiking_transformer, T: 4, neuron: {name: spiking_toy_lif, tau: 2.0}}
  # 나머지 backbone/decoder/head/cvae_encoder는 ANN 그대로 쓰거나 같은 방식으로 바꾼다
```

```bash
uv run python train.py --config policy/spiking_act/configs/spiking_act.yaml --num-episodes 200 --out runs/spiking_act
uv run python eval.py --policy spiking_act --ckpt runs/spiking_act/best.pt --episodes 50 --save-video 3
uv run python tools/profile_modules.py --ckpt runs/spiking_act/best.pt   # 참고: MAC은 ANN 기준 계수 (T와 발화율은 반영 안 됨)
```

같은 패턴(더미 encoder/decoder를 등록하고 config 문자열만 바꿔 forward, predict_chunk 실행)은
`tests/test_policy.py::test_swap_modules_by_config_string`에 있다.

### 8.3 처음 해볼 것 (권장 순서)
1. 데이터를 풀고 `pytest -q`를 돌린다 (A의 기계에서 49 passed).
2. `uv run python eval.py --policy act --config configs/act.yaml --episodes 2`
   - 학습 안 된 정책으로 평가 경로를 확인한다. 실패는 정상이고, 에피소드당 forward는 15회다.
3. 위 예시처럼 모듈 하나를 바꾼 정책으로 과적합 테스트를 한다:
   `train.py --num-episodes 1 --steps 10000` 후 `eval.py --seeds 0`
   - ANN 결과(아래 9절)와 비교해서 학습이 되는지 먼저 본다.

### 8.4 SNN 결과 (최종, 2026-12-14)
브랜치는 `snn/small-backbone`이다. 절차는 13.1절 판정 기준과 9절 v1.2 선택 규칙 그대로이고, 결과를 본 뒤 바꾸지 않았다.
값이 세 개인 행은 seed 3개 평균 [최소, 최대]다. 에너지는 10절 규칙이고, 입력은 `small_ann/obs_dump.pt` 200개다.

| 모델 | 3 cm | 1.5 cm | mJ/에피소드 | 판정 |
|---|---|---|---:|---|
| 작은 ANN s0~s2 (기준) | 96.0% [95, 97] | 90.0% [88, 92] | 287.9 | 기준 |
| 대조군 ANN: 작은 ANN 선택 체크포인트 + `train.py` 30k (같은 학습량) | 98.3% [96, 100] | 93.3% [92, 94] | 280.4 | 비교용 |
| **backbone-only SNN C0~C2** | **95.7% [91, 99]** | 82.7% [76, 89] | **66.8** [63.4, 68.6] | **통과** |
| B1 (C0와 같은 시작, 증류 없음) | 46% | 31% | 75.1 | 불통과 |
| **B2 (참고, 보정 데이터 오염)**: 임계값을 공식 시드 관측(obs_dump)으로 보정 | 93% | 86% | 67.8 | 판정에 쓰지 않음 |
| 박사님 encoder-only / encoder+backbone / backbone-only (D 512) | 99% / 46% / 76% | 90% / 23% / 53% | 329.8 / 134.8 / 196.8 | 모두 불통과 |

**C0~C2 구성** (`policy/spiking_act/small_backbone.py`, `train_small.py`)
- backbone ResNet18의 ReLU 17곳을 LIF로 바꿨다 (tau 2, hard reset, ATan, T 4, T 평균 출력).
  - stem conv는 한 번만 계산한다.
  - 나머지 conv 입력은 이진 스파이크이고, 임계값은 다음 층 가중치에 곱한다.
- encoder, decoder, head는 ANN 그대로다.
- 시작점: 작은 ANN s0/s1/s2의 v1.2 선택 체크포인트 (80k / 100k / 80k)
- 임계값: 층별 p99. 보정 입력은 **학습 분할 200프레임**이다 (`tools/snn_small/calib_obs.py`).
  - `policy/spiking_act/data_guard.py`가 보정, λ 결정, 학습 데이터에 평가 시드(100000 이상)가 들어가면 멈춘다.
- 학습: BN affine(통계 고정) + layer1~4 증류(교사 = 시작 ANN) 30k, lr 1e-5, effective batch 8 (micro 2 × 4), FP16
  - 증류 가중치 λ = 처음 100 step의 평균 L1 / 평균 MSE
- 재현: `tools/snn_small/make_clean_config.py`, `run_C_chain.sh`(이어 학습 지원), `collect_c.py`

**같은 seed 짝 (공식)**
- SNN − 작은 ANN: 3 cm −0.3%p [−4, +3], 1.5 cm −7.3%p [−14, −3]
- SNN − 대조군: 3 cm **−2.7%p [−5, −1]**, 1.5 cm **−10.7%p [−16, −5]**
- 대조군 − 작은 ANN: 3 cm +2.3%p, 1.5 cm +3.3%p. 추가 30k가 ANN에도 이득이다.

**지연** (`tools/snn_small/latency.py`, batch 1, 워밍업 20 + 100회, FP32, 최적화 없음, s0 / C0)
- GPU(RTX 5090): 1.92 ms 대 11.0 ms (5.7배)
- CPU(4 스레드): 20.3 ms 대 94.4 ms (4.9배)
- 공유 GPU다. 측정 순간 다른 compute 프로세스는 nvidia-smi에 보이지 않았다. 다른 작업이 GPU를 쓰면 값이 달라진다.

**한계**
1. 최저 seed C1이 정확히 기준선(91.0%)이다.
2. 1.5 cm 정밀도 손실이 크다. 실패는 손목 재배치가 필요한 hard 영역에 몰린다 (hard 3 cm: SNN 88.1%, 대조군 95.2%).
3. SNN은 학습이 끝난 ANN에 30k를 더 학습했다. 같은 학습량 대조군과의 비교는 위 짝 차이다.
4. 에너지는 45 nm 이론 연산 에너지다. 뉴로모픽 하드웨어를 가정하고, 메모리 접근과 뉴런 갱신은 빠져 있다.
5. GPU/CPU에서는 SNN이 5~6배 느리다.

**B2를 뺀 이유**: B2는 임계값 보정 입력으로 공식 평가 시드의 관측(obs_dump)을 썼다. 결과와 체크포인트(`runs/small/b2/`, `NOTE_CONTAMINATED.txt`)는 남겼지만, 결과에는 쓰지 않는다.
학습 분할로 다시 보정한 C0(같은 seed)는 99%였다. 차이(+6%p)는 seed 간 폭 안이어서, 오염의 영향은 구분하지 못했다.

상세: `reports/20261214_2220_snn_final_summary.md`(대조군, 지연, 그림), `reports/20261214_1955_snn_small_clean_seeds.md`(C0~C2), `reports/20261214_0957_snn_small_backbone.md`(A, B1, B2).

## 9. 학습과 평가 도구

### train.py
```bash
python train.py --config configs/act.yaml [--num-episodes {50,100,200}] [--steps 30000] [--out runs/act_n200] [--resume]
```

출력 폴더 (`--out`, 기본 `runs/<config 이름>_n<N>`)
- `config.yaml`: CLI 덮어쓰기를 반영한 전체 config + git commit
- `metrics.jsonl`: train(loss/l1/kl, `log_every`마다 평균)과 val
  - val: forward loss/l1/kl, `l1_infer` = predict_chunk 경로의 정규화 L1, `l1_infer_rad` = 팔 관절 원시 L1
  - val은 고정 표본 400개(50 batch)로 계산한다
- `step_XXXXXX.pt`: `ckpt_every`마다
- `best.pt`: val `l1_infer` 최소
- `last.pt`: 마지막. optimizer 포함, `--resume`용

과적합 테스트 (2026-12-09, ANN ACT, `configs/act.yaml` 그대로)
- 명령: `--num-episodes 1 --steps 10000` (train = seed 0, 180 step)
- 시간: RTX 5090에서 54 step/s, 약 3분
- train L1 (dropout 포함): 0.41 (100 step) → 0.149 (500) → 0.065 (2k) → 0.042 (5k) → **0.031 (10k)**
  - 정규화 단위이고, 아직 천천히 내려가는 중이다
- 추론 경로 L1 (eval 모드, z = 0, 학습 에피소드 전체): **0.032**
  - 팔 관절 평균 0.0065 rad (0.37°), 그리퍼 0.036
- seed 0 롤아웃 (`eval.py --seeds 0`): **성공, 179 step** (전문가 180 step), 최종 xy 3.9 mm, forward 9회
- val L1은 0.74로 높다. 에피소드 1개라 일반화가 안 되는 것은 예상한 결과다.

### eval.py
```bash
python eval.py --policy act --ckpt runs/act/best.pt [--save-video 3] [--dump-obs 64] [--out DIR]   # 공식 100 에피소드
python eval.py --policy act --ckpt runs/act/step_010000.pt --seed-set dev                          # dev 100 에피소드 (체크포인트 선택)
python eval.py --policy act --config configs/act.yaml --episodes 2     # 체크포인트 없이 (학습 안 된 정책)
python eval.py --policy act --ckpt ... --seeds 0,1                     # 지정 시드 (비공식, results.json에 official_seeds false)
```
- 시드: `configs/eval_seeds.json`. 수집 시드(0~99999)와 겹치지 않는다.
  - `--seed-set official` (기본): `seeds` (100000~100099)의 앞에서 `--episodes`개, 기본 100개 (`configs/eval.yaml` `official_episodes`). **최종 보고 전용.**
  - `--seed-set dev`: `dev_seeds` (200000~200099) 100개. 체크포인트 선택용. 출력 폴더 기본값에 `_dev`가 붙는다.
  - `results.json`의 `seed_set`(`official` / `dev` / `custom`)과 `official_seeds`로 구분한다.
- 실행 방식: `configs/eval.yaml` (`exec_horizon` 20, temporal ensembling 꺼짐). ANN/SNN 공통이다.
- 출력 (`--out`, 기본 `<ckpt 폴더>/eval_<ckpt 이름>/`)

| 파일 | 내용 |
|---|---|
| `results.json` | 아래 항목 |
| `video_seed<seed>_<success\|fail_유형>.mp4` | wrist \| third, 20 fps. `--save-video N`: 앞의 N개 에피소드, `--save-success N`: 처음 성공한 N개, `--save-fail-per-type N`: 실패 유형마다 처음 N개 |
| `obs_dump.pt` | `--dump-obs N`: `predict_chunk`에 실제로 들어간 obs batch 앞에서 N개 (에피소드 순서) |

- `results.json`
  - `summary`:
    - `success_rate`: 3 cm 기준. 공식 성공률이고 env 성공 판정과 같다
    - `success_rate_ref_1p5cm`: 공식 성공이면서 종료 시점 큐브-목표 xy 거리 ≤ 1.5 cm
    - `num_forward_mean`, `num_forward_total`, `steps_mean`, `final_xy_dist_mean/median`, `forward_ms_mean`
    - `failure_counts`: 실패 유형별 개수 (아래)
  - `episodes[]`: `seed`, `success`, `success_ref`, `steps`, `num_forward`, `final_xy_dist` (m), `forward_ms_mean`,
    `failure_type` (성공이면 null), 진단값 `lifted`, `max_lift`, `held_at_end`, `num_releases`, `last_release`,
    `final_cube_z_err`, `final_gripper_state`, `final_contact`
  - 설정 전체: `eval`, `config`, `interface_version`, `ckpt`, `ckpt_step`
- `obs_dump.pt` 형식: `{"qpos": (N, 8) float32, "images": (N, 2, 3, 240, 320) uint8, "seed": (N,), "step": (N,), "policy", "ckpt", "interface_version", "note"}`.
  - `obs_to_batch` 형식 그대로다. 그래서 `policy.predict_chunk({"qpos": d["qpos"][i:j], "images": d["images"][i:j]})`로 바로 넣을 수 있다.
- 학습 안 된 정책 2 에피소드 확인 (2026-12-09): 두 에피소드 모두 300 step 실패, forward 15회. results.json, 동영상 2개, obs_dump.pt(20개)가 저장됐다.
- **실패 유형** (`eval.FailureTracker`, 큐브 위치/그리퍼 접촉/그리퍼 명령만으로 판정해서 정책 종류와 무관하다)

| 유형 | 판정 |
|---|---|
| `grasp` (파지 실패) | 큐브가 한 번도 들리지 않았다 (그리퍼와 접촉한 채 큐브 바닥이 상판 + 3 cm 위로 올라간 적 없음) |
| `drop` (운반 중 낙하) | 마지막으로 큐브와 접촉을 잃은(3 step 연속) 순간 그리퍼 명령이 닫힘(≥ 0.5)이었다 |
| `place` (놓은 위치 오차) | 그리퍼를 열어 놓았는데 큐브가 목표에서 3 cm 이상이거나 테이블 위에 바로 놓이지 않았다 |
| `timeout` (시간 초과) | 300 step 끝에 아직 쥐고 있거나, 3 cm 안에 놓였지만 성공 판정(10 step 유지)이 나지 않았다 |

  - Phase 2 전문가의 구간 기반 분류(`tools/expert_eval.py`)와 같은 에피소드(오프셋 파지 실패 12개: grasp 9, drop 1, place 2)에서 12/12 일치했다.
    `timeout`은 실제 정책 롤아웃(dev seed 200019, 끝까지 쥐고 있음)에서만 확인했다.

### tools/select_ckpt.py, tools/summarize_runs.py
```bash
python tools/select_ckpt.py runs/act_n200_s0 [--jobs 8]   # step_*0000.pt를 dev 100개로 평가 -> ckpt_selection.json/.png, selected.pt
python tools/summarize_runs.py                            # 13절 표 (실행별 eval_official/results.json + 선택된 체크포인트 MAC)
```
- **선택 규칙 (v1.2, 고정)**
  1. 후보: dev 3 cm 성공률이 그 실행의 **최고값에서 2%p 이내(포함)**인 체크포인트.
     2%p 범위는 최고값 기준으로 한 번만 적용한다 (체크포인트끼리 쌍으로 비교하지 않음. 98 → 96 → 94처럼 이어지지 않는다).
  2. 후보 중 dev 1.5 cm 성공률 최대 → dev 최종 xy 거리 중앙값 최소 → 앞 step.
  - 코드: `tools/select_ckpt.py`의 `candidates`, `select` (`TOL_3CM = 0.02`). 테스트: `test_select_ckpt_rank_rule`,
    `test_select_ckpt_regression_small_s0` (작은 ANN seed 0의 dev 100 표를 고정 입력으로 80k 선택 확인).
  - `ckpt_selection.json`에 `rule_version`, 체크포인트별 `candidate`가 들어간다. 그림의 옅은 띠가 후보 범위다.
  - 이미 있는 dev 결과는 다시 돌리지 않는다. 시드가 현재 dev 시드와 다르면(옛 20개 결과) 멈춘다.
- **이 규칙은 v1.2에서 고정한다. SNN 결과를 본 뒤에는 바꾸지 않는다.** ANN과 SNN 모두 이 규칙으로 고른다.
- 선택 규칙 변경 이력

  | 버전 | dev 시드 | 순위 | 바꾼 이유 |
  |---|---|---|---|
  | v1.0 | 20개 (200000~200019) | 3 cm 최대 → xy 중앙값 → 앞 step | 첫 규칙 |
  | v1.1 | 100개 (200000~200099) | 3 cm 최대 → 1.5 cm 최대 → xy 중앙값 → 앞 step | dev 20개가 거의 포화(95~100%)돼 선택이 시드 하나(200009)에 좌우됐다. 본 ANN seed 2가 10k를 골랐다 |
  | **v1.2** | 100개 (그대로) | **3 cm 최고 − 2%p 이내 후보** → 1.5 cm 최대 → xy 중앙값 → 앞 step | dev 100개에서도 3 cm가 97~100%에 몰려, 1 에피소드 차이(1%p)가 1.5 cm 10%p 차이를 이겼다 (작은 ANN seed 0: 30k 3 cm 100% / 1.5 cm 80%가 80k 99% / 89%를 이김). 2%p는 평가 비결정성과 dev 표본 잡음(1~2%p) 범위다 |
  - 체크포인트 10개 x dev 100개는 RTX 5090에서 동시 8개로 실행당 약 10분이다.
- SNN도 같은 절차로 고른다: dev로 선택 → 선택된 체크포인트 하나만 공식 100개.

## 10. 에너지 비교 규칙
1. **같은 추정기**로 ANN과 SNN을 잰다. 연산당 비용(예: MAC, AC의 pJ)과 공정 가정을 양쪽에 똑같이 쓴다.
   - 원소 연산(정규화, softmax, 활성화)을 셀지도 양쪽에 똑같이 정한다.
   - `tools/profile_modules.py`는 conv/linear/matmul만 센다.
2. **입력은 `eval.py --dump-obs`로 뽑은 실제 관측**을 쓴다.
   - ANN과 SNN에 **같은 `obs_dump.pt` 파일**을 넣는다.
     비교 기준이 작은 ANN이므로 14절의 `small_ann/obs_dump.pt` (작은 ANN 대표 체크포인트 공식 평가에서 뽑은 200개)를 쓴다.
   - SNN의 발화율은 입력에 따라 달라지므로 무작위 입력을 쓰지 않는다.
3. 에피소드당 에너지 = (forward 1회 에너지, dump 전체 평균) × (그 정책의 `results.json` `summary.num_forward_mean`).
   - 실행 방식(`exec_horizon` 20)이 같으므로 forward 횟수 차이는 에피소드 길이(성공 시 조기 종료) 차이에서만 나온다.
4. **cvae_encoder는 추론에 쓰이지 않으므로 포함하지 않는다.** 정책 밖의 env, 렌더링, 이미지 정규화(`images_to_float`)도 넣지 않는다.
5. 보고할 것:
   - 추정기 종류와 연산당 비용
   - T
   - 모듈/층별 발화율
   - forward 1회 에너지와 에피소드당 에너지
   - 성공률 (3 cm와 1.5 cm)
   - 어느 모듈을 SNN으로 바꿨는지

## 11. 정책에 필요한 정밀도 (Phase 2 전문가 실험)
`reports/20261209_1350_phase2_expert.md` 4절. 파지 위치를 일부러 어긋나게 하고 전문가 성공률을 쟀다.
- **닫힘 수직 축(그리퍼 x_g, 손가락이 닫히는 방향에 수직)이 민감하다.**
  - ±25 mm까지는 잡히지만, 어긋난 만큼 큐브가 치우쳐 들리고 놓은 위치 오차로 거의 1:1 전달된다 (25 mm → 23 mm).
  - ±30 mm에서는 0%다.
  - 성공 기준이 3 cm이므로, 파지 오차와 놓을 때 오차를 합쳐 3 cm 안이어야 한다.
  - 따라서 **파지 위치 오차 약 1 cm 이하**가 실질적인 목표다.
- 닫힘 축(y_g)은 손가락이 큐브를 가운데로 모아서 ±30 mm까지 100%다. yaw 오차는 ±45°까지 100%다.
- 3 cm 기준이 넉넉하므로 정밀도 차이는 1.5 cm 참고 성공률과 `final_xy_dist`로 본다.
  - 전문가 데이터는 최종 거리 중앙 1.6 mm, 최대 3.2 mm다.

## 12. 파일 지도
| 경로 | 내용 | 수정 |
|---|---|---|
| `sim/` | 장면, env (`PickPlaceEnv`), IK, 스크립트 전문가 | A |
| `data/` | 수집, 검증, 재생, Dataset, splits/stats | A |
| `policy/base.py` | `Policy`, `obs_to_batch` (계약) | A (상의 후) |
| `policy/registry.py` | `register`, `build_*` | A |
| `policy/common.py` | `make_activation`, `make_norm`, attention, FFN, 위치 임베딩, `StatsNormalizer` | A |
| `policy/act/` | ANN ACT (backbone, transformer, policy) | A |
| `policy/checkpoint.py` | 체크포인트 저장/불러오기 | A |
| `policy/spiking_act/` | Spiking ACT | **B** |
| `energy/` | 에너지 추정 | **B** |
| `train.py`, `eval.py` | 학습, 평가 (정책 종류 무관) | A |
| `configs/task.yaml`, `configs/eval.yaml`, `configs/eval_seeds.json` | 과제, 평가 방식 (공유 계약) | 상의 후 |
| `configs/act.yaml`, `configs/act_small.yaml` | ANN ACT 설정 (기본 / 작은 ANN) | A |
| `tools/profile_modules.py` | 모듈별 파라미터/MAC/활성화 수 | A |
| `tools/select_ckpt.py`, `tools/summarize_runs.py` | dev 체크포인트 선택, 실행별 요약 표 | A |
| `tests/` | `pytest -q` | 각자 |

## 13. ANN 기준선 결과 (`v1.2-act-baseline`, 2026-12-11)
공식 평가 = 공식 시드 100000~100099 (100개), `exec_horizon` 20, temporal ensembling 꺼짐.
체크포인트는 실행마다 10k 간격 10개를 **dev 시드 100개** (200000~200099)로 평가해 9절 규칙 v1.2(3 cm 최고 − 2%p 이내 후보 → 1.5 cm → xy 중앙값 → 앞 step)로 골랐다.
공식 시드는 고른 체크포인트 하나에만 썼다.
추정 에너지 = 4.6 pJ/MAC × MAC (conv/linear/attention matmul만, 10절). 에피소드당 = forward당 × 에피소드당 forward 횟수.

| 실행 | 선택 step | 3 cm | 1.5 cm | xy 중앙값 (mm) | hard 3 cm / 1.5 cm | easy 3 cm / 1.5 cm | forward/에피소드 | GMAC/forward | mJ/forward | mJ/에피소드 | 실패 파지/낙하/위치/시간 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 본 ANN 200 ep, seed 0 (**대표**) | 90k | 98% | 89% | 6.8 | 96% / 68% | 99% / 97% | 9.81 | 8.875 | 40.8 | 401 | 1/0/0/1 |
| 본 ANN 200 ep, seed 1 | 80k | 98% | 92% | 6.2 | 93% / 79% | 100% / 97% | 9.69 | 8.875 | 40.8 | 396 | 2/0/0/0 |
| 본 ANN 200 ep, seed 2 | 70k | 95% | 90% | 7.2 | 86% / 75% | 99% / 96% | 10.07 | 8.875 | 40.8 | 411 | 4/0/0/1 |
| **본 ANN, seed 3개 평균 [최소, 최대]** | - | **97.0%** [95, 98] | 90.3% [89, 92] | 6.8 [6.2, 7.2] | 91.7% [86, 96] / 73.8% [68, 79] | 99.1% [99, 100] / 96.8% [96, 97] | 9.86 | 8.875 | 40.8 | 402 [396, 411] | - |
| 작은 ANN 200 ep, seed 0 (**대표**) | 80k | 96% | 92% | 6.9 | 86% / 75% | 100% / 99% | 9.92 | 6.282 | 28.9 | 287 | 2/1/0/1 |
| 작은 ANN 200 ep, seed 1 | 100k | 95% | 88% | 6.8 | 86% / 71% | 99% / 94% | 9.97 | 6.282 | 28.9 | 288 | 1/2/0/2 |
| 작은 ANN 200 ep, seed 2 | 80k | 97% | 90% | 5.8 | 89% / 75% | 100% / 96% | 10.00 | 6.282 | 28.9 | 289 | 2/1/0/0 |
| **작은 ANN, seed 3개 평균 [최소, 최대] (SNN 비교 기준)** | - | **96.0%** [95, 97] | 90.0% [88, 92] | 6.5 [5.8, 6.9] | 86.9% [86, 89] / 73.8% [71, 75] | 99.5% [99, 100] / 96.3% [94, 99] | 9.96 | 6.282 | 28.9 | **288** (287.9) [287, 289] | - |
| 본 ANN 50 ep, seed 0 | 100k | 85% | 63% | 12.8 | 93% / 61% | 82% / 64% | 11.15 | 8.875 | 40.8 | 455 | 13/1/0/1 |
| 본 ANN 100 ep, seed 0 | 100k | 95% | 77% | 9.3 | 96% / 75% | 94% / 78% | 10.31 | 8.875 | 40.8 | 421 | 3/2/0/0 |

- 표는 `python tools/summarize_runs.py`의 출력이다 (`out/phase5/summary_runs_v1.2.json`, 인계 파일의 `summary_runs.json`).
- 실행별 선택 (v1.0 → v1.1 → v1.2). 공식 평가는 선택이 바뀐 실행만 다시 했다.

  | 실행 | v1.0 | v1.1 | v1.2 | 공식 3 cm / 1.5 cm (v1.1 → v1.2) |
  |---|---:|---:|---:|---|
  | 본 ANN seed 0 | 70k | 70k | **90k** | 99% / 89% → 98% / 89% |
  | 본 ANN seed 1 | 80k | 80k | 80k | 98% / 92% (그대로) |
  | 본 ANN seed 2 | 10k | 70k | 70k | 95% / 90% (그대로) |
  | 50 ep | 30k | 100k | 100k | 85% / 63% (그대로) |
  | 100 ep | 80k | 100k | 100k | 95% / 77% (그대로) |
  | 작은 ANN seed 0 | 100k | 30k | **80k** | 97% / 79% → 96% / 92% |
  | 작은 ANN seed 1 | - | 100k | 100k | 95% / 88% (그대로) |
  | 작은 ANN seed 2 | - | 80k | 80k | 97% / 90% (그대로) |

  - 옛 결과: v1.0은 `runs/<실행>/archive_v1.0_dev20/`, v1.1은 `runs/<실행>/archive_v1.1/`
    (8개 실행 모두 v1.1의 `ckpt_selection.{json,png}`, 바뀐 2개는 `eval_official/`도).
  - 비교는 `reports/20261211_0010_baseline_v1.1.md`, `reports/20261211_2230_ckpt_rule_v1.2.md`에 있다.
- 본 ANN seed 0은 dev 1.5 cm가 70k와 90k 모두 94%로 같고 xy 중앙값(5.9 vs 5.5 mm)으로 90k가 뽑혔다. 공식에서는 3 cm 1%p 차이다 (잡음 범위).
- 1~3%p 차이는 seed 간 차이와 평가 비결정성(같은 체크포인트 재평가에서 step 수 ±1) 범위 안이다.

### 13.1 SNN 판정 기준 (결과를 보기 전에 정한 기준, 2026-12-10)
README 6절, PLAN 6-2와 같은 내용이다. 작은 ANN seed 1, 2의 결과와 SNN 결과를 보기 전에 정했다.
**v1.2에서 판정 "규칙"은 그대로이고, 선택 규칙 변경으로 작은 ANN seed 0의 체크포인트가 바뀌어 수치만 다시 계산했다**
(v1.1: 96.3% → 91.3% 이상, 288 mJ. v1.2: 96.0% → **91.0%** 이상, 288 mJ (287.9)).
- **비교 기준**: 작은 ANN seed 3개 평균 (위 표: 3 cm **96.0%**, **288 mJ/에피소드** (정확히 287.9)).
- **성공률 유지**: SNN 공식 3 cm 성공률 ≥ 작은 ANN 평균 − 5%p (= **91.0%** 이상).
- **에너지**: 같은 추정 방식의 에피소드당 추정 에너지 < 작은 ANN (288 mJ, 287.9).
  - 추정 방식: 4.6 pJ/MAC, 0.9 pJ/AC, conv/linear/attention matmul만, 입력은 `small_ann/obs_dump.pt`.
- **참고 지표** (판정에 쓰지 않음): 1.5 cm 성공률, xy 거리 중앙값, 영역별 3 cm / 1.5 cm 성공률.
- 절차는 ANN과 같다: dev 100개로 선택 (`tools/select_ckpt.py`, v1.2 규칙 고정), 공식 100개는 선택된 체크포인트 하나에만 쓴다.
  SNN seed 수가 3개보다 적으면 함께 적는다.
- **결과 (2026-12-14)**: 작은 backbone-only SNN C0~C2 (seed 3개) 3 cm 95.7%, 66.8 mJ/에피소드 → 통과. 8.4절.

### 13.2 영역별 성공률의 정의 (SNN도 같은 방식으로 보고)
- 시드마다 파지 yaw = `sim.ik.grasp_yaw(큐브 yaw, yaw_ref)`를 구한다. 스크립트 전문가와 같은 함수다.
  - 큐브 yaw + k·90° 중 기준 yaw에 가장 가까운 값이다. 기준 yaw는 `configs/task.yaml` `ik.yaw_ref_deg` = -60°다.
- 이 파지 yaw와 기준 yaw의 차이(0~45°)가 `configs/eval.yaml` `hard_region_deg` (35°) 이상이면 **hard**, 아니면 **easy**다.
  - hard는 손목 재배치(j5/j7이 반대로 크게 도는 것)가 큰 영역이고, 큐브 yaw로는 대략 -25° ~ -7°다.
  - 공식 시드 100개 중 hard 28개, easy 72개다 (`tests/test_policy.py::test_grasp_yaw_region`).
- `eval.py`가 계산한다 (정책 입력에는 쓰지 않는다).
  - 에피소드마다 `grasp_yaw_offset_deg`와 `region`을 적는다.
  - summary에 `region_hard`, `region_easy` ({episodes, success_rate, success_rate_ref_1p5cm})를 적는다.
  - SNN도 `eval.py`로 평가하면 자동으로 나온다.
- `tools/summarize_runs.py`는 region이 없는 v1.1 이전 results.json도 시드에서 다시 계산한다.
- 관찰:
  - 본 ANN 3 seed의 3 cm는 hard 91.7% / easy 99.1%, 1.5 cm는 hard 73.8% / easy 96.8%다.
  - 작은 ANN 3 seed의 3 cm는 hard 86.9% / easy 99.5%, 1.5 cm는 hard 73.8% / easy 96.3%다.
  - 실패와 정밀도 손실이 hard 영역에 몰린다. 데이터가 적은 50/100 ep에서는 영역 차이가 사라진다 (전반적으로 낮음).

재현 명령 (uv 기준, `uv run` 생략. 데이터는 3절의 압축 파일을 쓴다)
```bash
# 데이터 (참고: 재수집 대신 압축 파일 사용을 권장, 3절)
MUJOCO_GL=egl python -m data.collect --num 220 --workers 8
python -m data.validate data/episodes

# 학습: act.yaml / act_small.yaml 그대로 + CLI로 100k step, 10k마다 체크포인트 (실행당 RTX 5090 단독 약 30분)
for s in 0 1 2; do
  python train.py --config configs/act.yaml       --num-episodes 200 --steps 100000 --ckpt-every 10000 --seed $s --out runs/act_n200_s$s
  python train.py --config configs/act_small.yaml --num-episodes 200 --steps 100000 --ckpt-every 10000 --seed $s --out runs/act_small_n200_s$s
done
python train.py --config configs/act.yaml --num-episodes 50  --steps 100000 --ckpt-every 10000 --seed 0 --out runs/act_n50_s0
python train.py --config configs/act.yaml --num-episodes 100 --steps 100000 --ckpt-every 10000 --seed 0 --out runs/act_n100_s0

# 체크포인트 선택 (dev 100개, v1.2 규칙) -> runs/<실행>/ckpt_selection.{json,png}, selected.pt
python tools/select_ckpt.py runs/act_n200_s0 --jobs 8

# 공식 평가 (선택된 step 파일을 직접 지정. 대표 실행 두 개만 --dump-obs 200)
python eval.py --policy act --ckpt runs/act_n200_s0/step_090000.pt --out runs/act_n200_s0/eval_official \
    --save-success 3 --save-fail-per-type 1 --dump-obs 200
python eval.py --policy act --ckpt runs/act_small_n200_s0/step_080000.pt --out runs/act_small_n200_s0/eval_official \
    --save-success 3 --save-fail-per-type 1 --dump-obs 200

# 연산량, 요약 표
python tools/profile_modules.py --ckpt runs/act_small_n200_s0/step_080000.pt
python tools/summarize_runs.py --json out/phase5/summary_runs_v1.2.json
```
- 학습은 GPU 비결정성 때문에 같은 seed로 다시 돌려도 수치가 조금 다를 수 있다 (재현성은 확인하지 않았다).
- **평가도 비트 단위로 재현되지 않는다.** 같은 체크포인트, 같은 seed 100000을 다시 돌리면 188 → 187 step, 최종 xy 1.5 → 1.8 mm로 조금 달랐다
  (렌더링 ±1 픽셀과 GPU 연산 차이로 추정). 성공/실패가 경계에 있는 에피소드는 뒤집힐 수 있으므로 1~2%p 차이는 잡음으로 본다.

## 14. 인계 파일 (A → B, v1.2)
`dist/snn-act_act_baseline_v1.2.tar` 하나로 전달한다 (데이터 압축 파일은 3절, 따로).
v1.2에서 대표 체크포인트 두 개가 모두 바뀌었으므로(본 ANN 70k → 90k, 작은 ANN 30k → 80k) **v1.1 인계 파일(`snn-act_act_baseline_v1.1.tar`)을 대체한다.**
v1.1의 `obs_dump.pt`도 옛 체크포인트의 롤아웃이므로 쓰지 않는다.

| 파일 | 크기 | SHA-256 |
|---|---:|---|
| `snn-act_act_baseline_v1.2.tar` | 466,206,720 B (445 MiB) | `4b3b785cde7832b8b69e04537729161d27c3138d58a0f31b1fda7c195438d00d` |

tar 안 (`snn-act_act_baseline_v1.2/`, 각 파일의 체크섬은 안의 `SHA256SUMS`에도 있다)

| 파일 | 크기 (B) | SHA-256 | 내용 |
|---|---:|---|---|
| `ann/act_n200_s0_step090000.pt` | 206,466,706 | `e04864a85df695fe7804011aaba9a66baf1463af150e316f242f7a14c9b06215` | 본 ANN 대표 체크포인트 (D 512, 200 ep, seed 0, 90k) |
| `ann/obs_dump.pt` | 92,172,199 | `a69863cb71f36a0e3a00cc7e1f8ef2a08de3deda8673854479dd5584f51f442b` | 본 ANN 공식 평가의 predict_chunk 입력 200개 (공식 시드 100000~100020) |
| `ann/results_official.json` | 76,784 | `3626db2c2ca9df0f0874dae5b87069ef6b318ef8cf1f80c048b9433d8b554d27` | 본 ANN 공식 평가 (region 포함) |
| `ann/ckpt_selection.json` | 8,428 | `5c3cad032b785d938acf5b91bdc1b1dc585c7726836c340592b0429732fd400e` | step별 dev 100개 결과, 후보 여부, 선택 (v1.2 규칙) |
| `ann/ckpt_selection.png` | 74,456 | `da92e8d980ec323681826867e21ab2e33ef3260111d09d45e8e997908deb835e` | dev 성공률 (후보 범위 표시) / val l1_infer 곡선 |
| `ann/config.yaml` | 806 | `e7cb3403229e6bfd1aca9c6ab9c6c84c56e508204aeef0350c48d0111bf89c7d` | 학습 config |
| `small_ann/act_small_n200_s0_step080000.pt` | 75,045,010 | `dca77c2fc170b7e2b187fb590d17621e97e03616152ede0e2d0ede689d51fdd4` | 작은 ANN 대표 체크포인트 (D 256, ff 1024, seed 0, 80k) |
| `small_ann/obs_dump.pt` | 92,172,199 | `0265ea5a453ed809094b75a81c03b4edad8f5a3312b48fd130bc1a459d5d3e90` | 작은 ANN 공식 평가의 predict_chunk 입력 200개 (공식 시드 100000~100020) |
| `small_ann/results_official.json` | 76,549 | `d78fefae958115317fe912005e37397e2a22c5b87ee9b8b869f9cdec974d4ed6` | 작은 ANN 공식 평가 (region 포함) |
| `small_ann/ckpt_selection.json` | 8,431 | `6a7dfc3161bdd3cd6bd19f8beae6870928d6089ad93605adc6a50314d758f646` | step별 dev 100개 결과, 후보 여부, 선택 (v1.2 규칙) |
| `small_ann/ckpt_selection.png` | 77,246 | `ca82ff61294a6224362f688d22f9a2c02519c29979828edcfbcca339b654cb3f` | dev 성공률 (후보 범위 표시) / val l1_infer 곡선 |
| `small_ann/config.yaml` | 812 | `7a3ac82c1f86fe9a17801fa8b4be7dd70e2f8d6e25fb70af61306733af9d44ae` | 학습 config |
| `summary_runs.json` | 13,074 | `3c260cf3cf2845c8a4dd7e19a5b2367c99fb0f0593f4bf77c3d7dc316971a7ab` | 13절 표의 원자료 (8개 실행, 그룹 평균) |
| `SHA256SUMS` | 1,188 | - | 위 파일들의 체크섬 |

- **에너지 비교 입력**: SNN과 비교 기준(작은 ANN)에 **같은 `small_ann/obs_dump.pt`**를 넣는다 (10절 규칙 2).
  - `ann/obs_dump.pt`는 본 ANN과 비교할 때 쓴다.
  - 두 dump는 정책이 다르게 움직여서 같은 시드라도 프레임이 다르다.

```bash
sha256sum -c snn-act_act_baseline_v1.2.tar.sha256
tar -xf snn-act_act_baseline_v1.2.tar                       # -> snn-act_act_baseline_v1.2/
(cd snn-act_act_baseline_v1.2 && sha256sum -c SHA256SUMS)
uv run python eval.py --policy act --ckpt snn-act_act_baseline_v1.2/small_ann/act_small_n200_s0_step080000.pt --seeds 100000   # 동작 확인
```
- (A용) 만드는 명령: `tar --sort=name --owner=0 --group=0 --numeric-owner --mtime='2026-12-11 00:00:00Z' -cf dist/snn-act_act_baseline_v1.2.tar -C dist snn-act_act_baseline_v1.2`
- 2026-12-11 확인:
  - 다른 폴더에 풀어 `sha256sum -c` 13개 전부 OK, 경고 없음.
  - 두 체크포인트를 `load_policy`로 불러 step 90000 (D 512) / 80000 (D 256), `interface_version` 0.1을 확인했다.
  - 각 `obs_dump.pt` (200, 8) / (200, 2, 3, 240, 320)에서 16개를 `predict_chunk`에 넣어 (16, 40, 8) 출력을 확인했다.
- 체크포인트는 `interface_version` 0.1이다.
