# HANDOFF: Spiking ACT 작업 시작 안내 (`v0.1-interface`)

이 문서는 저장소를 처음 받는 팀원 B를 위한 것이다. 이 문서만 읽고 Spiking ACT 작업을 시작할 수 있게 썼다.
배경과 전체 계획은 `CLAUDE.md`(인터페이스 계약)와 `PLAN.md`(단계별 계획)에 있다.

**과제**: MuJoCo에서 ROBOTIS AI Worker(FFW-SG2)의 오른팔로 테이블 위 큐브(4 cm)를 집어 초록 목표 위에 놓는다.
- A는 ANN ACT를 학습한다.
- B는 ACT의 일부 모듈을 SNN으로 바꾼 Spiking ACT를 만든다.
- 두 정책을 **같은 평가(성공률)와 같은 에너지 추정기**로 비교한다.

**지금 상태 (v0.1-interface, 2026-12-09)**
- 있는 것: 데이터 220 에피소드, ACT 구현, `train.py`, `eval.py`, 모듈별 연산량 표, 과적합 테스트 통과.
- 없는 것: ACT 전체 학습과 평가 결과. 이것은 A가 Phase 4-2와 5에서 하고 `v1.0-act-baseline`으로 넘긴다.
- B는 ANN 결과를 기다리지 않고 지금 시작하면 된다.

---

## 1. 인터페이스 버전
`INTERFACE_VERSION = 0.1` (`configs/task.yaml`의 `interface_version`)
- 체크포인트에 이 값이 들어간다.
- 체크포인트를 불러올 때 현재 값과 다르면 오류가 난다.

| 버전 | 날짜 | 변경 |
|---|---|---|
| 0.1 | 2026-12-09 | CLAUDE.md의 계약 그대로 (obs/action/20 Hz/300 step/Policy API). Phase 3~4-1에서 batch 형식(원시값, 아래 4절)과 평가 방식(`configs/eval.yaml`)을 구체화했다. 계약 자체는 바뀌지 않았다 |
| 0.1 (버전 유지) | 2026-12-09 | **평가 시드 보강.** 공식 평가를 50개에서 **100개** (`configs/eval_seeds.json` `seeds` 100000~100099의 앞 100개, `official_episodes: 100`)로 늘렸다. 체크포인트 선택용 **dev 시드** 200000~200019 (`dev_seeds`, `eval.py --seed-set dev`)를 따로 두고, 공식 시드는 최종 보고에만 쓴다. 실행 방식(exec_horizon 20, ensembling 꺼짐)과 Policy API는 그대로라서 버전은 올리지 않았다. 이전 공식 50개는 새 100개의 앞부분이다 |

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

## 8. Spiking ACT 작업 시작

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
   - 체크포인트 선택과 설정 결정은 **dev 시드** (`--seed-set dev`, 200000~200019)로만 한다.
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
python eval.py --policy act --ckpt runs/act/step_010000.pt --seed-set dev                          # dev 20 에피소드 (체크포인트 선택)
python eval.py --policy act --config configs/act.yaml --episodes 2     # 체크포인트 없이 (학습 안 된 정책)
python eval.py --policy act --ckpt ... --seeds 0,1                     # 지정 시드 (비공식, results.json에 official_seeds false)
```
- 시드: `configs/eval_seeds.json`. 수집 시드(0~99999)와 겹치지 않는다.
  - `--seed-set official` (기본): `seeds` (100000~100099)의 앞에서 `--episodes`개, 기본 100개 (`configs/eval.yaml` `official_episodes`). **최종 보고 전용.**
  - `--seed-set dev`: `dev_seeds` (200000~200019) 20개. 체크포인트 선택용. 출력 폴더 기본값에 `_dev`가 붙는다.
  - `results.json`의 `seed_set`(`official` / `dev` / `custom`)과 `official_seeds`로 구분한다.
- 실행 방식: `configs/eval.yaml` (`exec_horizon` 20, temporal ensembling 꺼짐). ANN/SNN 공통이다.
- 출력 (`--out`, 기본 `<ckpt 폴더>/eval_<ckpt 이름>/`)

| 파일 | 내용 |
|---|---|
| `results.json` | 아래 항목 |
| `video_seed<seed>_<success\|fail>.mp4` | `--save-video N`: 앞의 N개 에피소드. wrist \| third, 20 fps |
| `obs_dump.pt` | `--dump-obs N`: `predict_chunk`에 실제로 들어간 obs batch 앞에서 N개 (에피소드 순서) |

- `results.json`
  - `summary`:
    - `success_rate`: 3 cm 기준. 공식 성공률이고 env 성공 판정과 같다
    - `success_rate_ref_1p5cm`: 공식 성공이면서 종료 시점 큐브-목표 xy 거리 ≤ 1.5 cm
    - `num_forward_mean`, `num_forward_total`, `steps_mean`, `final_xy_dist_mean/median`, `forward_ms_mean`
  - `episodes[]`: `seed`, `success`, `success_ref`, `steps`, `num_forward`, `final_xy_dist` (m), `forward_ms_mean`
  - 설정 전체: `eval`, `config`, `interface_version`, `ckpt`, `ckpt_step`
- `obs_dump.pt` 형식: `{"qpos": (N, 8) float32, "images": (N, 2, 3, 240, 320) uint8, "seed": (N,), "step": (N,), "policy", "ckpt", "interface_version", "note"}`.
  - `obs_to_batch` 형식 그대로다. 그래서 `policy.predict_chunk({"qpos": d["qpos"][i:j], "images": d["images"][i:j]})`로 바로 넣을 수 있다.
- 학습 안 된 정책 2 에피소드 확인 (2026-12-09): 두 에피소드 모두 300 step 실패, forward 15회. results.json, 동영상 2개, obs_dump.pt(20개)가 저장됐다.

## 10. 에너지 비교 규칙
1. **같은 추정기**로 ANN과 SNN을 잰다. 연산당 비용(예: MAC, AC의 pJ)과 공정 가정을 양쪽에 똑같이 쓴다.
   - 원소 연산(정규화, softmax, 활성화)을 셀지도 양쪽에 똑같이 정한다.
   - `tools/profile_modules.py`는 conv/linear/matmul만 센다.
2. **입력은 `eval.py --dump-obs`로 뽑은 실제 관측**을 쓴다.
   - ANN과 SNN에 **같은 `obs_dump.pt` 파일**을 넣는다 (예: ANN 최종 체크포인트 평가에서 뽑은 것).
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
| `configs/act.yaml` | ANN ACT 설정 | A |
| `tools/profile_modules.py` | 모듈별 파라미터/MAC/활성화 수 | A |
| `tests/` | `pytest -q` | 각자 |
