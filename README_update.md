# 담당 B 학습 결과 업데이트 — `1210_jay`

## 다른 PC에서 학습·추론 시작하기

아래는 **Linux + NVIDIA GPU, Python 3.11** 기준이다. 모든 명령은 별도 표시가 없으면 저장소 루트에서 실행한다.
이 PC의 검증 환경은 Python 3.11.18, PyTorch 2.15.0+cu132, torchvision 0.29.2, MuJoCo 4.1.0,
SpikingJelly 2.1.0, NVIDIA driver 595.99.02였다. Windows/macOS의 전체 학습·렌더링 절차는 미검증이다.

**Git에는 코드·설정·정규화 통계·결과 수치만 있다. HDF5 데이터와 학습된 `.pt` 모델은 기존 PC에서 별도로 전달받아야 한다.**

| 작업 | 별도로 필요한 파일 |
|---|---|
| 공개된 결과 그래프 재생성 | 없음 |
| 새 모델 학습 | `snn-act_episodes_v0.1.tar` + `.sha256` |
| 학습된 모델로 MuJoCo 추론 | 해당 `selected.pt` |
| 데이터셋 초기 상태를 복원하는 데모 | `selected.pt` + HDF5 데이터 |
| 중단된 학습 이어서 실행 | HDF5 + `last.pt`(optimizer/RNG 포함), 기존 설정·로그 |
| 기존 세 모델과 동일 입력으로 에너지 비교 | `selected.pt` + 공통 `obs_dump.pt` + 해당 모델의 평가 결과 |

### 1. 저장소·Python 환경 설치

Git, NVIDIA 드라이버, [uv](https://docs.astral.sh/uv/getting-started/installation/)를 먼저 설치한다.
첫 설치와 새 학습의 ImageNet 가중치 다운로드에는 인터넷이 필요하다.

```bash
git clone --branch 1210_jay --recurse-submodules https://github.com/cwseon27/spiking_act.git
cd spiking_act
git submodule update --init --recursive
uv python install 3.11
uv sync --frozen --extra snn --python 3.11
```

이미 clone한 PC라면 `1210_jay`로 전환하고 `git pull --ff-only`, `git submodule update --init --recursive`를 수행한다.
Python 3.11을 명시하는 이유는 `uv.lock`이 Python 버전에 따라 다른 MuJoCo/SpikingJelly/PyTorch 버전을 선택하기 때문이다.
`--frozen`은 기존 lock을 사용한다. 상세 동작은 [uv 공식 문서](https://docs.astral.sh/uv/concepts/projects/sync/)를 참조한다.
Conda 방식은 [HANDOFF.md 설치 절](HANDOFF.md#2-설치)에 있다. Conda에서는 아래 `uv run ... python` 대신 활성화한 환경의 `python`을 사용한다.

```bash
nvidia-smi
uv run --frozen --extra snn python - <<'PY'
import sys, torch, mujoco
from importlib.metadata import version
print('Python:', sys.version.split()[0])
print('PyTorch:', torch.__version__, 'CUDA runtime:', torch.version.cuda)
print('MuJoCo:', mujoco.__version__, 'SpikingJelly:', version('spikingjelly'))
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
PY
```

GPU 학습은 `CUDA available: True`를 확인한 뒤 시작한다. 다른 GPU/드라이버에서 빌드가 맞지 않으면
[PyTorch 공식 설치 안내](https://pytorch.org/get-started/locally/)로 해당 환경의 지원 구성을 확인한다.
별도 PyTorch 빌드를 수동 설치한 환경에서는 `uv sync`가 lock 버전으로 다시 동기화한다는 점을 고려해 환경을 분리한다.

### 2. 렌더링·캐시·SNN 실행 환경

새 터미널에서도 아래 환경 변수를 설정한다. `runs/toolchain/zig-cc`는 이 PC에서 별도로 준비한 도구이며 Git에 없으므로 다른 PC에서 그 경로를 그대로 지정하지 않는다.

```bash
mkdir -p runs/torch_cache runs/matplotlib_cache
export MUJOCO_GL=egl
export TORCH_HOME="$PWD/runs/torch_cache"
export MPLCONFIGDIR="$PWD/runs/matplotlib_cache"
# C 컴파일러를 별도로 구성하지 않은 PC의 시작용 경로 (SpikingJelly 2.1)
export SJ_LIF_CUDA_IMPLEMENTATION=torch
```

`torch`는 LIF의 PyTorch 구현을 선택한다. 컴파일러·Triton 구성이 완료된 PC에서는 `auto`를 사용할 수 있다.
환경 변수는 Python 프로세스를 시작하기 전에 설정한다. 이 실행 경로에 따라 속도와 수치가 달라질 수 있다.

학습 전에 MuJoCo 카메라부터 확인한다. 이 검사는 HDF5나 학습된 checkpoint 없이 실행된다.

```bash
uv run --frozen --extra snn python - <<'PY'
from sim.env import PickPlaceEnv
import imageio.v3 as iio
env = PickPlaceEnv(render=True)
try:
    obs = env.reset(200000)
    print('state:', obs['state'].shape)
    print('cameras:', {k: v.shape for k, v in obs['images'].items()})
    iio.imwrite('runs/smoke_reset_third.png', obs['images']['third'])
finally:
    env.close()
PY
```

출력은 state `(8,)`, 두 카메라 각각 `(240,320,3)`이다. `runs/smoke_reset_third.png`에서 장면을 확인한다.
EGL 초기화가 실패하면 먼저 드라이버·OpenGL/EGL 렌더링 환경을 해결한다. `--device cpu`는 정책의 계산 장치만 바꾸며 렌더링 환경까지 대체하지 않는다.

### 3. 새 학습용 데이터 준비

기존 PC에서 `snn-act_episodes_v0.1.tar`와 `snn-act_episodes_v0.1.tar.sha256`를 전달받아 새 PC의 저장소 루트에 놓는다.
원본 archive SHA-256은 `8ab1a93bed72e1a68446b2fc2f0477a16cf97cb710ec424dc527a6fd0fccf0a6`이다.

```bash
sha256sum -c snn-act_episodes_v0.1.tar.sha256
tar -xf snn-act_episodes_v0.1.tar -C data
uv run --frozen --extra snn python -m data.validate data/episodes
```

`data/episodes/episode_000000.hdf5`~`episode_000219.hdf5`가 있어야 한다.
`data/splits.json`(train 200 / val 20)과 `data/dataset_stats.json`은 Git의 기존 파일을 사용한다.

### 4. 기존 학습 모델을 다른 PC로 옮기기

| 모델 | 옮겨야 할 원본 checkpoint | 선택 step |
|---|---|---:|
| Encoder-only | `runs/b_t4_100k/encoder/selected.pt` | 80k |
| Encoder+backbone | `runs/b_t4_100k/encoder_backbone/selected.pt` | 100k |
| Backbone-only | `runs/b_t4_backbone_only_100k/backbone_only/selected.pt` | 90k |

기존 PC에서 아래처럼 묶을 수 있다. 공통 에너지 비교에 사용할 관측 dump도 함께 포함한다.

```bash
# 기존 학습 PC의 저장소 루트에서 실행
tar -cf runs/spiking_act_inference_100k.tar \
  runs/b_t4_100k/encoder/selected.pt \
  runs/b_t4_100k/encoder_backbone/selected.pt \
  runs/b_t4_backbone_only_100k/backbone_only/selected.pt \
  runs/b_t4/encoder/eval_official/obs_dump.pt
(cd runs && sha256sum spiking_act_inference_100k.tar > spiking_act_inference_100k.tar.sha256)
```

생성된 archive와 `.sha256`을 새 PC의 저장소 루트로 전달한 뒤 실행한다.

```bash
sha256sum -c spiking_act_inference_100k.tar.sha256
tar -xf spiking_act_inference_100k.tar
```

이 묶음에는 **추론용 selected 모델**이 들어 있다. 학습 재개용 `last.pt`나 HDF5 데이터는 별도로 전달한다.
모델 파일이 없는 상태에서 Git clone만으로 기존 학습 모델의 추론을 실행할 수는 없다.

### 5. 학습된 모델로 실제 MuJoCo 추론 시작

세 케이스 모두 정책 이름은 `--policy spiking_act`다. 사용할 모듈과 가중치는 checkpoint의 config로 결정된다.
아래는 전달받은 Backbone-only 모델을 **새 MuJoCo 초기 배치 1개(dev)**에서 실행하고 영상을 저장하는 명령이다.

```bash
uv run --frozen --extra snn python eval.py --policy spiking_act \
  --ckpt runs/b_t4_backbone_only_100k/backbone_only/selected.pt \
  --seed-set dev --episodes 1 --save-video 1 \
  --out runs/new_pc_smoke/backbone_only --device cuda
```

`runs/new_pc_smoke/backbone_only/results.json`과 `video_seed200000_*.mp4`가 생성된다.
다른 두 모델은 위 표의 `--ckpt` 경로와 새 `--out` 경로로 바꾼다. CPU 정책 추론은 `--device cpu`를 사용한다.
이 MuJoCo 평가는 HDF5에서 이미지를 읽는 방식이 아니라 매 step 카메라를 렌더링하므로 HDF5 데이터가 필요하지 않다.

공식 100개 시드 평가와 실제 관측 64개 저장:

```bash
uv run --frozen --extra snn python eval.py --policy spiking_act \
  --ckpt runs/b_t4_backbone_only_100k/backbone_only/selected.pt \
  --seed-set official --episodes 100 --save-video 3 --dump-obs 64 \
  --out runs/new_pc_eval/backbone_only --device cuda
```

평가 시드는 `100000~100099`다. 다른 모델도 같은 시드와 실행 설정으로 평가한다.
HDF5 초기 상태 복원 데모는 데이터와 checkpoint를 모두 준비한 뒤 실행한다.
현재 `dataset_rollout.py`의 지원 케이스는 `encoder` / `encoder_backbone`이며, Backbone-only 추론은 위 공용 `eval.py`를 사용한다.

```bash
uv run --frozen --extra snn python -m policy.spiking_act.dataset_rollout \
  --checkpoint-root runs/b_t4_100k --cases encoder encoder_backbone \
  --episodes 200 201 202 --out runs/new_pc_dataset_demo --device cuda
```

### 6. 새 모델 학습 시작 (10k 검증 → 별도 초기화 100k)

계획 확인만 하는 명령:

```bash
uv run --frozen --extra snn python -m policy.spiking_act.three_case \
  --dry-run --out runs/new_pc_three_case_100k
```

세 케이스 전체를 실제 시작하려면 아래 명령을 사용한다. 출력 폴더는 실행기가 생성하므로 미리 만들지 않는다.

```bash
uv run --frozen --extra snn python -m policy.spiking_act.three_case \
  --execute --out runs/new_pc_three_case_100k --device cuda
```

한 케이스만 시작하는 예:

```bash
uv run --frozen --extra snn python -m policy.spiking_act.three_case \
  --execute --cases backbone_only --out runs/new_pc_backbone_only_100k --device cuda
```

`--cases`에는 `encoder_only`, `encoder_backbone`, `backbone_only`를 지정할 수 있다.
10k 단일 에피소드 검증이 실패하면 본 학습 전에 중단한다. 통과하면 100k 본학습, dev 선택,
공식 평가, 에너지 계산, 보고서 생성이 이어진다. 새 학습의 결과 폴더 안에 `status.json`, 단계별 `.log`,
케이스별 `metrics.jsonl`·checkpoint·평가 영상·`energy.json`, 최종 `RESULTS.md`가 생성된다.
세 케이스 일괄 실행은 서로 같은 관측 dump를 사용한다. 기존 보고된 에너지와 직접 비교하려면
전달받은 기존 공통 입력을 `--common-obs runs/b_t4/encoder/eval_official/obs_dump.pt`로 지정한다.

긴 작업을 터미널과 독립적으로 실행하려면 같은 환경 변수를 설정한 뒤 `nohup`을 사용할 수 있다.
아래 명령은 별도의 새 출력 폴더에서 Backbone-only 실험을 시작한다. 상위 `runs/`만 미리 만든다.

```bash
mkdir -p runs
nohup uv run --frozen --extra snn python -u -m policy.spiking_act.three_case \
  --execute --cases backbone_only --out runs/new_pc_backbone_only_bg --device cuda \
  > runs/new_pc_backbone_only_bg.launch.log 2>&1 < /dev/null &
```

진행 단계는 `runs/new_pc_backbone_only_bg/status.json`, 학습 수치는
`overfit_backbone_only/metrics.jsonl`과 `backbone_only/metrics.jsonl`에서 확인한다.

### 7. 중단된 학습 재개

**같은 새 PC의 같은 경로**에서 중단된 스위트를 이어갈 때는 처음과 같은 옵션에 `--resume`을 추가한다.

```bash
uv run --frozen --extra snn python -m policy.spiking_act.three_case \
  --execute --resume --cases backbone_only --out runs/new_pc_backbone_only_100k --device cuda
```

**다른 PC에서 중단한 모델을 옮겨 이어 학습**할 때는 이전 실행의 `last.pt`, `config.yaml`, `metrics.jsonl`과
존재하는 경우 `best.pt`를 새 출력 폴더(예: `runs/transferred_backbone_only/`)에 복사하고 개별 학습기를 사용한다.
아래는 100k에 미달한 checkpoint를 전달받은 경우다. seed·모델·데이터·배치·precision·학습률은 원본과 같아야 한다.

```bash
uv run --frozen --extra snn python -m policy.spiking_act.train \
  --config policy/spiking_act/configs/three_case_100k/backbone_only.yaml \
  --out runs/transferred_backbone_only --steps 100000 \
  --micro-batch-size 2 --workers 2 --precision fp16 --device cuda --resume
```

이미 100k까지 끝난 `last.pt`라면 목표를 `--steps 150000`처럼 더 크게 설정해야 한다.
원래 PC의 스위트 manifest에는 절대 경로가 들어 있으므로, 이를 다른 PC로 복사하고
스위트 `--resume`만 실행하는 방식은 지원하지 않는다. 위 개별 학습기를 이용한다.

### 8. 공통 입력으로 에너지 계산·결과 그래프 재생성

새 PC에서 해당 checkpoint를 평가한 결과와 전달받은 기존 공통 입력으로 계산하는 예:

```bash
uv run --frozen --extra snn python -m energy \
  --ckpt runs/b_t4_backbone_only_100k/backbone_only/selected.pt \
  --obs runs/b_t4/encoder/eval_official/obs_dump.pt \
  --results runs/new_pc_eval/backbone_only/results.json \
  --out runs/new_pc_eval/backbone_only/energy_common.json --device cuda
```

세 모델의 에너지에는 **같은 `--obs` 파일**을 사용한다. 입력을 새로 생성하면 기존 보고서와 다른 관측 조건이 된다.
공개된 수치로 그래프만 재생성할 때는 데이터·checkpoint·GPU 없이 다음 명령을 사용한다.

```bash
uv run --frozen --extra snn python -m policy.spiking_act.compare_three_cases --out /tmp/new_pc_graphs
```

확인 범위: 현재 PC에서 쉘/Python 예시 문법, CLI 옵션, 10k→100k 실행 계획과
컴파일러 없는 LIF PyTorch CUDA 전후향 계산을 확인했다. 다른 PC의 전체 실행은 미검증이며,
CPU/GPU·드라이버·커널 구현 차이에 따른 bitwise 재현은 보장하지 않는다.

---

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
