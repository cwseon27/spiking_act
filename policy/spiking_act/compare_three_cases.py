"""Recreate the three-case report and figure from published numeric snapshots.

uv run python -m policy.spiking_act.compare_three_cases
uv run python -m policy.spiking_act.compare_three_cases --out /tmp/three_case_replot

No model checkpoints, episode HDF5s, GPU or simulation are required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = Path("policy/spiking_act/results")
DATASETS = (
    ("encoder_only", "Encoder-only", BASE / "1210_jay_100k/encoder", "runs/b_t4_100k/encoder", "30k resume + 70k"),
    ("encoder_backbone", "Encoder+backbone", BASE / "1210_jay_100k/encoder_backbone", "runs/b_t4_100k/encoder_backbone", "30k resume + 70k"),
    ("backbone_only", "Backbone-only", BASE / "1210_jay_backbone_only_100k/backbone_only", "runs/b_t4_backbone_only_100k/backbone_only", "independent 100k after 10k overfit gate"),
)
COLORS = {"encoder_only": "#2463AD", "encoder_backbone": "#D87919", "backbone_only": "#2C8C67"}
DEFAULT_OUT = REPO / BASE / "1210_jay_three_case_100k"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def collect(datasets=DATASETS):
    result = dict(training_budget=100000, training_seed=0, T=4, train_episodes=200, val_episodes=20,
                  official_episodes_per_model=100, exec_horizon=20, temporal_ensembling=False,
                  models=[], energy_interpretation="45 nm / 32-bit arithmetic estimate, not measured GPU power")
    hashes, costs = set(), set()
    inputs = []
    for key, label, folder, original_folder, initialization in datasets:
        paths = {n: str(folder / file) for n, file in (
            ("metrics", "metrics.jsonl"), ("config", "config.yaml"), ("selection", "selection.json"),
            ("official", "eval_official/results.json"), ("energy", "energy.json"))}
        read = lambda name: json.loads((REPO / paths[name]).read_text())
        selection, evaluation, energy = read("selection"), read("official"), read("energy")
        if evaluation["seeds"] != list(range(100000, 100100)) or evaluation["seed_set"] != "official":
            raise ValueError(f"{key}: official seed set differs")
        if evaluation["eval"]["exec_horizon"] != 20 or evaluation["eval"]["temporal_ensembling"]:
            raise ValueError(f"{key}: execution settings differ")
        if evaluation["config"]["seed"] != 0 or evaluation["config"]["data"]["num_episodes"] != 200:
            raise ValueError(f"{key}: training seed or dataset size differs")
        episodes = evaluation["episodes"]
        if len(episodes) != 100 or sum(e["success"] for e in episodes) != evaluation["summary"]["num_success"]:
            raise ValueError(f"{key}: episode counts do not match the summary")
        if not (selection["selected_step"] == evaluation["ckpt_step"] == energy["ckpt_step"]):
            raise ValueError(f"{key}: checkpoint steps differ")
        if selection["selected_sha256"] != energy["ckpt_sha256"]:
            raise ValueError(f"{key}: checkpoint hashes differ")
        if energy["samples"] != 64:
            raise ValueError(f"{key}: expected 64 common observations")
        if abs(energy["energy_per_episode_mj"] - energy["total"]["energy_mj"] * evaluation["summary"]["num_forward_mean"]) > 1e-9:
            raise ValueError(f"{key}: episode energy conversion differs")
        hashes.add(energy["obs_sha256"])
        costs.add(tuple(sorted(energy["costs_pj"].items())))
        rows = [json.loads(s) for s in (REPO / paths["metrics"]).read_text().splitlines()]
        final_train = next(r for r in reversed(rows) if r["split"] == "train")
        final_val = next(r for r in reversed(rows) if r["split"] == "val")
        if final_train["step"] != 100000 or final_val["step"] != 100000:
            raise ValueError(f"{key}: 100k training is not complete")
        skipped = sum(r.get("optimizer_update_skipped", False) for r in rows if r["split"] == "amp")
        result["models"].append(dict(key=key, label=label, initialization=initialization,
            selected_step=selection["selected_step"], selected_sha256=selection["selected_sha256"],
            official=evaluation["summary"], final_train=final_train, final_validation=final_val,
            optimizer_updates=100000-skipped, energy_per_forward_mj=energy["total"]["energy_mj"],
            energy_per_episode_mj=energy["energy_per_episode_mj"], energy_modules=energy["modules"], sources=paths))
        for name, path in paths.items():
            original_file = "eval_official/results.json" if name == "official" else Path(path).name
            inputs.append(dict(repository_path=path, original_local_path=f"{original_folder}/{original_file}",
                               published_sha256=sha256(REPO / path)))
    if len(hashes) != 1 or len(costs) != 1:
        raise ValueError("All models must use identical observation hashes and energy costs")
    result.update(common_obs_sha256=next(iter(hashes)), common_observations=64,
                  costs_pj=dict(next(iter(costs))),
                  common_obs_local_path="runs/b_t4/encoder/eval_official/obs_dump.pt")
    return result, inputs


def plot(comparison, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    for item in comparison["models"]:
        key, label = item["key"], item["label"]
        rows = [json.loads(s) for s in (REPO / item["sources"]["metrics"]).read_text().splitlines()]
        for split, metric, style in (("train", "l1", "-"), ("val", "l1_infer", "--")):
            points = [r for r in rows if r["split"] == split]
            axes[0].plot([r["step"] for r in points], [r[metric] for r in points], style,
                         color=COLORS[key], lw=1.4, label=f"{label} {split}")
        x, y = item["energy_per_episode_mj"], item["official"]["success_rate"] * 100
        axes[1].scatter(x, y, s=85, color=COLORS[key], zorder=3)
        offset = (-10, -14) if key == "encoder_only" else (10, 8)
        axes[1].annotate(f"{label}\n{y:.0f}% / {x:.1f} mJ", (x, y), xytext=offset,
                         textcoords="offset points", ha="right" if key == "encoder_only" else "left",
                         va="top" if key == "encoder_only" else "bottom", color=COLORS[key], fontsize=10)
    axes[0].set(title="T=4, 100k training budget", xlabel="Training iteration", ylabel="Normalized L1", xlim=(0, 100000))
    axes[0].legend(fontsize=8, loc="upper right")
    axes[1].set(title="Official evaluation: same 100 seeds", xlabel="Estimated arithmetic energy / episode (mJ)",
                ylabel="Success at 3 cm (%)", xlim=(90, 380), ylim=(0, 108))
    for ax in axes:
        ax.grid(alpha=.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def generate(out=DEFAULT_OUT):
    data, inputs = collect()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    plot(data, out / "comparison.png")
    lines = ["# T=4 / 100k 세 케이스 비교", "",
        "세 모델 모두 train 200 / val 20, seed 0, 총 100k iteration의 학습 예산을 완료했다.",
        "Encoder-only와 Encoder+backbone은 30k에서 optimizer·AMP scaler·RNG·sampler를 복원해 70k를 추가했다.",
        "Backbone-only는 10k 단일 에피소드 과적합 검증(seed 0 성공) 후 별도로 초기화해 100k를 학습했다.",
        "10k 과적합 가중치는 본 학습에 넘기지 않았다. 모든 backbone은 ImageNet 초기화를 사용했다.", "",
        "Dev 20개 시드로 선택한 모델을 같은 공식 100개 시드로 평가했다. 선택 step은 학습 예산과 다를 수 있다.",
        "공식 성공은 xy 3 cm 외에 큐브 높이, 그리퍼 열림, 접촉 없음, 10 step 유지 조건을 모두 만족한다.",
        "1.5 cm 참고 성공은 공식 성공 중 종료 xy 거리가 1.5 cm 이내인 경우다.",
        "Decoder/head/CVAE는 ANN이며, SNN 모듈의 시간 평균 실수 출력을 다음 모듈에 전달하는 hybrid 구조다.", "",
        "## 선택 모델의 평가·에너지", "",
        "| 모델 | 선택 step | 성공률 3 cm | 참고 1.5 cm | xy 중앙값 (mm) | mJ/forward | mJ/episode |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for m in data["models"]:
        s = m["official"]
        lines.append(f"| {m['label']} | {m['selected_step']} | {s['success_rate']:.0%} | {s['success_rate_ref_1p5cm']:.0%} | "
                     f"{s['final_xy_dist_median']*1000:.2f} | {m['energy_per_forward_mj']:.3f} | {m['energy_per_episode_mj']:.3f} |")
    lines += ["", "Backbone-only는 이번 조건에서 성공률과 추정 에너지 모두 다른 두 구성 사이에 위치했다.",
        "이는 학습 seed 1개의 결과이며, readout 방식이나 특정 모듈이 성능 차이를 일으켰다는 인과 검증은 아니다.", "",
        "![학습 곡선 및 성공률·추정 에너지](comparison.png)", "", "## 마지막 100k 모델의 loss", "",
        "위 선택 모델과 구분한다. 총 loss는 L1 + 10 KL이다.", "",
        "| 모델 | Train 총 loss | Train L1 | Val 총 loss | Val 추론 L1 | 실제 optimizer update |",
        "|---|---:|---:|---:|---:|---:|"]
    for m in data["models"]:
        t, v = m["final_train"], m["final_validation"]
        lines.append(f"| {m['label']} | {t['loss']:.6f} | {t['l1']:.6f} | {v['loss']:.6f} | {v['l1_infer']:.6f} | {m['optimizer_updates']:,} |")
    lines += ["", "## 에너지와 경계 처리", "",
        "모든 행은 같은 실제 관측 64개를 사용했다. 에피소드 에너지는 평균 mJ/forward × 공식 평가 평균 forward 수다.",
        f"공통 관측 SHA-256: `{data['common_obs_sha256']}`.",
        "45 nm/32-bit MAC=4.6 pJ, AC=0.9 pJ의 이론 산술 추정이며 GPU 전력 실측이 아니다.",
        "정규화·softmax·bias·뉴런 갱신·원소 덧셈·메모리 접근·전처리·CVAE는 집계에서 제외했다.",
        "학습된 ANN baseline의 성공률과는 비교하지 않았다.", "",
        "Backbone readout은 mean_t(input_proj(spikes_t)), SNN encoder readout은 mean_t(hidden_t)다.",
        "Backbone-only의 ANN encoder는 시간축이 제거된 실수 (B,N,D) 토큰을 받는다.", "",
        "## 그래프·표의 소스", "",
        "그래프 생성 코드는 `policy/spiking_act/compare_three_cases.py`다.",
        "학습 곡선은 metrics.jsonl의 step / train l1 / val l1_infer를 사용한다.",
        "산점도는 공식 평가 summary.success_rate와 energy.json의 energy_per_episode_mj를 사용한다.", ""]
    for m in data["models"]:
        links = [f"[{name}]({os.path.relpath(REPO / p, out)})" for name, p in m["sources"].items()]
        lines.append(f"- {m['label']}: " + ", ".join(links))
    lines += ["", "[정량 비교 JSON](comparison.json), [원본 경로·체크섬](sources.json).", "",
        "재생성: `uv run python -m policy.spiking_act.compare_three_cases`.",
        "모델 checkpoint, HDF5, 관측 이미지 dump, 영상은 로컬 runs/에 보존하고 git에 포함하지 않는다."]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    provenance = dict(kind="Derived comparison from the published snapshots of three completed experiments",
        generator="policy/spiking_act/compare_three_cases.py", generator_sha256=sha256(__file__),
        command="uv run python -m policy.spiking_act.compare_three_cases", inputs=inputs,
        figure="comparison.png", figure_sha256=sha256(out / "comparison.png"),
        common_obs_local_path=data["common_obs_local_path"], common_obs_sha256=data["common_obs_sha256"])
    (out / "sources.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    print(generate(args.out))


if __name__ == "__main__":
    main()
