"""Recreate the published figure from the small, versioned result snapshots.

uv run python policy/spiking_act/plot_results.py

No checkpoint, episode HDF5 or observation image dump is required for the graph.
Use --failure-video LOCAL_MP4 [LOCAL_MP4 ...] to recreate failure contact sheets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = ("encoder", "encoder_backbone")
LABELS = {"encoder": "Encoder SNN", "encoder_backbone": "Encoder + backbone SNN"}
COLORS = {"encoder": "#2463AD", "encoder_backbone": "#D87919"}


def plot(data_dir: Path, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))
    hashes = set()
    for case in CASES:
        folder = data_dir / case
        rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        evaluation = json.loads((folder / "official_results.json").read_text())
        energy = json.loads((folder / "energy.json").read_text())
        hashes.add(energy["obs_sha256"])
        for split, key, style in (("train", "l1", "-"), ("val", "l1_infer", "--")):
            points = [row for row in rows if row["split"] == split]
            axes[0].plot([row["step"] for row in points], [row[key] for row in points], style,
                         color=COLORS[case], lw=1.5,
                         label=LABELS[case] + (" train" if split == "train" else " val"))
        summary = evaluation["summary"]
        x, y = energy["energy_per_episode_mj"], summary["success_rate"] * 100
        axes[1].scatter(x, y, s=85, color=COLORS[case], zorder=3)
        offset = (-10, -15) if case == "encoder" else (10, 10)
        axes[1].annotate(f"{LABELS[case]}\n{y:.0f}% / {x:.1f} mJ", xy=(x, y), xytext=offset,
                         textcoords="offset points", ha="right" if case == "encoder" else "left",
                         va="top" if case == "encoder" else "bottom", fontsize=10, color=COLORS[case])
    if len(hashes) != 1:
        raise ValueError("Compared models must use the same observation dump")
    axes[0].set(title="Learning on 200 episodes", xlabel="Training iterations", ylabel="Normalized L1",
                xlim=(0, 30000))
    axes[0].legend(fontsize=8.5, loc="upper right", framealpha=0.95)
    axes[1].set(title="Official evaluation (100 seeds)",
                xlabel="Estimated arithmetic energy / episode (mJ)", ylabel="Success at 3 cm (%)",
                xlim=(90, 380), ylim=(0, 105))
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def failure_sheet(video: Path, out_dir: Path) -> None:
    import imageio.v2 as iio
    import numpy as np

    reader = iio.get_reader(video)
    try:
        n = reader.count_frames()
        indices = [0, min(60, n - 1), min(100, n - 1), min(140, n - 1), min(200, n - 1), n - 1]
        frames = [reader.get_data(index) for index in indices]
    finally:
        reader.close()
    grid = np.concatenate([np.concatenate(frames[:3], axis=1), np.concatenate(frames[3:], axis=1)], axis=0)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = video.stem.removeprefix("video_").removesuffix("_fail")
    iio.imwrite(out_dir / f"failure_{name}_frames.png", grid)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=HERE / "results" / "1210_jay")
    ap.add_argument("--out", type=Path, default=HERE / "assets" / "results_t4_seed0.png")
    ap.add_argument("--failure-video", nargs="*", type=Path, default=[])
    ap.add_argument("--failure-dir", type=Path, default=HERE / "assets")
    args = ap.parse_args()
    plot(args.data_dir, args.out)
    print(args.out)
    for video in args.failure_video:
        failure_sheet(video, args.failure_dir)


if __name__ == "__main__":
    main()
