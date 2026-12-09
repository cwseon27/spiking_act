"""splits.json과 dataset_stats.json을 **한 번만** 만든다 (Phase 3).

python -m data.prepare [--episodes data/episodes] [--val 20] [--train 200] [--force]

- 분할: 수집된 에피소드 id(= seed)를 오름차순으로 정렬해 **마지막 val개를 검증**(고정), 앞의 train개를 학습으로 둔다.
  학습 목록은 오름차순이라 `--num-episodes N`(50/100/200)은 train[:N] = 가장 작은 seed N개가 되고,
  검증 20개는 N과 무관하게 같다. 나중에 에피소드를 더 모아도 이 파일을 바꾸지 않는 한 분할은 그대로다.
- 통계: train 전체(200개, 모든 step)로 qpos/action mean, std를 계산한다. --num-episodes 값, ANN/SNN과 무관하게
  모든 실험이 이 파일 하나를 쓴다.
- 이미 파일이 있으면 덮어쓰지 않는다 (--force로만). 두 파일은 git에 올린다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.dataset import DEFAULT_SPLITS, DEFAULT_STATS, compute_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="data/episodes")
    ap.add_argument("--val", type=int, default=20)
    ap.add_argument("--train", type=int, default=200)
    ap.add_argument("--splits", default=DEFAULT_SPLITS)
    ap.add_argument("--stats", default=DEFAULT_STATS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sp, st = Path(args.splits), Path(args.stats)
    if (sp.exists() or st.exists()) and not args.force:
        raise SystemExit(f"{sp} / {st}가 이미 있다. 모든 실험이 같은 파일을 써야 하므로 덮어쓰지 않는다 (--force).")
    ids = sorted(int(p.stem.split("_")[1]) for p in Path(args.episodes).glob("episode_*.hdf5"))
    need = args.train + args.val
    if len(ids) < need:
        raise SystemExit(f"에피소드 {len(ids)}개 < 필요 {need}개")
    ids = ids[:need]
    train, val = ids[:args.train], ids[args.train:]
    splits = {"train": train, "val": val,
              "note": f"에피소드 id = seed. val {len(val)}개 고정 (정렬 후 마지막), train {len(train)}개 오름차순. "
                      "--num-episodes N은 train[:N]."}
    sp.write_text(json.dumps(splits, indent=1))
    stats = compute_stats(train, args.episodes)
    st.write_text(json.dumps(stats, indent=1))
    print(f"{sp}: train {len(train)}개 (seed {train[0]}~{train[-1]}), val {len(val)}개 (seed {val[0]}~{val[-1]})")
    print(f"{st}: train {len(train)}개 {stats['meta']['num_steps']} step으로 계산")
    for k in ("qpos", "action"):
        print(f"  {k} mean {[round(v, 3) for v in stats[k]['mean']]}")
        print(f"  {k} std  {[round(v, 3) for v in stats[k]['std']]}")


if __name__ == "__main__":
    main()
