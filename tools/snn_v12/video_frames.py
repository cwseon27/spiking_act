"""평가 영상에서 프레임을 골라 한 장으로 모은다 (wrist | third 영상 그대로).

python tools/snn_v12/video_frames.py VIDEO --steps 0,40,80,... --out PNG
영상은 20 Hz 제어 step마다 1프레임 (eval.py --save-video). 프레임 위에 step을 적는다.
"""
import argparse

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--steps", required=True)
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frames = iio.imread(a.video, plugin="FFMPEG")
    steps = [min(int(s), len(frames) - 1) for s in a.steps.split(",")]
    tiles = []
    for s in steps:
        im = Image.fromarray(frames[s])
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 150, 22], fill=(0, 0, 0))
        d.text((6, 5), f"step {s} ({s / 20:.1f} s)", fill=(255, 255, 255))
        tiles.append(np.asarray(im))
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + a.cols - 1) // a.cols
    canvas = np.full((rows * h, a.cols * w, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, a.cols)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
    Image.fromarray(canvas).save(a.out)
    print(len(frames), "frames", frames.shape, "->", a.out)


if __name__ == "__main__":
    main()
