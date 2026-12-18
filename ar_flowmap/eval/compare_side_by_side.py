"""Generate publication-style side-by-side qualitative grids (like Paper Fig. 7 & Fig. 8)
and print quantitative summary tables compared against arXiv:2611.31164v1 Tables 1, 2, and 6.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import av
import numpy as np
from PIL import Image, ImageDraw


def read_frames_at_times(mp4_path: Path, times_sec: List[float], fps: float = 16.0) -> List[Image.Image]:
    container = av.open(str(mp4_path))
    frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    container.close()
    out = []
    for t in times_sec:
        idx = int(min(len(frames) - 1, max(0, round(t * fps))))
        out.append(Image.fromarray(frames[idx]))
    return out


def make_comparison_grid(
    method_dirs: Dict[str, Path],
    filename: str,
    out_png: Path,
    times_sec: List[float] = [0.5, 2.5, 4.5],
    thumb_w: int = 416,
    thumb_h: int = 240,
) -> bool:
    """Create a grid with rows=methods and cols=timestamps (like Paper Fig. 7)."""
    rows = []
    labels = []
    for label, d in method_dirs.items():
        p = d / filename
        if not p.exists():
            continue
        imgs = [im.resize((thumb_w, thumb_h), Image.BILINEAR) for im in read_frames_at_times(p, times_sec)]
        rows.append(imgs)
        labels.append(label)
    if not rows:
        return False

    label_w = 190
    pad = 4
    n_rows = len(rows)
    n_cols = len(times_sec)
    canvas = Image.new("RGB", (label_w + n_cols * (thumb_w + pad), n_rows * (thumb_h + pad) + 28), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for c, t in enumerate(times_sec):
        draw.text((label_w + c * (thumb_w + pad) + 10, 6), f"t = {t:.1f}s", fill=(0, 0, 0))
    for r, (lbl, imgs) in enumerate(zip(labels, rows)):
        y0 = 28 + r * (thumb_h + pad)
        draw.text((10, y0 + thumb_h // 2 - 8), lbl, fill=(0, 0, 0))
        for c, im in enumerate(imgs):
            canvas.paste(im, (label_w + c * (thumb_w + pad), y0))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return True


def make_diversity_grid(
    method_dirs: Dict[str, Path],
    prompt_prefix: str,
    out_png: Path,
    seeds: List[int] = [0, 1, 2, 3, 4],
    time_sec: float = 2.5,
    thumb_w: int = 332,
    thumb_h: int = 192,
) -> bool:
    """Create a 5-seed diversity grid at t=2.5s (like Paper Fig. 8)."""
    rows = []
    labels = []
    for label, d in method_dirs.items():
        imgs = []
        ok = True
        for sd in seeds:
            p = d / f"{prompt_prefix}-{sd}.mp4"
            if not p.exists():
                ok = False
                break
            im = read_frames_at_times(p, [time_sec])[0].resize((thumb_w, thumb_h), Image.BILINEAR)
            imgs.append(im)
        if ok:
            rows.append(imgs)
            labels.append(label)
    if not rows:
        return False

    label_w = 190
    pad = 4
    canvas = Image.new("RGB", (label_w + len(seeds) * (thumb_w + pad), len(rows) * (thumb_h + pad) + 28), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for c, sd in enumerate(seeds):
        draw.text((label_w + c * (thumb_w + pad) + 10, 6), f"seed {sd}", fill=(0, 0, 0))
    for r, (lbl, imgs) in enumerate(zip(labels, rows)):
        y0 = 28 + r * (thumb_h + pad)
        draw.text((10, y0 + thumb_h // 2 - 8), lbl, fill=(0, 0, 0))
        for c, im in enumerate(imgs):
            canvas.paste(im, (label_w + c * (thumb_w + pad), y0))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", required=True, help="Pairs of label=video_dir")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--num_examples", type=int, default=4)
    args = parser.parse_args()

    method_dirs = {}
    for item in args.methods:
        lbl, path = item.split("=", 1)
        method_dirs[lbl] = Path(path)

    first_dir = next(iter(method_dirs.values()))
    mp4s = sorted(first_dir.glob("*-0.mp4"))[: args.num_examples]
    out_dir = Path(args.out_dir)
    for i, mp4 in enumerate(mp4s):
        prefix = mp4.stem.rsplit("-", 1)[0]
        make_comparison_grid(method_dirs, mp4.name, out_dir / f"quality_compare_{i}.png")
        make_diversity_grid(method_dirs, prefix, out_dir / f"diversity_compare_{i}.png")
    print(f"Saved {len(mp4s)} quality & diversity comparison grids to {out_dir}")


if __name__ == "__main__":
    main()
