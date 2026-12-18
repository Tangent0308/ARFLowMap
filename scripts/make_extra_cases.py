"""Stitch additional side-by-side comparison videos & keyframe grids matching doc_cases visual style."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = PROJECT_ROOT / "outputs" / "p0_causal_forcing_piflow"
DOC_CASES = OUT_ROOT / "doc_cases"


def load_font(size: int, bold: bool = False):
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def read_all_frames(mp4_path: Path) -> List[np.ndarray]:
    c = av.open(str(mp4_path))
    frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    c.close()
    return frames


def stitch_three_way_video(
    mp4s: List[Path],
    col_labels: List[Tuple[str, Tuple[int, int, int]]],
    title_prefix: str,
    out_mp4: Path,
    tile_w: int = 560,
    tile_h: int = 324,
    fps: int = 16,
) -> None:
    seqs = [read_all_frames(p) for p in mp4s]
    n_frames = min(len(s) for s in seqs)
    pad = 8
    header_h = 70
    total_w = ((3 * tile_w + 2 * pad + 15) // 16) * 16
    total_h = ((header_h + tile_h + 6 + 15) // 16) * 16

    f_title = load_font(17, bold=False)
    f_col = load_font(20, bold=True)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(out_mp4), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = total_w
    stream.height = total_h
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "20", "preset": "medium"}

    bg = (18, 20, 24)
    for fi in range(n_frames):
        canvas = Image.new("RGB", (total_w, total_h), bg)
        draw = ImageDraw.Draw(canvas)
        t_sec = fi / float(fps)
        draw.text((12, 8), f"{title_prefix}   |   t = {t_sec:4.1f}s", fill=(210, 215, 222), font=f_title)
        for ci, (lbl, color) in enumerate(col_labels):
            x0 = ci * (tile_w + pad)
            bbox = draw.textbbox((0, 0), lbl, font=f_col)
            tw = bbox[2] - bbox[0]
            draw.text((x0 + (tile_w - tw) // 2, 38), lbl, fill=color, font=f_col)
            im = Image.fromarray(seqs[ci][fi]).resize((tile_w, tile_h), Image.BILINEAR)
            canvas.paste(im, (x0, header_h))

        frame = av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")
        for pkt in stream.encode(frame):
            container.mux(pkt)

    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    print(f"[OK] Saved {out_mp4} ({total_w}x{total_h}, {n_frames} frames)")


def make_keyframe_grid(
    rows_spec: List[Tuple[str, Path]],
    times_sec: List[float],
    out_png: Path,
    fps: float = 16.0,
    thumb_w: int = 416,
    thumb_h: int = 240,
) -> None:
    label_w = 190
    pad = 4
    n_rows = len(rows_spec)
    n_cols = len(times_sec)
    canvas = Image.new("RGB", (label_w + n_cols * (thumb_w + pad), n_rows * (thumb_h + pad) + 28), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for c, t in enumerate(times_sec):
        draw.text((label_w + c * (thumb_w + pad) + 10, 6), f"t = {t:.1f}s", fill=(0, 0, 0))
    for r, (lbl, mp4) in enumerate(rows_spec):
        frames = read_all_frames(mp4)
        y0 = 28 + r * (thumb_h + pad)
        draw.text((10, y0 + thumb_h // 2 - 8), lbl, fill=(0, 0, 0))
        for c, t in enumerate(times_sec):
            idx = int(min(len(frames) - 1, max(0, round(t * fps))))
            im = Image.fromarray(frames[idx]).resize((thumb_w, thumb_h), Image.BILINEAR)
            canvas.paste(im, (label_w + c * (thumb_w + pad), y0))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    print(f"[OK] Saved {out_png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["30s", "5s", "all"], default="30s")
    args = parser.parse_args()

    col_5s = [
        ("Ours Stage 1 (TF only, 4-NFE)", (240, 244, 248)),
        ("Ours Stage 2 (SF+Anti-Drift, 4-NFE)", (110, 245, 165)),
        ("Official CF DMD (14B, 4-NFE)", (130, 190, 255)),
    ]
    col_30s = [
        ("Ours Stage 1 (TF only)", (240, 244, 248)),
        ("Ours Stage 2 (SF+Anti-Drift)", (110, 245, 165)),
        ("Official CF DMD (14B)", (130, 190, 255)),
    ]

    if args.part in ("30s", "all"):
        d30 = OUT_ROOT / "eval_30s_16p"
        p6 = "prompt_0006-seed_0.mp4"
        stitch_three_way_video(
            [d30 / "ours_stage1_piflow" / p6, d30 / "ours_stage2_piflow" / p6, d30 / "official_cf_dmd" / p6],
            col_30s,
            "Case 7 (30s Badcase) | Crowned pigeon close-up (particle collapse)",
            DOC_CASES / "case7_30s_pigeon_badcase_s1_vs_s2_vs_dmd.mp4",
            tile_w=480,
            tile_h=276,
        )
        make_keyframe_grid(
            [
                ("Ours_Stage2_piFlow", d30 / "ours_stage2_piflow" / p6),
                ("Ours_Stage1_piFlow", d30 / "ours_stage1_piflow" / p6),
                ("Official_CF_DMD14B", d30 / "official_cf_dmd" / p6),
            ],
            [0.5, 10.0, 20.0, 30.0],
            d30 / "grids_30s" / "long30s_badcase_pigeon.png",
        )

    if args.part in ("5s", "all"):
        s2_dir = OUT_ROOT / "eval_full_vbench_ours_stage2" / "videos"
        ex_dir = OUT_ROOT / "eval_extra_5s"
        specs = [
            ("a person swimming in ocean-0.mp4", "case_5s_pos_swim_s1_vs_s2_vs_dmd.mp4", "grid_5s_pos_swim.png", "5s Dynamic | A person swimming in ocean"),
            ("A person is catching or throwing frisbee-0.mp4", "case_5s_bad_frisbee_s1_vs_s2_vs_dmd.mp4", "grid_5s_bad_frisbee.png", "5s Badcase | Catching/throwing frisbee"),
            ("A person is shooting goal (soccer)-0.mp4", "case_5s_bad_soccer_s1_vs_s2_vs_dmd.mp4", "grid_5s_bad_soccer.png", "5s Badcase | Shooting goal (soccer)"),
            ("a giraffe bending down to drink water from a river-0.mp4", "case_5s_bad_giraffe_s1_vs_s2_vs_dmd.mp4", "grid_5s_bad_giraffe.png", "5s Sluggish | Giraffe drinking water"),
        ]
        for fn, out_vid, out_grid, title in specs:
            p_s1 = ex_dir / "ours_stage1_piflow" / fn
            p_s2 = s2_dir / fn
            p_dmd = ex_dir / "official_cf_dmd" / fn
            if p_s1.exists() and p_s2.exists() and p_dmd.exists():
                stitch_three_way_video([p_s1, p_s2, p_dmd], col_5s, title, DOC_CASES / out_vid, tile_w=560, tile_h=324)
                make_keyframe_grid(
                    [("Ours_Stage2", p_s2), ("Ours_Stage1", p_s1), ("CF_DMD_14B", p_dmd)],
                    [0.5, 2.5, 4.5],
                    ex_dir / "grids" / out_grid,
                )


if __name__ == "__main__":
    main()
