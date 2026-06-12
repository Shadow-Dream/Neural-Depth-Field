#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
DEFAULT_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/20260603_legacy_win0356_current_tiles_tree_sam3_v1/summary.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build side-by-side RGB and tree-overlay pairs for the legacy win0356 current-tile dataset."
    )
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--margin", type=int, default=24)
    parser.add_argument("--gutter", type=int, default=20)
    parser.add_argument("--label-height", type=int, default=36)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def add_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.ImageFont) -> None:
    draw.text(xy, text, font=font, fill=(255, 255, 255))


def build_pair(row: dict, out_path: Path, margin: int, gutter: int, label_height: int, font: ImageFont.ImageFont) -> None:
    rgb = Image.open(row["rgb"]).convert("RGB")
    overlay = Image.open(row["tree_overlay"]).convert("RGB")
    if overlay.size != rgb.size:
        overlay = overlay.resize(rgb.size, Image.Resampling.BILINEAR)

    w, h = rgb.size
    canvas_w = margin * 2 + w * 2 + gutter
    canvas_h = margin * 2 + label_height * 2 + h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (14, 14, 14))
    draw = ImageDraw.Draw(canvas)

    stem = f'{row["tile_tag"]}_{row["view_tag"]}'
    header = (
        f'{stem}  render={row["render_timing_ms"]["render_total"]:.1f}ms  '
        f'sam3={row["sam3_elapsed_ms"]:.1f}ms  tree_ratio={row["tree_mask_ratio"]:.4f}'
    )
    add_label(draw, (margin, margin), header, font)

    y_img = margin + label_height
    x_rgb = margin
    x_overlay = margin + w + gutter
    canvas.paste(rgb, (x_rgb, y_img))
    canvas.paste(overlay, (x_overlay, y_img))

    add_label(draw, (x_rgb, y_img + h + 6), "RGB", font)
    add_label(draw, (x_overlay, y_img + h + 6), "TREE OVERLAY", font)
    canvas.save(out_path)


def main() -> None:
    args = parse_args()
    summary = load_json(args.summary)
    rows = summary["rows"]
    outdir = args.summary.parent / "rgb_tree_overlay_pairs"
    outdir.mkdir(parents=True, exist_ok=True)

    font = ImageFont.load_default()
    rendered = []
    for row in rows:
        stem = f'{row["tile_tag"]}_{row["view_tag"]}'
        out_path = outdir / f"{stem}_rgb_tree_pair.png"
        build_pair(
            row=row,
            out_path=out_path,
            margin=int(args.margin),
            gutter=int(args.gutter),
            label_height=int(args.label_height),
            font=font,
        )
        rendered.append(
            {
                "tile_tag": row["tile_tag"],
                "view_tag": row["view_tag"],
                "pair_png": str(out_path),
                "rgb": row["rgb"],
                "tree_overlay": row["tree_overlay"],
            }
        )

    pair_summary = {
        "role": "legacy_win0356_rgb_tree_overlay_pairs",
        "develop_only": True,
        "source_summary": str(args.summary),
        "count": len(rendered),
        "outputs": {
            "pair_dir": str(outdir),
        },
        "pairs": rendered,
    }
    (outdir / "summary.json").write_text(json.dumps(pair_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in pair_summary.items() if k != "pairs"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
