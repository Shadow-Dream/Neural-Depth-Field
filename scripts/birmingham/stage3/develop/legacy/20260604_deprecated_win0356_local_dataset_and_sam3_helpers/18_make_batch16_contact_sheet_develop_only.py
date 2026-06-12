#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
DEFAULT_SUMMARY = (
    ROOT
    / "outputs/birmingham/stage3/develop/20260603_birmingham_opengl_render_service_develop_only_v1"
    / "batch16_first16_land_tiles_4views/summary.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a review-friendly contact sheet for the 16-tile x 4-view develop-only batch render."
        )
    )
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--thumb-width", type=int, default=256)
    parser.add_argument("--thumb-height", type=int, default=192)
    parser.add_argument("--margin", type=int, default=16)
    parser.add_argument("--gutter", type=int, default=12)
    parser.add_argument("--label-height", type=int, default=36)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fit_cover(img: Image.Image, width: int, height: int) -> Image.Image:
    src_w, src_h = img.size
    scale = max(width / src_w, height / src_h)
    new_size = (max(1, round(src_w * scale)), max(1, round(src_h * scale)))
    resized = img.resize(new_size, Image.Resampling.BILINEAR)
    left = max(0, (resized.width - width) // 2)
    top = max(0, (resized.height - height) // 2)
    return resized.crop((left, top, left + width, top + height))


def make_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.ImageFont, fill: tuple[int, int, int]) -> None:
    draw.text(xy, text, font=font, fill=fill)


def render_tile_quad(tile_tag: str, rows: list[dict], out_path: Path, thumb_width: int, thumb_height: int, margin: int, gutter: int, label_h: int, font: ImageFont.ImageFont) -> None:
    rows = sorted(rows, key=lambda row: row["view_tag"])
    canvas_w = margin * 2 + 4 * thumb_width + 3 * gutter
    canvas_h = margin * 2 + label_h * 2 + thumb_height
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    make_label(draw, (margin, margin), tile_tag, font, (255, 255, 255))
    for idx, row in enumerate(rows):
        x = margin + idx * (thumb_width + gutter)
        y = margin + label_h
        img = Image.open(row["outputs"]["rgb_png"]).convert("RGB")
        thumb = fit_cover(img, thumb_width, thumb_height)
        canvas.paste(thumb, (x, y))
        render_ms = row["timing_ms"]["render_total"] if "timing_ms" in row else row["timing_ms"]["render_total"]
        label = f'{row["view_tag"]}  {render_ms:.1f}ms'
        make_label(draw, (x, y + thumb_height + 6), label, font, (220, 220, 220))
    canvas.save(out_path)


def main() -> None:
    args = parse_args()
    summary = load_json(args.summary)
    rows: list[dict] = summary["renders"]
    outdir = args.summary.parent / "review"
    outdir.mkdir(parents=True, exist_ok=True)
    tile_dir = outdir / "tile_quads"
    tile_dir.mkdir(parents=True, exist_ok=True)

    font = ImageFont.load_default()
    thumb_w = int(args.thumb_width)
    thumb_h = int(args.thumb_height)
    margin = int(args.margin)
    gutter = int(args.gutter)
    label_h = int(args.label_height)

    tile_tags = summary["selected_tiles"]
    by_tile: dict[str, list[dict]] = {tile_tag: [] for tile_tag in tile_tags}
    for row in rows:
        by_tile[row["tile_tag"]].append(row)

    for tile_tag, tile_rows in by_tile.items():
        render_tile_quad(
            tile_tag=tile_tag,
            rows=tile_rows,
            out_path=tile_dir / f"{tile_tag}_quad.png",
            thumb_width=thumb_w,
            thumb_height=thumb_h,
            margin=margin,
            gutter=gutter,
            label_h=label_h,
            font=font,
        )

    cols = 4
    rows_n = len(tile_tags)
    canvas_w = margin * 2 + cols * thumb_w + (cols - 1) * gutter
    row_block_h = label_h * 2 + thumb_h + gutter
    canvas_h = margin * 2 + rows_n * row_block_h + label_h
    sheet = Image.new("RGB", (canvas_w, canvas_h), (12, 12, 12))
    draw = ImageDraw.Draw(sheet)

    header = (
        f'Batch review: {summary["counts"]["tile_count"]} tiles x {summary["counts"]["views_per_tile"]} views  '
        f'avg render {summary["timing_ms"]["render_total_avg"]:.1f}ms  '
        f'avg request {summary["timing_ms"]["request_total_avg"]:.1f}ms'
    )
    make_label(draw, (margin, margin), header, font, (255, 255, 255))

    for row_idx, tile_tag in enumerate(tile_tags):
        y0 = margin + label_h + row_idx * row_block_h
        tile_rows = sorted(by_tile[tile_tag], key=lambda row: row["view_tag"])
        tile_render_avg = sum(row["timing_ms"]["render_total"] for row in tile_rows) / len(tile_rows)
        tile_req_avg = sum(row["timing_ms"]["request_total"] for row in tile_rows) / len(tile_rows)
        make_label(
            draw,
            (margin, y0),
            f"{tile_tag}  render_avg={tile_render_avg:.1f}ms  req_avg={tile_req_avg:.1f}ms",
            font,
            (255, 255, 255),
        )
        y_img = y0 + label_h
        for col_idx, row in enumerate(tile_rows):
            x0 = margin + col_idx * (thumb_w + gutter)
            img = Image.open(row["outputs"]["rgb_png"]).convert("RGB")
            thumb = fit_cover(img, thumb_w, thumb_h)
            sheet.paste(thumb, (x0, y_img))
            label = f'{row["view_tag"]}  {row["timing_ms"]["render_total"]:.1f}ms'
            make_label(draw, (x0, y_img + thumb_h + 4), label, font, (220, 220, 220))

    sheet_path = outdir / "contact_sheet_16tiles_4views.png"
    sheet.save(sheet_path)

    review_summary = {
        "role": "batch16_contact_sheet_develop_only",
        "develop_only": True,
        "source_summary": str(args.summary),
        "outputs": {
            "contact_sheet_png": str(sheet_path),
            "tile_quads_dir": str(tile_dir),
        },
        "counts": {
            "tile_count": summary["counts"]["tile_count"],
            "render_count": summary["counts"]["render_count"],
        },
    }
    (outdir / "summary.json").write_text(json.dumps(review_summary, indent=2), encoding="utf-8")
    print(json.dumps(review_summary, indent=2))


if __name__ == "__main__":
    main()
