#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path("/file/share/data_jyz/uav/generation_workspace")
DEFAULT_CANVAS_ROOT = WORKSPACE / "outputs/birmingham/stage2/05_center_only_river_completion_mainline_v1/canvas"
DEFAULT_ROWS = WORKSPACE / "outputs/birmingham/stage2/04_estuary_bfs_clusters_v1/tables/center_river_windows.json"
DEFAULT_OUTDIR = WORKSPACE / "outputs/birmingham/stage2/06_center_only_river_tiles_review_bfs_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export river-tile review windows from the final center_only mainline canvas, named by BFS order.")
    parser.add_argument("--canvas-root", type=Path, default=DEFAULT_CANVAS_ROOT)
    parser.add_argument("--rows-json", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    return parser.parse_args()


def font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def none_last(value: int | None) -> int:
    return 10**9 if value is None else int(value)


def main() -> int:
    args = parse_args()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    canvas = np.asarray(Image.open(args.canvas_root / "rgb_canvas.png").convert("RGB"))
    rows = json.loads(args.rows_json.read_text(encoding="utf-8"))
    rows_sorted = sorted(
        rows,
        key=lambda row: (
            none_last(row.get("bfs_root_window_index")),
            none_last(row.get("bfs_depth_from_root")),
            int(row["window_index"]),
        ),
    )

    title_font = font(28)
    small_font = font(18)
    height, width = canvas.shape[:2]

    index_rows: list[dict] = []
    cards: list[Image.Image] = []
    for bfs_idx, row in enumerate(rows_sorted):
        window_index = int(row["window_index"])
        root = row.get("bfs_root_window_index")
        depth = row.get("bfs_depth_from_root")
        x0, y0, x1, y1 = map(int, (row["x0"], row["y0"], row["x1"], row["y1"]))
        crop_box = (x0 - 512, y0 - 512, x1 + 512, y1 + 512)

        crop = np.zeros((crop_box[3] - crop_box[1], crop_box[2] - crop_box[0], 3), dtype=np.uint8)
        crop[:] = 190
        sx0 = max(0, crop_box[0])
        sy0 = max(0, crop_box[1])
        sx1 = min(width, crop_box[2])
        sy1 = min(height, crop_box[3])
        dx0 = sx0 - crop_box[0]
        dy0 = sy0 - crop_box[1]
        crop[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = canvas[sy0:sy1, sx0:sx1]

        image = Image.fromarray(crop, "RGB")
        draw = ImageDraw.Draw(image)
        draw.rectangle([512, 512, 1535, 1535], outline=(0, 255, 90), width=4)
        cx0, cy0, cx1, cy1 = map(int, row["center_xyxy_local"])
        draw.rectangle([512 + cx0, 512 + cy0, 512 + cx1 - 1, 512 + cy1 - 1], outline=(255, 220, 0), width=3)
        title = f"BFS {bfs_idx:03d} | depth={int(depth):02d}" if depth is not None else f"BFS {bfs_idx:03d} | depth=NA"
        meta = f"win={window_index:04d} root={int(root):04d}" if root is not None else f"win={window_index:04d} root=NA"
        meta += f" estuary={bool(row.get('is_estuary', False))}"
        draw.text((20, 18), title, fill=(255, 255, 255), stroke_fill=(0, 0, 0), stroke_width=3, font=title_font)
        draw.text((20, 58), meta, fill=(255, 255, 255), stroke_fill=(0, 0, 0), stroke_width=3, font=small_font)

        depth_tag = f"{int(depth):02d}" if depth is not None else "NA"
        outpath = outdir / f"bfs_{bfs_idx:03d}_depth{depth_tag}_win{window_index:04d}.png"
        image.save(outpath)
        index_rows.append(
            {
                "bfs_index": bfs_idx,
                "window_index": window_index,
                "bfs_root_window_index": root,
                "bfs_depth_from_root": depth,
                "is_estuary": bool(row.get("is_estuary", False)),
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "file": str(outpath.resolve()),
            }
        )

        thumb = image.resize((420, round(image.height * 420 / image.width)), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (thumb.width, thumb.height + 40), "white")
        card.paste(thumb, (0, 40))
        ImageDraw.Draw(card).text((8, 10), f"BFS {bfs_idx:03d} | win {window_index:04d}", fill=(0, 0, 0), font=small_font)
        cards.append(card)

    cols = 4
    rows_n = (len(cards) + cols - 1) // cols
    cell_w = max(card.width for card in cards)
    cell_h = max(card.height for card in cards)
    sheet = Image.new("RGB", (cols * cell_w + 8 * (cols - 1), rows_n * cell_h + 8 * (rows_n - 1)), "white")
    for i, card in enumerate(cards):
        rr = i // cols
        cc = i % cols
        x = cc * (cell_w + 8)
        y = rr * (cell_h + 8)
        sheet.paste(card, (x, y))
    contact_path = outdir / "contact_sheet_bfs_river_tiles_2048.png"
    sheet.save(contact_path)

    summary = {
        "final_canvas_root": str(args.canvas_root.resolve()),
        "source_canvas": str((args.canvas_root / "rgb_canvas.png").resolve()),
        "ordering": "sort by bfs_root_window_index asc, bfs_depth_from_root asc, window_index asc",
        "window_count": len(index_rows),
        "per_window_dir": str(outdir.resolve()),
        "contact_sheet": str(contact_path.resolve()),
        "index": index_rows,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "outdir": str(outdir.resolve()),
                "contact_sheet": str(contact_path.resolve()),
                "window_count": len(index_rows),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
