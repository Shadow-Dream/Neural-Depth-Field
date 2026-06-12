#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


WORKSPACE = Path("/file/share/data_jyz/uav/generation_workspace")
DEFAULT_SUPERRES = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/manifests/superres_current.json"
DEFAULT_OUT_DIR = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/03_tile_plan_win0356_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plan Stage3 win0356 4K depth-completion windows without cropping inputs.")
    parser.add_argument("--superres-manifest", type=Path, default=DEFAULT_SUPERRES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--tile-width", type=int, default=1024)
    parser.add_argument("--tile-height", type=int, default=768)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def draw_plan(rgb_path: Path, tiles: list[dict], out_path: Path) -> None:
    rgb = Image.open(rgb_path).convert("RGB")
    scale = 0.25
    vis = rgb.resize((int(rgb.width * scale), int(rgb.height * scale)), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(vis)
    colors = [(255, 64, 64), (64, 220, 255), (255, 220, 64), (80, 255, 140), (220, 120, 255)]
    for tile in tiles:
        x0, y0, x1, y1 = tile["box_xyxy_4k"]
        color = colors[tile["col"] % len(colors)]
        box = [round(x0 * scale), round(y0 * scale), round(x1 * scale), round(y1 * scale)]
        draw.rectangle(box, outline=color, width=2)
        draw.text((box[0] + 4, box[1] + 4), tile["tile_id"], fill=color)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.save(out_path)


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        raise SystemExit(f"refusing to overwrite non-empty out dir without --force: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    superres = json.loads(args.superres_manifest.read_text(encoding="utf-8"))
    rgb_4k = Path(superres["rgb_4096_nb2"])
    with Image.open(rgb_4k) as im:
        width, height = im.size
    if (width, height) != (4096, 4096):
        raise ValueError(f"expected 4096x4096 superres RGB, got {(width, height)}")

    x_starts = [0, 768, 1536, 2304, 3072]
    y_starts = [0, 666, 1331, 1997, 2662, 3328]
    tiles: list[dict] = []
    for row, y0 in enumerate(y_starts):
        for col, x0 in enumerate(x_starts):
            x1 = x0 + args.tile_width
            y1 = y0 + args.tile_height
            if x1 > width or y1 > height:
                raise ValueError(f"tile exceeds image bounds: row={row} col={col} box={(x0, y0, x1, y1)}")
            tiles.append(
                {
                    "tile_id": f"tile_r{row:02d}_c{col:02d}_x{x0:04d}_y{y0:04d}",
                    "row": row,
                    "col": col,
                    "box_xyxy_4k": [x0, y0, x1, y1],
                    "size_wh": [args.tile_width, args.tile_height],
                }
            )

    review_path = out_dir / "win0356_4k_tile_plan_overlay.png"
    draw_plan(rgb_4k, tiles, review_path)
    manifest = {
        "role": "stage3_4k_tile_coordinate_plan",
        "note": "Coordinate plan only; this step does not crop tile input files.",
        "superres_manifest": str(args.superres_manifest.resolve()),
        "rgb_4096": str(rgb_4k),
        "image_size_wh": [width, height],
        "tile_size_wh": [args.tile_width, args.tile_height],
        "x_starts": x_starts,
        "y_starts": y_starts,
        "x_overlap_px": 256,
        "y_overlap_px": "102 or 103 depending on adjacent row gap",
        "tile_count": len(tiles),
        "tiles": tiles,
        "review_overlay": str(review_path),
    }
    (out_dir / "tile_plan.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/manifests/tile_plan_current.json").write_text(
        json.dumps(
            {
                "city": "birmingham",
                "stage": "stage3",
                "current_tile_plan": str((out_dir / "tile_plan.json").resolve()),
                "output_dir": str(out_dir),
                "tile_count": len(tiles),
                "review_overlay": str(review_path),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"tile_count": len(tiles), "tile_plan": str(out_dir / "tile_plan.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
