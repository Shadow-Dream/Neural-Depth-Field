#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
SOURCE_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/20260604_random512_e45_mesh_projection_visibility_compare_develop_only_v1/summary.json"
OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260604_random512_e45_mesh_projection_threshold_sweep_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize mesh-projection visibility culling under multiple projection-error thresholds by "
            "coloring disjoint deleted-error bands instead of cumulative overwrite masks. Develop-only."
        )
    )
    parser.add_argument("--source-summary", type=Path, default=SOURCE_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[1.0, 0.5, 0.3, 0.2, 0.1, 0.05])
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def tile_to_cell_image(images: list[Image.Image], labels: list[str], spacing: int = 12, label_h: int = 28) -> Image.Image:
    widths = [img.width for img in images]
    heights = [img.height for img in images]
    canvas = Image.new("RGB", (sum(widths) + spacing * (len(images) - 1), max(heights) + label_h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for img, label in zip(images, labels):
        canvas.paste(img, (x, label_h))
        draw.text((x + 8, 6), label, fill=(235, 235, 235))
        x += img.width + spacing
    return canvas


def add_legend(image: np.ndarray, legend_items: list[tuple[str, tuple[int, int, int]]]) -> np.ndarray:
    pil = Image.fromarray(image)
    draw = ImageDraw.Draw(pil)
    pad = 10
    sw = 18
    sh = 18
    line_h = 24
    box_w = 240
    box_h = pad * 2 + line_h * len(legend_items)
    draw.rectangle([pad, pad, pad + box_w, pad + box_h], fill=(0, 0, 0))
    for i, (label, color) in enumerate(legend_items):
        y = pad + 6 + i * line_h
        draw.rectangle([pad + 8, y, pad + 8 + sw, y + sh], fill=color)
        draw.text((pad + 8 + sw + 10, y), label, fill=(255, 255, 255))
    return np.asarray(pil)


def stack_rows(cells: list[Image.Image], out_path: Path) -> None:
    spacing = 20
    width = max(img.width for img in cells)
    height = sum(img.height for img in cells) + spacing * (len(cells) - 1)
    canvas = Image.new("RGB", (width, height), (8, 8, 8))
    y = 0
    for img in cells:
        canvas.paste(img, (0, y))
        y += img.height + spacing
    canvas.save(out_path)


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    review_dir = args.outdir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)

    thresholds = sorted({float(x) for x in args.thresholds}, reverse=True)
    if len(thresholds) < 2:
        raise ValueError("Need at least two thresholds")

    palette = [
        (255, 214, 10),
        (255, 140, 0),
        (255, 64, 128),
        (96, 180, 255),
        (0, 255, 140),
        (210, 80, 255),
        (255, 0, 0),
    ]
    if len(thresholds) > len(palette):
        raise ValueError("Increase palette size for more thresholds")

    source = load_json(args.source_summary)
    rows = source["rows"]
    summary_rows: list[dict] = []
    overlay_cells: list[Image.Image] = []
    removed_cells: list[Image.Image] = []
    legend_items = []
    for i, thr in enumerate(thresholds):
        if i == 0:
            legend_items.append((f"err > {thr:.2f}m", palette[i]))
        else:
            prev = thresholds[i - 1]
            legend_items.append((f"{thr:.2f}m < err <= {prev:.2f}m", palette[i]))

    for row in rows:
        tile_tag = str(row["tile_tag"])
        result = row["render_result"]
        outputs = result["outputs"]

        front_rgb = np.asarray(Image.open(outputs["frontface_rgb_png"]).convert("RGB"))
        front_mask = np.asarray(Image.open(outputs["frontface_mask_png"]).convert("L")) > 0
        projected_surface_mask = np.asarray(Image.open(outputs["projected_surface_mask_png"]).convert("L")) > 0
        projection_visible = np.asarray(Image.open(outputs["projection_visible_png"]).convert("L")) > 0
        projection_error = np.load(outputs["projection_error_npy"]).astype(np.float32)

        dark_bg = (front_rgb.astype(np.float32) * 0.35).astype(np.uint8)
        removed_only = np.zeros_like(front_rgb, dtype=np.uint8)
        overlay = dark_bg.copy()

        removed_by_thr: dict[float, np.ndarray] = {}
        for i, thr in enumerate(thresholds):
            keep = front_mask & projected_surface_mask & projection_visible & np.isfinite(projection_error) & (projection_error <= float(thr))
            removed = front_mask & (~keep)
            removed_by_thr[thr] = removed

        band_masks: list[np.ndarray] = []
        prev_removed = np.zeros(front_mask.shape, dtype=bool)
        for thr in thresholds:
            removed = removed_by_thr[thr]
            band = removed & (~prev_removed)
            band_masks.append(band)
            prev_removed = removed

        for i, band in enumerate(band_masks):
            color = np.asarray(palette[i], dtype=np.uint8)
            overlay[band] = color
            removed_only[band] = color

        overlay = add_legend(overlay, legend_items)
        removed_only = add_legend(removed_only, legend_items)

        overlay_path = review_dir / f"{tile_tag}_threshold_overlay.png"
        removed_only_path = review_dir / f"{tile_tag}_threshold_removed_only.png"
        Image.fromarray(overlay).save(overlay_path)
        Image.fromarray(removed_only).save(removed_only_path)

        threshold_stats = []
        for thr, band in zip(thresholds, band_masks):
            mask = removed_by_thr[thr]
            threshold_stats.append(
                {
                    "threshold_m": float(thr),
                    "removed_pixels": int(mask.sum()),
                    "band_pixels": int(band.sum()),
                }
            )

        before = Image.open(ROOT / row["source_before_rgb"]).convert("RGB")
        final_rgb = Image.open(outputs["final_rgb_png"]).convert("RGB")
        diagnostics = Image.open(row["review_outputs"]["diagnostics_png"]).convert("RGB")
        overlay_cells.append(
            tile_to_cell_image(
                [before, final_rgb, Image.open(overlay_path).convert("RGB")],
                [f"{tile_tag} before", "final@current", "threshold overlay"],
            )
        )
        removed_cells.append(
            tile_to_cell_image(
                [diagnostics, Image.open(removed_only_path).convert("RGB")],
                [f"{tile_tag} diagnostics", "removed-only"],
            )
        )

        summary_rows.append(
            {
                "tile_tag": tile_tag,
                "azimuth_deg": float(row["azimuth_deg"]),
                "threshold_stats": threshold_stats,
                "outputs": {
                    "threshold_overlay_png": str(overlay_path),
                    "threshold_removed_only_png": str(removed_only_path),
                },
            }
        )

    overlay_sheet = review_dir / "threshold_overlay_contact_sheet.png"
    removed_sheet = review_dir / "threshold_removed_only_contact_sheet.png"
    stack_rows(overlay_cells, overlay_sheet)
    stack_rows(removed_cells, removed_sheet)

    summary = {
        "role": "mesh_projection_threshold_sweep_visualization",
        "develop_only": True,
        "do_not_use_as_default": True,
        "source_summary": str(args.source_summary.resolve()),
        "thresholds_descending_m": thresholds,
        "legend_semantics": "colors represent disjoint deleted-error bands, not cumulative overwrite masks",
        "outputs": {
            "threshold_overlay_contact_sheet_png": str(overlay_sheet),
            "threshold_removed_only_contact_sheet_png": str(removed_sheet),
        },
        "rows": summary_rows,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
