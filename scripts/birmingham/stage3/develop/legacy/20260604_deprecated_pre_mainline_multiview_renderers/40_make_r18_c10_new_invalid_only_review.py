#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path("/data/data_jyz/uav/generation_workspace")
SOURCE_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/20260604_r18_c10_threshold_sweep_red_invalid_v1/summary.json"
OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260604_r18_c10_threshold_sweep_new_invalid_only_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize only newly introduced invalid pixels for r18_c10 threshold sweep.")
    parser.add_argument("--source-summary", type=Path, default=SOURCE_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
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


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    review_dir = args.outdir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)

    source = load_json(args.source_summary)
    rows = source["rows"]
    cells = []
    out_rows = []

    for row in rows:
        rr = row["render_result"]
        outputs = rr["outputs"]
        thr = float(row["threshold_m"])

        front_rgb = np.asarray(Image.open(outputs["frontface_rgb_png"]).convert("RGB"))
        front_mask = np.asarray(Image.open(outputs["frontface_mask_png"]).convert("L")) > 0
        final_rgb = np.asarray(Image.open(outputs["final_rgb_png"]).convert("RGB"))
        final_mask = np.asarray(Image.open(outputs["final_mask_png"]).convert("L")) > 0

        newly_invalid = front_mask & (~final_mask)
        annotated = front_rgb.copy()
        annotated[newly_invalid] = np.array([255, 0, 0], dtype=np.uint8)

        red_only = np.zeros_like(front_rgb, dtype=np.uint8)
        red_only[newly_invalid] = np.array([255, 0, 0], dtype=np.uint8)

        annotated_path = review_dir / f"r18_c10_thr_{str(thr).replace('.', 'p')}_new_invalid_annotated.png"
        red_only_path = review_dir / f"r18_c10_thr_{str(thr).replace('.', 'p')}_new_invalid_only.png"
        Image.fromarray(annotated).save(annotated_path)
        Image.fromarray(red_only).save(red_only_path)

        before = Image.open(ROOT / "outputs/birmingham/stage3/develop/20260603_birmingham_opengl_render_service_pruned_overlay_develop_only_v1/requests/r18_c10_az157_e45_t512/rgb.png").convert("RGB")
        final_img = Image.fromarray(final_rgb)
        annotated_img = Image.fromarray(annotated)
        cell = tile_to_cell_image(
            [before, annotated_img, final_img, Image.fromarray(red_only)],
            ["before", f"thr={thr:.2f} new-invalid(red)", "final", "new-invalid only"],
        )
        cell_path = review_dir / f"r18_c10_thr_{str(thr).replace('.', 'p')}_cell.png"
        cell.save(cell_path)
        cells.append(cell)

        out_rows.append(
            {
                "threshold_m": thr,
                "new_invalid_pixels": int(newly_invalid.sum()),
                "annotated_png": str(annotated_path),
                "new_invalid_only_png": str(red_only_path),
                "cell_png": str(cell_path),
            }
        )

    spacing = 20
    width = max(img.width for img in cells)
    height = sum(img.height for img in cells) + spacing * (len(cells) - 1)
    canvas = Image.new("RGB", (width, height), (8, 8, 8))
    y = 0
    for img in cells:
        canvas.paste(img, (0, y))
        y += img.height + spacing
    contact = review_dir / "r18_c10_threshold_sweep_new_invalid_only_contact_sheet.png"
    canvas.save(contact)

    summary = {
        "role": "r18_c10_threshold_sweep_new_invalid_only",
        "develop_only": True,
        "do_not_use_as_default": True,
        "source_summary": str(args.source_summary.resolve()),
        "outputs": {
            "contact_sheet_png": str(contact),
        },
        "rows": out_rows,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
