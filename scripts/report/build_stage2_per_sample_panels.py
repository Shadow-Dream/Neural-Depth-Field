#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/birmingham/report_figures/stage2_wuyinkeji_model_comparison_v1"
OUT = ROOT / "outputs/birmingham/report_figures/stage2_wuyinkeji_model_panels_no_grok_v1"
CELL = 280
HEADER_H = 56
LABEL_W = 150
PADDING = 16
CHECKER = 48
GAP = 18
TEXT_SIZE = 22

MODEL_ORDER = [
    ("nano_banana", "Nano Banana"),
    ("gpt_image_2", "GPT Image 2"),
    ("nano_banana_pro", "Nano Banana Pro"),
    ("nano_banana_2", "Nano Banana 2"),
]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def font(size: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf", size)
    except OSError:
        return ImageFont.load_default()


def open_rgb(path: Path, *, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path).convert("RGB")
    if image.size != size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def fit_panel(image: Image.Image) -> Image.Image:
    if image.size == (CELL, CELL):
        return image
    return image.resize((CELL, CELL), Image.Resampling.LANCZOS)


def blend_overlay(base: Image.Image, overlay: Image.Image, *, alpha: float = 0.45) -> Image.Image:
    return Image.blend(base, overlay, alpha)


def checkerboard(left: Image.Image, right: Image.Image, *, tile: int = CHECKER) -> Image.Image:
    width, height = left.size
    out = Image.new("RGB", (width, height))
    for y0 in range(0, height, tile):
        for x0 in range(0, width, tile):
            box = (x0, y0, min(width, x0 + tile), min(height, y0 + tile))
            use_left = ((x0 // tile) + (y0 // tile)) % 2 == 0
            out.paste(left.crop(box) if use_left else right.crop(box), box)
    return out


def centered_text(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str) -> None:
    left, top, right, bottom = box
    bbox = draw.textbbox((0, 0), text, font=font(TEXT_SIZE))
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = left + (right - left - text_w) // 2
    y = top + (bottom - top - text_h) // 2 - 2
    draw.text((x, y), text, fill="black", font=font(TEXT_SIZE))


def image_cell(image: Image.Image) -> Image.Image:
    panel = Image.new("RGB", (CELL, CELL), "white")
    panel.paste(fit_panel(image), (0, 0))
    return panel


def build_sample_panel(row: dict[str, Any], result_by_key: dict[tuple[str, str], dict[str, Any]]) -> Image.Image:
    stem = str(row["stem"])
    input_image = open_rgb(Path(row["outputs"]["input"]), size=(1024, 1024))
    source_image = open_rgb(Path(row["outputs"]["source_rgb"]), size=(1024, 1024))

    generated = []
    overlays = []
    checkers = []
    for model_name, _ in MODEL_ORDER:
        result = result_by_key[(stem, model_name)]
        model_image = open_rgb(Path(result["output_path"]), size=source_image.size)
        generated.append(model_image)
        overlays.append(blend_overlay(model_image, source_image))
        checkers.append(checkerboard(source_image, model_image))

    columns = [("Reference", input_image)] + [
        (label, image) for (_, label), image in zip(MODEL_ORDER, generated)
    ]
    overlay_columns = [("Reference", source_image)] + [
        (label, image) for (_, label), image in zip(MODEL_ORDER, overlays)
    ]
    checker_columns = [("Reference", source_image)] + [
        (label, image) for (_, label), image in zip(MODEL_ORDER, checkers)
    ]

    total_w = LABEL_W + PADDING + len(columns) * CELL + (len(columns) - 1) * GAP
    total_h = HEADER_H + PADDING + 3 * CELL + 2 * GAP
    canvas = Image.new("RGB", (total_w, total_h), "white")
    draw = ImageDraw.Draw(canvas)

    centered_text(draw, (0, 0, LABEL_W, HEADER_H), "")
    x = LABEL_W + PADDING
    for label, _ in columns:
        centered_text(draw, (x, 0, x + CELL, HEADER_H), label)
        x += CELL + GAP

    row_specs = [
        ("Generated", columns),
        ("Overlay", overlay_columns),
        ("Checker", checker_columns),
    ]

    y = HEADER_H + PADDING
    for row_name, row_columns in row_specs:
        centered_text(draw, (0, y, LABEL_W, y + CELL), row_name)
        x = LABEL_W + PADDING
        for _, image in row_columns:
            canvas.paste(image_cell(image), (x, y))
            x += CELL + GAP
        y += CELL + GAP
    return canvas


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    selected = load_json(BASE / "selected_windows.json")
    rows = list(selected["selected_rows"])
    summary = load_json(BASE / "comparison_summary.json")
    results = summary["results"]
    result_by_key = {
        (str(item["stem"]), str(item["model"])): item
        for item in results
    }

    for row in rows:
        panel = build_sample_panel(row, result_by_key)
        out_path = OUT / f"{row['stem']}_panel.png"
        panel.save(out_path)


if __name__ == "__main__":
    main()
