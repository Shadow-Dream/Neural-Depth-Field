#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav/generation_workspace")
STAGE1 = ROOT / "outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1"
STAGE2 = ROOT / "outputs/birmingham/stage2"
OUT_DEFAULT = ROOT / "outputs/birmingham/report_figures/sliding_vs_hard_2048_v1"

ORIGINAL_RGB = STAGE1 / "rgb/original_canvas.png"
STAGE1_RGB = STAGE1 / "rgb/stage1_rgb_canvas.png"
STAGE1_INVALID = STAGE1 / "mask/stage1_invalid_mask.png"
SEA_MASK = STAGE1 / "mask/boundary_outside_mask.png"
RIVER_MASK = STAGE1 / "mask/river_mask_hole_filled.png"
WINDOWS_JSON = STAGE2 / "02_nb2_rgb_1k_dfs_window_plan_v1/tables/windows.json"
SLIDING_COMPLETED_RGB = STAGE2 / "develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
EXPORTER_PATH = ROOT / "scripts/stage2/03_export_nb2_default_coastline_inputs.py"

TILE = 1024
CROP = 2048


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare/finalize 2048 sliding-window vs hard 2x2 Stage 2 comparison.")
    parser.add_argument("--outdir", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--seed", type=int, default=20260531)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--min-crop-invalid", type=int, default=80_000)
    parser.add_argument("--mode", choices=("prepare", "finalize"), required=True)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


exporter = load_module("stage2_default_exporter_for_report_hard2048", EXPORTER_PATH)


def load_windows(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("windows", data) if isinstance(data, dict) else data
    return list(rows)


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def ensure_symlink(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        link.unlink()
    os.symlink(target.resolve(), link)


def font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def label_image(image: Image.Image, text: str, width: int = 520) -> Image.Image:
    image = image.convert("RGB")
    if image.width != width:
        image = image.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
    header = 34
    out = Image.new("RGB", (image.width, image.height + header), "white")
    out.paste(image, (0, header))
    ImageDraw.Draw(out).text((8, 7), text, fill=(0, 0, 0), font=font(19))
    return out


def crop_box_from_window(window: dict[str, Any], width: int, height: int) -> tuple[int, int, int, int] | None:
    cx = (int(window["x0"]) + int(window["x1"])) // 2
    cy = (int(window["y0"]) + int(window["y1"])) // 2
    x0 = cx - CROP // 2
    y0 = cy - CROP // 2
    x1 = x0 + CROP
    y1 = y0 + CROP
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        return None
    return x0, y0, x1, y1


def boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], margin: int = 256) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 + margin <= bx0 or bx1 + margin <= ax0 or ay1 + margin <= by0 or by1 + margin <= ay0)


def make_quadrants(sample_index: int, box: tuple[int, int, int, int]) -> list[dict[str, Any]]:
    x0, y0, _, _ = box
    coords = [
        (x0, y0),
        (x0 + TILE, y0),
        (x0, y0 + TILE),
        (x0 + TILE, y0 + TILE),
    ]
    rows = []
    for q, (qx0, qy0) in enumerate(coords):
        qx1, qy1 = qx0 + TILE, qy0 + TILE
        rows.append(
            {
                "batch_order": sample_index * 4 + q,
                "window_index": 900000 + sample_index * 4 + q,
                "x0": qx0,
                "y0": qy0,
                "x1": qx1,
                "y1": qy1,
                "center_x0": qx0 + 256,
                "center_y0": qy0 + 256,
                "center_x1": qx0 + 768,
                "center_y1": qy0 + 768,
                "sample_index": sample_index,
                "quadrant_index": q,
            }
        )
    return rows


def classify_rows(rows: list[dict[str, Any]], sea_mask: np.ndarray, river_mask: np.ndarray) -> list[dict[str, Any]]:
    labels = []
    for row in rows:
        x0, y0, x1, y1 = map(int, (row["x0"], row["y0"], row["x1"], row["y1"]))
        sea_local = sea_mask[y0:y1, x0:x1]
        river_local = river_mask[y0:y1, x0:x1]
        label = {
            "window_index": int(row["window_index"]),
            "candidate_id": int(row["window_index"]),
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            **exporter.classify_window(row, sea_local=sea_local, river_local=river_local),
        }
        labels.append(label)
    return labels


def choose_samples(args: argparse.Namespace, outdir: Path) -> dict[str, Any]:
    original = Image.open(ORIGINAL_RGB).convert("RGB")
    invalid = load_mask(STAGE1_INVALID)
    sea = load_mask(SEA_MASK)
    river = load_mask(RIVER_MASK)
    windows = load_windows(WINDOWS_JSON)
    rng = random.Random(args.seed)

    candidates = []
    for window in windows:
        box = crop_box_from_window(window, original.width, original.height)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        invalid_px = int(invalid[y0:y1, x0:x1].sum())
        if invalid_px < args.min_crop_invalid:
            continue
        quadrants = make_quadrants(0, box)
        labels = classify_rows(quadrants, sea, river)
        if any(str(label["tile_type"]).lower() in {"river", "estuary"} for label in labels):
            continue
        candidates.append((window, box, invalid_px))

    rng.shuffle(candidates)
    selected = []
    used_boxes: list[tuple[int, int, int, int]] = []
    for window, box, invalid_px in candidates:
        if any(boxes_overlap(box, old) for old in used_boxes):
            continue
        selected.append({"source_window_index": int(window["window_index"]), "box": list(box), "stage1_invalid_pixels": invalid_px})
        used_boxes.append(box)
        if len(selected) >= args.samples:
            break
    if len(selected) < args.samples:
        raise RuntimeError(f"selected {len(selected)} samples, need {args.samples}")

    (outdir / "tables").mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "Random reproducible 2048 crops centered on existing DFS 1K windows; candidate pool requires enough original invalid pixels, no overlap between 2048 crops, and land/sea-only quadrants to avoid river SAM side effects.",
        "seed": args.seed,
        "samples": selected,
    }
    (outdir / "tables/selected_2048_samples.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def prepare(args: argparse.Namespace) -> None:
    outdir = args.outdir.resolve()
    if args.clean and outdir.exists():
        shutil.rmtree(outdir)
    for sub in ("crops/original", "crops/stage1_source", "crops/sliding_completed", "source_canvas/canvas", "tables"):
        (outdir / sub).mkdir(parents=True, exist_ok=True)

    ensure_symlink(outdir / "source_canvas/canvas/rgb_canvas.png", STAGE1_RGB)
    ensure_symlink(outdir / "source_canvas/canvas/invalid_mask.png", STAGE1_INVALID)

    selected_payload = choose_samples(args, outdir)
    original = Image.open(ORIGINAL_RGB).convert("RGB")
    stage1 = Image.open(STAGE1_RGB).convert("RGB")
    completed = Image.open(SLIDING_COMPLETED_RGB).convert("RGB")
    sea = load_mask(SEA_MASK)
    river = load_mask(RIVER_MASK)

    batch_windows = []
    overview = completed.resize((2200, round(completed.height * 2200 / completed.width)), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(overview)
    scale = overview.width / completed.width
    for sample_index, sample in enumerate(selected_payload["samples"]):
        x0, y0, x1, y1 = map(int, sample["box"])
        stem = f"sample{sample_index:02d}_srcwin{sample['source_window_index']:04d}_r{y0:05d}_{y1:05d}_c{x0:05d}_{x1:05d}"
        original.crop((x0, y0, x1, y1)).save(outdir / f"crops/original/{stem}_original_raw_2048.png")
        stage1.crop((x0, y0, x1, y1)).save(outdir / f"crops/stage1_source/{stem}_stage1_source_2048.png")
        completed.crop((x0, y0, x1, y1)).save(outdir / f"crops/sliding_completed/{stem}_sliding_completed_2048.png")
        batch_windows.extend(make_quadrants(sample_index, (x0, y0, x1, y1)))
        sx0, sy0, sx1, sy1 = [round(v * scale) for v in (x0, y0, x1, y1)]
        draw.rectangle((sx0, sy0, sx1, sy1), outline=(255, 0, 255), width=5)
        draw.text((sx0 + 8, sy0 + 8), f"S{sample_index}", fill=(255, 0, 255), font=font(28))

    labels = classify_rows(batch_windows, sea, river)
    (outdir / "tables/hard4_selected_batch.json").write_text(
        json.dumps({"windows": batch_windows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (outdir / "tables/hard4_window_type_labels.json").write_text(
        json.dumps(
            {
                "method": "Synthetic non-overlapping 2x2 hard baseline windows for 2048 report crops.",
                "labels": labels,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    overview.save(outdir / "selected_2048_overview.png")
    print(
        json.dumps(
            {
                "outdir": str(outdir),
                "samples": len(selected_payload["samples"]),
                "hard_windows": len(batch_windows),
                "selected_samples": str((outdir / "tables/selected_2048_samples.json").resolve()),
                "selected_batch": str((outdir / "tables/hard4_selected_batch.json").resolve()),
                "labels": str((outdir / "tables/hard4_window_type_labels.json").resolve()),
                "source_canvas_root": str((outdir / "source_canvas/canvas").resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def hard_stitch_for_sample(run: dict[str, Any], sample_index: int) -> Image.Image:
    out = Image.new("RGB", (CROP, CROP), "white")
    tiles = run.get("tiles") or []
    by_index = {int(tile["index"]): tile for tile in tiles}
    for q in range(4):
        tile = by_index[sample_index * 4 + q]
        if tile.get("status") != "completed" or not tile.get("selected_candidate"):
            raise RuntimeError(f"sample {sample_index} quadrant {q} has no completed selected candidate")
        raw_path = Path(tile["selected_candidate"]["raw_output"])
        raw = Image.open(raw_path).convert("RGB")
        if raw.size != (TILE, TILE):
            raw = raw.resize((TILE, TILE), Image.Resampling.LANCZOS)
        px = 0 if q in {0, 2} else TILE
        py = 0 if q in {0, 1} else TILE
        out.paste(raw, (px, py))
    return out


def make_panel(images: list[tuple[str, Image.Image]], outpath: Path) -> None:
    panels = [label_image(image, label) for label, image in images]
    gap = 22
    sheet = Image.new("RGB", (sum(p.width for p in panels) + gap * (len(panels) - 1), max(p.height for p in panels)), "white")
    x = 0
    for panel in panels:
        sheet.paste(panel, (x, 0))
        x += panel.width + gap
    outpath.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(outpath)


def save_contact_sheet(paths: list[str], outpath: Path) -> None:
    panels = [Image.open(path).convert("RGB") for path in paths]
    if not panels:
        return
    cols = 2
    gap = 26
    cell_w = max(panel.width for panel in panels)
    cell_h = max(panel.height for panel in panels)
    rows = (len(panels) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w + (cols - 1) * gap, rows * cell_h + (rows - 1) * gap), "white")
    for idx, panel in enumerate(panels):
        x = (idx % cols) * (cell_w + gap)
        y = (idx // cols) * (cell_h + gap)
        sheet.paste(panel, (x, y))
    outpath.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(outpath)


def finalize(args: argparse.Namespace) -> None:
    outdir = args.outdir.resolve()
    samples_payload = load_json(outdir / "tables/selected_2048_samples.json")
    srcwin0022_run_path = outdir / "hard4_run/closed_loop_results_merged_replaced_sample03_srcwin0022.json"
    srcwin0103_run_path = outdir / "hard4_run/closed_loop_results_merged_replaced_sample03_srcwin0103.json"
    replaced_run_path = outdir / "hard4_run/closed_loop_results_merged_replaced_sample03.json"
    merged_run_path = outdir / "hard4_run/closed_loop_results_merged.json"
    run_path = (
        srcwin0022_run_path
        if srcwin0022_run_path.exists()
        else srcwin0103_run_path
        if srcwin0103_run_path.exists()
        else replaced_run_path
        if replaced_run_path.exists()
        else merged_run_path
        if merged_run_path.exists()
        else outdir / "hard4_run/closed_loop_results.json"
    )
    srcwin0022_writeback_path = outdir / "hard4_writeback_replaced_sample03_srcwin0022/canvas/rgb_canvas.png"
    srcwin0103_writeback_path = outdir / "hard4_writeback_replaced_sample03_srcwin0103/canvas/rgb_canvas.png"
    replaced_writeback_path = outdir / "hard4_writeback_replaced_sample03/canvas/rgb_canvas.png"
    merged_writeback_path = outdir / "hard4_writeback_merged/canvas/rgb_canvas.png"
    writeback_path = (
        srcwin0022_writeback_path
        if srcwin0022_writeback_path.exists()
        else srcwin0103_writeback_path
        if srcwin0103_writeback_path.exists()
        else replaced_writeback_path
        if replaced_writeback_path.exists()
        else merged_writeback_path
        if merged_writeback_path.exists()
        else outdir / "hard4_writeback/canvas/rgb_canvas.png"
    )
    if not run_path.exists():
        raise FileNotFoundError(f"missing hard run results: {run_path}")
    run = load_json(run_path)
    writeback = Image.open(writeback_path).convert("RGB") if writeback_path.exists() else None

    hard_dir = outdir / "crops/hard_2x2_raw_stitch"
    masked_dir = outdir / "crops/hard_stage2_masked_writeback"
    panels_dir = outdir / "panels"
    hard_dir.mkdir(parents=True, exist_ok=True)
    masked_dir.mkdir(parents=True, exist_ok=True)
    panel_paths = []

    for sample_index, sample in enumerate(samples_payload["samples"]):
        x0, y0, x1, y1 = map(int, sample["box"])
        stem = f"sample{sample_index:02d}_srcwin{sample['source_window_index']:04d}_r{y0:05d}_{y1:05d}_c{x0:05d}_{x1:05d}"
        original = Image.open(outdir / f"crops/original/{stem}_original_raw_2048.png").convert("RGB")
        sliding = Image.open(outdir / f"crops/sliding_completed/{stem}_sliding_completed_2048.png").convert("RGB")
        hard = hard_stitch_for_sample(run, sample_index)
        hard_path = hard_dir / f"{stem}_hard_2x2_raw_stitch_2048.png"
        hard.save(hard_path)

        images = [
            ("Original", original),
            ("Sliding Window", sliding),
            ("Hard 2x2", hard),
        ]
        if writeback is not None:
            masked = writeback.crop((x0, y0, x1, y1))
            masked_path = masked_dir / f"{stem}_hard_stage2_masked_writeback_2048.png"
            masked.save(masked_path)
        panel_path = panels_dir / f"{stem}_comparison_panel.png"
        make_panel(images, panel_path)
        panel_paths.append(str(panel_path.resolve()))

    contact_sheet = outdir / "sliding_vs_hard_2048_contact_sheet.png"
    save_contact_sheet(panel_paths, contact_sheet)

    summary = {
        "method": "For each selected 2048 crop: compare original raw crop, current sliding-window completed crop, and hard 2x2 baseline made by pasting the four reviewer-accepted 1024 raw outputs. Masked Stage 2 writeback crop is also saved when available.",
        "run_results": str(run_path.resolve()),
        "hard_completed": sum(1 for tile in run.get("tiles", []) if tile.get("status") == "completed"),
        "hard_total": len(run.get("tiles", [])),
        "panels": panel_paths,
        "contact_sheet": str(contact_sheet.resolve()),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> int:
    args = parse_args()
    if args.mode == "prepare":
        prepare(args)
    else:
        finalize(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
