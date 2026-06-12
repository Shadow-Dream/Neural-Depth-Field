#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/birmingham/report_figures/stage2_report_artifacts_v1"

RAW_GLOBAL = ROOT / "outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/rgb/original_canvas.png"
COMPLETED_GLOBAL = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
STAGE1_RIVER_OVERLAY = ROOT / "outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/overlay/river_hole_filled_overlay_max2400.png"
STAGE3_RIVER_TWO_PANEL_DIR = ROOT / "outputs/birmingham/stage3/11_water_sam3_masks_stage2_completed_v1/two_panel"
LAND_STATE = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1/state.json"
SEA_STATE = ROOT / "outputs/birmingham/stage2/develop/sea_outer_bfs_loop_mainline_v1/state.json"
ESTUARY_ROWS = ROOT / "outputs/birmingham/stage2/develop/estuary_bfs_clusters_v1/tables/center_river_windows.json"
RIVER_RUN_FILES = [
    ROOT / "outputs/birmingham/stage2/develop/batch0_rerun_context_stability_nb2_run_v1/closed_loop_results.json",
    ROOT / "outputs/birmingham/stage2/develop/next_round_batch_run_center_only_current_v1/closed_loop_results.json",
    ROOT / "outputs/birmingham/stage2/legacy/archive_after_final_center_only_mainline_20260524/next_round_batch_run_center_only_v2/closed_loop_results.json",
    ROOT / "outputs/birmingham/stage2/legacy/archive_after_final_center_only_mainline_20260524/next_round_batch_run_center_only_v3/closed_loop_results.json",
    ROOT / "outputs/birmingham/stage2/legacy/archive_after_final_center_only_mainline_20260524/next_round_batch_run_center_only_v4/closed_loop_results.json",
    ROOT / "outputs/birmingham/stage2/legacy/archive_after_final_center_only_mainline_20260524/next_round_batch_run_center_only_v5/closed_loop_results.json",
    ROOT / "outputs/birmingham/stage2/legacy/archive_after_final_center_only_mainline_20260524/next_round_batch_run_center_only_v6/closed_loop_results.json",
    ROOT / "outputs/birmingham/stage2/legacy/archive_after_final_center_only_mainline_20260524/next_round_batch_run_center_only_v7/closed_loop_results.json",
    ROOT / "outputs/birmingham/stage2/legacy/archive_after_final_center_only_mainline_20260524/next_round_batch_run_center_only_v8_retry106/closed_loop_results.json",
]

TYPES = ("land", "sea", "estuary", "river")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def font(size: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def label_image(image: Image.Image, text: str, *, width: int | None = None, header: int = 34) -> Image.Image:
    if width is not None and image.width != width:
        height = max(1, round(image.height * width / image.width))
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (image.width, image.height + header), "white")
    canvas.paste(image.convert("RGB"), (0, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 9), text, fill="black", font=font(18))
    return canvas


def open_thumb(path: Path, *, max_width: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    if image.width > max_width:
        height = max(1, round(image.height * max_width / image.width))
        image = image.resize((max_width, height), Image.Resampling.LANCZOS)
    return image


def save_grid(images: list[Image.Image], out_path: Path, *, cols: int, background: str = "white") -> None:
    rows = math.ceil(len(images) / cols)
    cell_w = max(image.width for image in images)
    cell_h = max(image.height for image in images)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), background)
    for index, image in enumerate(images):
        x = (index % cols) * cell_w
        y = (index // cols) * cell_h
        sheet.paste(image, (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def get_window_index(tile: dict) -> int:
    selected = tile.get("selected_candidate") or {}
    review = selected.get("screening_review") or {}
    if "window_index" in review:
        return int(review["window_index"])
    for wave in tile.get("waves") or []:
        for candidate in wave.get("candidates") or []:
            if "window_index" in candidate:
                return int(candidate["window_index"])
    raise KeyError(f"missing window_index for tile {tile.get('name')}")


def get_selected_candidate_index(tile: dict) -> int | None:
    selected = tile.get("selected_candidate")
    if not selected:
        return None
    value = selected.get("candidate_index")
    if value is None:
        return None
    return int(value)


def iter_state_run_files(path: Path) -> list[Path]:
    data = load_json(path)
    run_files: list[Path] = []
    for round_record in data.get("rounds") or []:
        run_results = round_record.get("run_results")
        if run_results:
            run_files.append(Path(run_results))
    return run_files


def aggregate_branch(run_files: list[Path], tile_type: str, stats: dict[str, dict[str, int]]) -> None:
    seen: set[int] = set()
    for run_file in run_files:
        data = load_json(run_file)
        for tile in data.get("tiles") or []:
            window_index = get_window_index(tile)
            if window_index in seen:
                continue
            seen.add(window_index)
            candidate_index = get_selected_candidate_index(tile)
            stats[tile_type]["total"] += 1
            if candidate_index == 0:
                stats[tile_type]["no_reviewer_pass"] += 1
            if candidate_index is not None and candidate_index <= 2:
                stats[tile_type]["with_reviewer_pass"] += 1


def aggregate_river_estuary(stats: dict[str, dict[str, int]]) -> None:
    estuary_rows = load_json(ESTUARY_ROWS)
    estuary_by_index = {
        int(row["window_index"]): bool(row.get("is_estuary", False))
        for row in estuary_rows
    }
    seen: set[int] = set()
    for run_file in RIVER_RUN_FILES:
        data = load_json(run_file)
        for tile in data.get("tiles") or []:
            window_index = get_window_index(tile)
            if window_index in seen:
                continue
            seen.add(window_index)
            tile_type = "estuary" if estuary_by_index.get(window_index, False) else "river"
            candidate_index = get_selected_candidate_index(tile)
            stats[tile_type]["total"] += 1
            if candidate_index == 0:
                stats[tile_type]["no_reviewer_pass"] += 1
            if candidate_index is not None and candidate_index <= 2:
                stats[tile_type]["with_reviewer_pass"] += 1


def write_stats(stats: dict[str, dict[str, int]]) -> dict[str, dict[str, float | int]]:
    rows = []
    summary: dict[str, dict[str, float | int]] = {}
    for tile_type in TYPES:
        total = stats[tile_type]["total"]
        no_reviewer = stats[tile_type]["no_reviewer_pass"]
        with_reviewer = stats[tile_type]["with_reviewer_pass"]
        row = {
            "tile_type": tile_type,
            "total": total,
            "no_reviewer_pass": no_reviewer,
            "no_reviewer_rate": (no_reviewer / total) if total else 0.0,
            "with_reviewer_pass": with_reviewer,
            "with_reviewer_rate": (with_reviewer / total) if total else 0.0,
        }
        rows.append(row)
        summary[tile_type] = row
    csv_path = OUT / "tables/stage2_reviewer_success_rates.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path = OUT / "tables/stage2_reviewer_success_rates.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def build_global_figure() -> None:
    raw = label_image(open_thumb(RAW_GLOBAL, max_width=2200), "Birmingham Raw Global RGB", header=40)
    completed = label_image(open_thumb(COMPLETED_GLOBAL, max_width=2200), "Birmingham Completed Global RGB", header=40)
    save_grid([raw, completed], OUT / "figures/01_global_raw_vs_completed.png", cols=2)


def build_river_figures() -> None:
    stage1 = label_image(Image.open(STAGE1_RIVER_OVERLAY).convert("RGB"), "Stage 1 Global River Detection", header=40)
    stage1.save(OUT / "figures/02_stage1_river_detection.png")

    two_panels = sorted(STAGE3_RIVER_TWO_PANEL_DIR.glob("river_*_rgb_sam3_river_overlay_two_panel.png"))
    river_images = []
    for path in two_panels:
        stem = path.name.replace("_rgb_sam3_river_overlay_two_panel.png", "")
        river_images.append(label_image(Image.open(path).convert("RGB"), stem, width=440, header=30))
    save_grid(river_images, OUT / "figures/03_stage3_generated_river_sam3_contact_sheet.png", cols=4)


def build_stats_figure(summary: dict[str, dict[str, float | int]]) -> None:
    width = 1800
    height = 1000
    margin_left = 140
    margin_right = 80
    margin_top = 120
    margin_bottom = 140
    chart_w = width - margin_left - margin_right
    chart_h = height - margin_top - margin_bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = font(28)
    axis_font = font(20)
    small_font = font(18)

    draw.text((margin_left, 40), "Stage 2 Success Rate With and Without Reviewer", fill="black", font=title_font)
    x0 = margin_left
    y0 = margin_top
    x1 = margin_left
    y1 = margin_top + chart_h
    x2 = margin_left + chart_w
    draw.line((x1, y0, x1, y1), fill="black", width=3)
    draw.line((x1, y1, x2, y1), fill="black", width=3)

    for tick in range(0, 101, 20):
        y = y1 - round(chart_h * tick / 100.0)
        draw.line((x1 - 8, y, x1, y), fill="black", width=2)
        draw.text((40, y - 10), f"{tick}%", fill="black", font=small_font)

    colors = {"no_reviewer": (220, 120, 120), "with_reviewer": (90, 150, 230)}
    group_w = chart_w / len(TYPES)
    bar_w = group_w * 0.24
    for index, tile_type in enumerate(TYPES):
        center = x1 + group_w * (index + 0.5)
        no_rate = float(summary[tile_type]["no_reviewer_rate"])
        with_rate = float(summary[tile_type]["with_reviewer_rate"])
        total = int(summary[tile_type]["total"])
        for offset, key in [(-bar_w * 0.7, "no_reviewer"), (bar_w * 0.7, "with_reviewer")]:
            rate = no_rate if key == "no_reviewer" else with_rate
            bar_height = round(chart_h * rate)
            left = round(center + offset - bar_w / 2)
            right = round(center + offset + bar_w / 2)
            top = y1 - bar_height
            draw.rectangle((left, top, right, y1), fill=colors[key], outline="black", width=2)
            draw.text((left - 8, top - 28), f"{rate * 100:.1f}%", fill="black", font=small_font)
        draw.text((round(center - 34), y1 + 18), tile_type, fill="black", font=axis_font)
        draw.text((round(center - 28), y1 + 50), f"n={total}", fill="black", font=small_font)

    legend_y = height - 70
    draw.rectangle((margin_left, legend_y, margin_left + 24, legend_y + 24), fill=colors["no_reviewer"], outline="black")
    draw.text((margin_left + 36, legend_y + 1), "No reviewer: accepted at cand00", fill="black", font=small_font)
    draw.rectangle((margin_left + 430, legend_y, margin_left + 454, legend_y + 24), fill=colors["with_reviewer"], outline="black")
    draw.text((margin_left + 466, legend_y + 1), "With reviewer: accepted by cand02", fill="black", font=small_font)

    out_path = OUT / "figures/04_stage2_reviewer_success_rates.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    build_global_figure()
    build_river_figures()
    stats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    aggregate_branch(iter_state_run_files(LAND_STATE), "land", stats)
    aggregate_branch(iter_state_run_files(SEA_STATE), "sea", stats)
    aggregate_river_estuary(stats)
    summary = write_stats(stats)
    build_stats_figure(summary)
    print(json.dumps({"outdir": str(OUT), "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
