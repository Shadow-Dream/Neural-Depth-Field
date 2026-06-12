#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


WORKSPACE = Path(__file__).resolve().parents[3]
DEFAULT_RGB = WORKSPACE / (
    "outputs/birmingham/stage3/develop/"
    "single_window_river_win0356_manual_rgb_completion_v1/"
    "win0356_manual_completed_rgb_raw_on_final_writeback_mask.png"
)
DEFAULT_SAM3_MASK = WORKSPACE / (
    "outputs/birmingham/stage3/develop/"
    "single_window_river_win0356_sam3_water_v1/"
    "win0356_sam3_best_water_mask.png"
)
DEFAULT_STAGE1_MASK = WORKSPACE / (
    "outputs/birmingham/stage3/develop/"
    "single_window_river_win0356_inputs_v1/"
    "win0356_river_mask_hole_filled.png"
)
DEFAULT_OUT_DIR = WORKSPACE / (
    "outputs/birmingham/stage3/develop/"
    "single_window_river_win0356_sam3_water_fill_holes_v1"
)
DEFAULT_THRESHOLDS = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
DEFAULT_CLOSE_RADII = (1, 2, 3, 4, 5, 7)


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    out[mask] = out[mask] * 0.35 + np.array(color, dtype=np.float32) * 0.65
    return np.clip(out, 0, 255).astype(np.uint8)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    if union == 0:
        return 0.0
    return float((a & b).sum() / union)


def find_nonriver_components(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, int | bool]]]:
    nonriver = (~mask).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(nonriver, connectivity=8)
    h, w = mask.shape
    records: list[dict[str, int | bool]] = []
    for label in range(1, n_labels):
        x, y, bw, bh, area = [int(v) for v in stats[label]]
        touches_border = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        records.append(
            {
                "label": label,
                "area": area,
                "x": x,
                "y": y,
                "w": bw,
                "h": bh,
                "touches_border": touches_border,
            }
        )
    records.sort(key=lambda item: int(item["area"]))
    return labels, stats, np.array([r["label"] for r in records], dtype=np.int32), records


def build_filled_mask(
    mask: np.ndarray,
    labels: np.ndarray,
    component_records: list[dict[str, int | bool]],
    *,
    max_area: int,
    include_border_small: bool,
) -> tuple[np.ndarray, list[int]]:
    fill_labels = [
        int(r["label"])
        for r in component_records
        if int(r["area"]) <= max_area and (include_border_small or not bool(r["touches_border"]))
    ]
    if not fill_labels:
        return mask.copy(), []
    fill = np.isin(labels, np.array(fill_labels, dtype=labels.dtype))
    return mask | fill, fill_labels


def close_mask(mask: np.ndarray, *, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    size = radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return closed.astype(bool)


def make_panel(arr: np.ndarray, label: str, *, size: int = 384) -> Image.Image:
    im = Image.fromarray(arr).resize((size, size), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, size - 1, 28), fill=(0, 0, 0))
    draw.text((8, 8), label, fill=(255, 255, 255))
    return im


def save_main_review(
    *,
    rgb: np.ndarray,
    original_mask: np.ndarray,
    filled_mask: np.ndarray,
    stage1_mask: np.ndarray | None,
    out_path: Path,
    label: str,
) -> None:
    filled_only = filled_mask & ~original_mask
    compare = np.zeros((*original_mask.shape, 3), dtype=np.uint8)
    compare[original_mask] = [255, 220, 0]
    compare[filled_only] = [255, 80, 255]
    if stage1_mask is not None:
        compare[stage1_mask] = [0, 150, 255]
        compare[stage1_mask & filled_mask] = [0, 255, 150]
        compare[filled_only] = [255, 80, 255]

    panels = [
        make_panel(rgb, "manual RGB input"),
        make_panel(overlay_mask(rgb, original_mask, (255, 220, 0)), "SAM3 original"),
        make_panel(overlay_mask(rgb, filled_mask, (255, 220, 0)), f"filled {label}"),
        make_panel(overlay_mask(rgb, filled_only, (255, 80, 255)), "filled pixels only"),
        make_panel(compare, "compare: Stage1 blue, SAM3 yellow/green, fill magenta"),
        make_panel((filled_mask.astype(np.uint8) * 255).repeat(3).reshape((*filled_mask.shape, 3)), "filled binary mask"),
    ]
    sheet = Image.new("RGB", (384 * 3, 384 * 2), (0, 0, 0))
    for idx, panel in enumerate(panels):
        sheet.paste(panel, ((idx % 3) * 384, (idx // 3) * 384))
    sheet.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fill small non-river connected components inside the SAM3 win0356 river mask.")
    parser.add_argument("--rgb", type=Path, default=DEFAULT_RGB)
    parser.add_argument("--sam3-mask", type=Path, default=DEFAULT_SAM3_MASK)
    parser.add_argument("--stage1-mask", type=Path, default=DEFAULT_STAGE1_MASK)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--threshold", type=int, action="append", default=None)
    parser.add_argument("--recommended-threshold", type=int, default=1024)
    parser.add_argument("--close-radius", type=int, action="append", default=None)
    parser.add_argument("--recommended-close-radius", type=int, default=3)
    parser.add_argument("--include-border-small", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rgb = np.array(Image.open(args.rgb).convert("RGB"))
    mask = np.array(Image.open(args.sam3_mask).convert("L")) > 0
    stage1_mask = np.array(Image.open(args.stage1_mask).convert("L")) > 0 if args.stage1_mask.exists() else None
    thresholds = tuple(args.threshold) if args.threshold else DEFAULT_THRESHOLDS
    close_radii = tuple(args.close_radius) if args.close_radius else DEFAULT_CLOSE_RADII

    labels, _stats, _label_order, component_records = find_nonriver_components(mask)
    output_records: list[dict[str, object]] = []
    recommended_mask: np.ndarray | None = None
    recommended_record: dict[str, object] | None = None

    for threshold in thresholds:
        filled, fill_labels = build_filled_mask(
            mask,
            labels,
            component_records,
            max_area=threshold,
            include_border_small=args.include_border_small,
        )
        filled_only = filled & ~mask
        prefix = f"area_le_{threshold:05d}"
        mask_path = args.out_dir / f"win0356_sam3_water_filled_{prefix}.png"
        overlay_path = args.out_dir / f"win0356_sam3_water_filled_{prefix}_overlay.png"
        filled_only_path = args.out_dir / f"win0356_sam3_water_filled_{prefix}_added_pixels.png"
        Image.fromarray((filled.astype(np.uint8) * 255)).save(mask_path)
        Image.fromarray(overlay_mask(rgb, filled, (255, 220, 0))).save(overlay_path)
        Image.fromarray((filled_only.astype(np.uint8) * 255)).save(filled_only_path)

        record: dict[str, object] = {
            "threshold_area_le": threshold,
            "filled_component_count": len(fill_labels),
            "filled_pixels": int(filled_only.sum()),
            "final_mask_pixels": int(filled.sum()),
            "mask": str(mask_path),
            "overlay": str(overlay_path),
            "added_pixels_mask": str(filled_only_path),
            "filled_component_labels": fill_labels,
        }
        if stage1_mask is not None:
            record["iou_with_stage1_water"] = iou(filled, stage1_mask)
            record["overlap_with_stage1_water_pixels"] = int((filled & stage1_mask).sum())
            record["extra_vs_stage1_water_pixels"] = int((filled & ~stage1_mask).sum())
            record["missed_stage1_water_pixels"] = int((stage1_mask & ~filled).sum())
        output_records.append(record)

        if threshold == args.recommended_threshold:
            recommended_mask = filled
            recommended_record = record

    close_output_records: list[dict[str, object]] = []
    close_recommended_mask: np.ndarray | None = None
    close_recommended_record: dict[str, object] | None = None
    for radius in close_radii:
        closed = close_mask(mask, radius=radius)
        closed_labels, _closed_stats, _closed_label_order, closed_component_records = find_nonriver_components(closed)
        closed_filled, fill_labels = build_filled_mask(
            closed,
            closed_labels,
            closed_component_records,
            max_area=args.recommended_threshold,
            include_border_small=args.include_border_small,
        )
        added = closed_filled & ~mask
        prefix = f"close_r{radius:02d}_area_le_{args.recommended_threshold:05d}"
        mask_path = args.out_dir / f"win0356_sam3_water_filled_{prefix}.png"
        overlay_path = args.out_dir / f"win0356_sam3_water_filled_{prefix}_overlay.png"
        added_path = args.out_dir / f"win0356_sam3_water_filled_{prefix}_added_pixels.png"
        Image.fromarray((closed_filled.astype(np.uint8) * 255)).save(mask_path)
        Image.fromarray(overlay_mask(rgb, closed_filled, (255, 220, 0))).save(overlay_path)
        Image.fromarray((added.astype(np.uint8) * 255)).save(added_path)
        record = {
            "close_radius": radius,
            "hole_fill_threshold_area_le": args.recommended_threshold,
            "closed_added_pixels": int((closed & ~mask).sum()),
            "final_added_pixels": int(added.sum()),
            "final_mask_pixels": int(closed_filled.sum()),
            "post_close_filled_component_count": len(fill_labels),
            "post_close_filled_component_labels": fill_labels,
            "mask": str(mask_path),
            "overlay": str(overlay_path),
            "added_pixels_mask": str(added_path),
        }
        if stage1_mask is not None:
            record["iou_with_stage1_water"] = iou(closed_filled, stage1_mask)
            record["overlap_with_stage1_water_pixels"] = int((closed_filled & stage1_mask).sum())
            record["extra_vs_stage1_water_pixels"] = int((closed_filled & ~stage1_mask).sum())
            record["missed_stage1_water_pixels"] = int((stage1_mask & ~closed_filled).sum())
        close_output_records.append(record)
        if radius == args.recommended_close_radius:
            close_recommended_mask = closed_filled
            close_recommended_record = record

    if recommended_mask is None:
        recommended_threshold = thresholds[len(thresholds) // 2]
        recommended_mask, fill_labels = build_filled_mask(
            mask,
            labels,
            component_records,
            max_area=recommended_threshold,
            include_border_small=args.include_border_small,
        )
        recommended_record = {
            "threshold_area_le": recommended_threshold,
            "filled_component_count": len(fill_labels),
            "filled_pixels": int((recommended_mask & ~mask).sum()),
        }

    if close_recommended_mask is not None and close_recommended_record is not None:
        recommended_mask = close_recommended_mask
        recommended_record = close_recommended_record

    review_path = args.out_dir / "win0356_sam3_water_fill_holes_review_sheet.png"
    save_main_review(
        rgb=rgb,
        original_mask=mask,
        filled_mask=recommended_mask,
        stage1_mask=stage1_mask,
        out_path=review_path,
        label=(
            f"close r={recommended_record['close_radius']}, area<={recommended_record['hole_fill_threshold_area_le']}"
            if "close_radius" in recommended_record
            else f"area<={recommended_record['threshold_area_le']}"
        ),
    )

    summary = {
        "method": "Invert SAM3 river mask, label non-river connected components, and fill small components as river.",
        "input_rgb": str(args.rgb),
        "input_sam3_mask": str(args.sam3_mask),
        "stage1_reference_mask": str(args.stage1_mask) if args.stage1_mask.exists() else None,
        "include_border_small": bool(args.include_border_small),
        "original_sam3_pixels": int(mask.sum()),
        "nonriver_component_count": len(component_records),
        "nonriver_components_smallest_50": component_records[:50],
        "nonriver_components_largest_20": sorted(component_records, key=lambda item: int(item["area"]), reverse=True)[:20],
        "recommended": recommended_record,
        "review_sheet": str(review_path),
        "threshold_outputs": output_records,
        "close_then_fill_outputs": close_output_records,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"review_sheet": str(review_path), "recommended": recommended_record}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
