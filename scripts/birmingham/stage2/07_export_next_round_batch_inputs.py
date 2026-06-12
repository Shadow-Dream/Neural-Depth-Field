#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter, ImageFont


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav")
WORKSPACE = ROOT / "generation_workspace"
BASE_STAGE1 = WORKSPACE / "outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1"
SEA_PATH = BASE_STAGE1 / "mask/boundary_outside_mask.png"
RIVER_PATH = BASE_STAGE1 / "mask/river_mask_hole_filled.png"
RIVER_CORE_PATH = BASE_STAGE1 / "mask/river_mask_eroded_core.png"
SELECTED_BATCH_PATH = WORKSPACE / "outputs/birmingham/stage2/develop/next_round_river_batch_v1/tables/selected_batch.json"
WINDOW_TYPE_LABELS_PATH = WORKSPACE / "outputs/birmingham/stage2/develop/batch9_all_closed_loop_input_v1/tables/window_tile_type_labels.json"
DEFAULT_OUTDIR = WORKSPACE / "outputs/birmingham/stage2/develop/next_round_batch_inputs_center_only_current_v1"
LAND_PROMPT_PATH = WORKSPACE / "assets/stage2/nb2_prompts/prompt_magenta_land_v1.txt"

TILE_SIZE = 1024
WINDOW_KNN_KERNEL_SIZE = 5
WINDOW_KNN_K = 5
SEA_SIDE_PAD_PX = 32
MAGENTA = np.array([255, 0, 255], dtype=np.uint8)
BLUE = np.array([0, 120, 255], dtype=np.float32)
GREEN = np.array([0, 235, 110], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export next-round 1K batch inputs from a previously written-back canvas.")
    parser.add_argument("--canvas-root", type=Path, required=True, help="Canvas root containing rgb_canvas.png and invalid_mask.png.")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--selected-batch-json", type=Path, default=SELECTED_BATCH_PATH)
    parser.add_argument("--window-type-labels-json", type=Path, default=WINDOW_TYPE_LABELS_PATH)
    parser.add_argument(
        "--force-tile-type",
        choices=("land", "river", "sea", "estuary"),
        default=None,
        help="Override exported manifest tile_type and mask semantics for every selected window.",
    )
    parser.add_argument(
        "--force-prompt-path",
        type=Path,
        default=None,
        help="Override exported prompt_path for every selected window.",
    )
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def add_label(im: Image.Image, text: str, size: int = 15) -> Image.Image:
    f = font(size)
    im = im.convert("RGB")
    out = Image.new("RGB", (im.width, im.height + 32), "white")
    out.paste(im, (0, 32))
    ImageDraw.Draw(out).text((8, 8), text, fill=(0, 0, 0), font=f)
    return out


def thumb(im: Image.Image, width: int = 260) -> Image.Image:
    return im.resize((width, round(im.height * width / im.width)), Image.Resampling.LANCZOS)


def binary_dilation_square(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    if iterations <= 0:
        return mask.copy()
    kernel_size = iterations * 2 + 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1) > 0


def binary_dilation_square_pil(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    im = Image.fromarray(mask.astype(np.uint8) * 255, "L")
    for _ in range(iterations):
        im = im.filter(ImageFilter.MaxFilter(3))
    return np.asarray(im) > 127


def make_knn_fill_mask(valid: np.ndarray, invalid: np.ndarray, kernel_size: int) -> np.ndarray:
    radius = kernel_size // 2
    candidate_support = binary_dilation_square(valid, iterations=radius)
    return candidate_support & invalid


def fill_from_local_knn(rgb: np.ndarray, valid: np.ndarray, fill_mask: np.ndarray, kernel_size: int, knn_k: int) -> np.ndarray:
    filled = rgb.copy()
    ys, xs = np.nonzero(fill_mask)
    if len(ys) == 0:
        return filled
    height, width = valid.shape
    radius = kernel_size // 2
    offsets: list[tuple[int, int, int]] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            offsets.append((dy * dy + dx * dx, dy, dx))
    offsets.sort()
    count = np.zeros(len(ys), dtype=np.int16)
    weight_sum = np.zeros(len(ys), dtype=np.float32)
    rgb_sum = np.zeros((len(ys), 3), dtype=np.float32)
    for dist2, dy, dx in offsets:
        if int((count < knn_k).sum()) == 0:
            break
        sy = ys + dy
        sx = xs + dx
        inside = (sy >= 0) & (sy < height) & (sx >= 0) & (sx < width)
        active = inside & (count < knn_k)
        if not np.any(active):
            continue
        supported = active.copy()
        supported[active] = valid[sy[active], sx[active]]
        if not np.any(supported):
            continue
        weight = 1.0 / max(float(dist2), 1.0)
        rgb_sum[supported] += rgb[sy[supported], sx[supported]].astype(np.float32) * weight
        weight_sum[supported] += weight
        count[supported] += 1
    filled_values = np.clip(rgb_sum / weight_sum[:, None], 0, 255).astype(np.uint8)
    filled[ys, xs] = filled_values
    return filled


def apply_window_knn_then_dilate(rgb_arr: np.ndarray, invalid: np.ndarray) -> dict[str, np.ndarray]:
    valid = ~invalid
    radius = WINDOW_KNN_KERNEL_SIZE // 2
    knn_fill_mask = make_knn_fill_mask(valid, invalid, WINDOW_KNN_KERNEL_SIZE)
    invalid_after_knn = invalid & (~knn_fill_mask)
    remaining_invalid = binary_dilation_square(invalid_after_knn, iterations=radius)
    small_holes = knn_fill_mask & (~remaining_invalid)
    knn_candidate_rgb = fill_from_local_knn(rgb_arr, valid, knn_fill_mask, WINDOW_KNN_KERNEL_SIZE, WINDOW_KNN_K)
    prefilled_rgb = rgb_arr.copy()
    prefilled_rgb[small_holes] = knn_candidate_rgb[small_holes]
    return {
        "rgb": prefilled_rgb,
        "remaining_invalid": remaining_invalid,
        "small_holes": small_holes,
        "knn_candidate_mask": knn_fill_mask,
        "rejected_knn_candidates": knn_fill_mask & (~small_holes),
    }


def is_river_visible_window(label: dict) -> bool:
    tile_type = str(label.get("tile_type", "")).lower()
    return bool(label.get("center_river_window")) or tile_type in {"river", "estuary"}


def make_base_invalid_mask(invalid: np.ndarray) -> np.ndarray:
    return binary_dilation_square(invalid, iterations=3)


def make_visual_mask_for_tile_type(tile_type: str, invalid: np.ndarray, sea: np.ndarray) -> np.ndarray:
    dilated = make_base_invalid_mask(invalid)
    if tile_type in {"sea", "estuary"}:
        sea_pad = sea & binary_dilation_square(invalid, iterations=SEA_SIDE_PAD_PX)
        return dilated | sea_pad
    return dilated


def make_writeback_mask_for_tile_type(tile_type: str, invalid: np.ndarray, sea: np.ndarray) -> np.ndarray:
    dilated = make_base_invalid_mask(invalid)
    if tile_type in {"sea", "estuary"}:
        sea_pad = sea & binary_dilation_square(invalid, iterations=SEA_SIDE_PAD_PX)
        return dilated | sea_pad
    return dilated


def make_mask_for_tile_type_from_full_sea_pad(
    tile_type: str,
    invalid: np.ndarray,
    full_sea_pad_crop: np.ndarray,
) -> np.ndarray:
    dilated = make_base_invalid_mask(invalid)
    if tile_type in {"sea", "estuary"}:
        return dilated | full_sea_pad_crop
    return dilated


def make_overlay(rgb_arr: np.ndarray, invalid: np.ndarray, visual_mask: np.ndarray, sea: np.ndarray, river: np.ndarray, river_core: np.ndarray) -> Image.Image:
    overlay = rgb_arr.astype(np.float32)
    overlay[sea] = overlay[sea] * 0.40 + BLUE * 0.60
    overlay[river] = overlay[river] * 0.35 + GREEN * 0.65
    overlay[river_core] = overlay[river_core] * 0.25 + np.array([255, 255, 0], dtype=np.float32) * 0.75
    overlay[visual_mask] = np.array([255, 0, 255], dtype=np.float32)
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), "RGB")


def main() -> int:
    args = parse_args()
    outdir = args.outdir.resolve()
    if args.clean and outdir.exists():
        shutil.rmtree(outdir)
    crops_dir = outdir / "crops"
    masks_dir = outdir / "masks"
    inputs_dir = outdir / "inputs"
    review_dir = outdir / "review"
    tables_dir = outdir / "tables"
    for d in (crops_dir, masks_dir, inputs_dir, review_dir, tables_dir):
        d.mkdir(parents=True, exist_ok=True)

    rgb_canvas = Image.open(args.canvas_root / "rgb_canvas.png").convert("RGB")
    invalid_canvas = Image.open(args.canvas_root / "invalid_mask.png").convert("L")
    mask_root = args.canvas_root.parent / "masks"
    replaced_river_path = mask_root / "replaced_river_mask.png"
    river_context_only_path = mask_root / "outside_sam_blended_mask.png"
    replaced_river_canvas = Image.open(replaced_river_path).convert("L") if replaced_river_path.exists() else None
    river_context_only_canvas = Image.open(river_context_only_path).convert("L") if river_context_only_path.exists() else None
    sea_im = Image.open(SEA_PATH).convert("L")
    river_im = Image.open(RIVER_PATH).convert("L")
    river_core_im = Image.open(RIVER_CORE_PATH).convert("L")
    full_invalid = np.asarray(invalid_canvas) > 127
    full_sea = np.asarray(sea_im) > 127
    full_sea_pad32 = full_sea & binary_dilation_square(full_invalid, iterations=SEA_SIDE_PAD_PX)

    batch = json.loads(args.selected_batch_json.read_text(encoding="utf-8"))
    labels = json.loads(args.window_type_labels_json.read_text(encoding="utf-8"))["labels"]
    labels_by_idx = {int(item["window_index"]): item for item in labels}

    selected_rows: list[dict] = []
    review_rows: list[Image.Image] = []

    for batch_order, item in enumerate(batch["windows"]):
        idx = int(item["window_index"])
        label = labels_by_idx[idx]
        x0, y0, x1, y1 = map(int, (item["x0"], item["y0"], item["x1"], item["y1"]))
        stem = f"round_next_{batch_order:02d}_win{idx:04d}_r{y0:05d}_{y1:05d}_c{x0:05d}_{x1:05d}"

        rgb_crop = rgb_canvas.crop((x0, y0, x1, y1)).convert("RGB")
        rgb_arr = np.asarray(rgb_crop)
        stored_invalid = np.asarray(invalid_canvas.crop((x0, y0, x1, y1)).convert("L")) > 127
        replaced_river = (
            np.asarray(replaced_river_canvas.crop((x0, y0, x1, y1)).convert("L")) > 127
            if replaced_river_canvas is not None
            else np.zeros_like(stored_invalid)
        )
        river_context_only = (
            np.asarray(river_context_only_canvas.crop((x0, y0, x1, y1)).convert("L")) > 127
            if river_context_only_canvas is not None
            else np.zeros_like(stored_invalid)
        )
        original_tile_type = str(label["tile_type"]).lower()
        tile_type = str(args.force_tile_type or original_tile_type).lower()
        prompt_path = str((args.force_prompt_path or Path(label["prompt_path"])).resolve())
        effective_label = dict(label)
        effective_label["tile_type"] = tile_type
        river_visible = is_river_visible_window(effective_label)
        if river_visible:
            invalid = stored_invalid & (~replaced_river)
        else:
            invalid = stored_invalid | river_context_only
        sea = np.asarray(sea_im.crop((x0, y0, x1, y1))) > 127
        sea_pad32 = full_sea_pad32[y0:y1, x0:x1]
        river = np.asarray(river_im.crop((x0, y0, x1, y1))) > 127
        river_core = np.asarray(river_core_im.crop((x0, y0, x1, y1))) > 127

        window_knn = apply_window_knn_then_dilate(rgb_arr, invalid)
        local_rgb = window_knn["rgb"]
        remaining_invalid = window_knn["remaining_invalid"]
        visual_mask = make_mask_for_tile_type_from_full_sea_pad(tile_type, remaining_invalid, sea_pad32)
        writeback_mask = make_mask_for_tile_type_from_full_sea_pad(tile_type, remaining_invalid, sea_pad32)

        magenta = local_rgb.copy()
        magenta[visual_mask] = MAGENTA

        center_xyxy = tuple(label["center_xyxy_local"])
        overlay = make_overlay(local_rgb, remaining_invalid, visual_mask, sea, river, river_core)

        paths = {
            "rgb": crops_dir / f"{stem}_rgb.png",
            "source_rgb": crops_dir / f"{stem}_source_rgb_before_window_knn.png",
            "source_invalid_mask": masks_dir / f"{stem}_source_invalid_mask_before_window_knn.png",
            "invalid_mask": masks_dir / f"{stem}_remaining_invalid_mask.png",
            "sea_mask": masks_dir / f"{stem}_sea_mask.png",
            "sea_pad32_mask": masks_dir / f"{stem}_full_sea_pad32_mask.png",
            "river_mask": masks_dir / f"{stem}_river_mask.png",
            "river_core_mask": masks_dir / f"{stem}_river_core_mask.png",
            "stored_invalid_mask": masks_dir / f"{stem}_stored_invalid_mask.png",
            "river_context_visible_mask": masks_dir / f"{stem}_river_context_visible_mask.png",
            "river_context_only_mask": masks_dir / f"{stem}_river_context_only_mask.png",
            "small_holes_filled_mask": masks_dir / f"{stem}_window_knn_small_holes_filled_mask.png",
            "visual_mask": masks_dir / f"{stem}_visual_mask.png",
            "writeback_mask": masks_dir / f"{stem}_writeback_mask.png",
            "input": inputs_dir / f"{stem}_magenta_input.png",
            "overlay": review_dir / f"{stem}_overlay.png",
        }
        Image.fromarray(local_rgb, "RGB").save(paths["rgb"])
        rgb_crop.save(paths["source_rgb"])
        Image.fromarray((invalid.astype(np.uint8) * 255), "L").save(paths["source_invalid_mask"])
        Image.fromarray((remaining_invalid.astype(np.uint8) * 255), "L").save(paths["invalid_mask"])
        Image.fromarray((stored_invalid.astype(np.uint8) * 255), "L").save(paths["stored_invalid_mask"])
        Image.fromarray(((replaced_river & stored_invalid).astype(np.uint8) * 255), "L").save(paths["river_context_visible_mask"])
        Image.fromarray((river_context_only.astype(np.uint8) * 255), "L").save(paths["river_context_only_mask"])
        Image.fromarray((sea.astype(np.uint8) * 255), "L").save(paths["sea_mask"])
        Image.fromarray((sea_pad32.astype(np.uint8) * 255), "L").save(paths["sea_pad32_mask"])
        Image.fromarray((river.astype(np.uint8) * 255), "L").save(paths["river_mask"])
        Image.fromarray((river_core.astype(np.uint8) * 255), "L").save(paths["river_core_mask"])
        Image.fromarray((window_knn["small_holes"].astype(np.uint8) * 255), "L").save(paths["small_holes_filled_mask"])
        Image.fromarray((visual_mask.astype(np.uint8) * 255), "L").save(paths["visual_mask"])
        Image.fromarray((writeback_mask.astype(np.uint8) * 255), "L").save(paths["writeback_mask"])
        Image.fromarray(magenta, "RGB").save(paths["input"])
        overlay.save(paths["overlay"])

        panels = [
            add_label(
                thumb(Image.fromarray(local_rgb, "RGB")),
                f"{batch_order} win {idx} | type {tile_type}" + (f" (from {original_tile_type})" if tile_type != original_tile_type else ""),
            ),
            add_label(thumb(Image.fromarray((remaining_invalid.astype(np.uint8) * 255), 'L').convert('RGB')), "invalid"),
            add_label(thumb(Image.fromarray((river_core.astype(np.uint8) * 255), 'L').convert('RGB')), "river core"),
            add_label(thumb(Image.fromarray((visual_mask.astype(np.uint8) * 255), 'L').convert('RGB')), "visual mask"),
            add_label(thumb(Image.fromarray(magenta, 'RGB')), "nb2 input"),
            add_label(thumb(overlay), "overlay"),
        ]
        sheet = Image.new("RGB", (sum(p.width for p in panels) + 8 * (len(panels) - 1), max(p.height for p in panels)), "white")
        x = 0
        for p in panels:
            sheet.paste(p, (x, 0))
            x += p.width + 8
        review_path = review_dir / f"{stem}_input_review.png"
        sheet.save(review_path)
        review_rows.append(sheet)

        selected_rows.append(
            {
                "index": batch_order,
                "stem": stem,
                "window_index": idx,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "tile_type": tile_type,
                "original_tile_type": original_tile_type,
                "forced_tile_type": tile_type if tile_type != original_tile_type else None,
                "prompt_path": prompt_path,
                "center_xyxy_local": label["center_xyxy_local"],
                "center_xyxy_local_expanded": label["center_xyxy_local_expanded"],
                "check_xyxy_local": label["check_xyxy_local"],
                "center_river_pixels": label["center_river_pixels"],
                "center_river_window": label["center_river_window"],
                "sea_pixels_in_check_region": label["sea_pixels_in_check_region"],
                "river_pixels_in_check_region": label["river_pixels_in_check_region"],
                "sea_context": label["sea_context"],
                "river_context": label["river_context"],
                "river_context_rgb_visible": river_visible,
                "river_context_visible_pixels": int((replaced_river & stored_invalid).sum()) if river_visible else 0,
                "river_context_only_pixels": int(river_context_only.sum()),
                "river_context_hidden_pixels": 0 if river_visible else int(river_context_only.sum()),
                "outputs": {k: str(v.resolve()) for k, v in paths.items()},
                "review": str(review_path.resolve()),
                "visual_mask_pixels": int(visual_mask.sum()),
                "extra_visual_mask_pixels": int((visual_mask & ~remaining_invalid).sum()),
                "writeback_mask_pixels": int(writeback_mask.sum()),
                "extra_writeback_mask_pixels": int((writeback_mask & ~visual_mask).sum()),
                "full_sea_pad32_pixels": int(sea_pad32.sum()),
                "invalid_pixels": int(remaining_invalid.sum()),
                "source_invalid_pixels": int(stored_invalid.sum()),
                "effective_invalid_pixels": int(invalid.sum()),
                "window_knn_small_holes_filled_pixels": int(window_knn["small_holes"].sum()),
                "window_knn_candidate_pixels_before_dilation": int(window_knn["knn_candidate_mask"].sum()),
                "window_knn_rejected_candidate_pixels_after_dilation": int(window_knn["rejected_knn_candidates"].sum()),
            }
        )

    contact = Image.new("RGB", (max(im.width for im in review_rows), sum(im.height for im in review_rows) + 8 * (len(review_rows) - 1)), "white")
    y = 0
    for im in review_rows:
        contact.paste(im, (0, y))
        y += im.height + 8
    contact_path = review_dir / "contact_sheet_next_round_inputs.png"
    contact.save(contact_path)

    manifest = {
        "method": "Next-round input export from previously written-back canvas; windows are fixed and local inputs are re-sampled from the latest canvas state.",
        "context_visibility_policy": {
            "river_context_only_mask": str(river_context_only_path.resolve()) if river_context_only_path.exists() else None,
            "replaced_river_mask": str(replaced_river_path.resolve()) if replaced_river_path.exists() else None,
            "river_windows": "river/estuary/center_river_window inputs may see replaced_river_mask RGB even when stored invalid_mask is true.",
            "non_river_windows": "outside-center river context pixels from outside_sam_blended_mask are forced into the effective invalid mask, so their RGB is not visible.",
        },
        "source_canvas_root": str(args.canvas_root.resolve()),
        "source_selected_batch": str(args.selected_batch_json.resolve()),
        "source_window_type_labels": str(args.window_type_labels_json.resolve()),
        "sea_mask_boundary_outside": str(SEA_PATH.resolve()),
        "sea_pad_policy": {
            "scope": "full_canvas",
            "pad_px": SEA_SIDE_PAD_PX,
            "mask": "global sea_mask AND dilation(global stored invalid_mask, 32), then cropped per window",
            "writeback": "exported writeback_mask keeps the current mainline mask semantics; final sea canvas writeback clips by pad64(center_mask) in writeback stage only",
            "disabled_when_forced_tile_type_not_sea": bool(args.force_tile_type and args.force_tile_type not in {"sea", "estuary"}),
        },
        "forced_export": {
            "tile_type": args.force_tile_type,
            "prompt_path": str(args.force_prompt_path.resolve()) if args.force_prompt_path else None,
        },
        "river_mask": str(RIVER_PATH.resolve()),
        "river_core_mask": str(RIVER_CORE_PATH.resolve()),
        "review": {"contact_sheet": str(contact_path.resolve())},
        "selected": selected_rows,
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(tables_dir / "selected_batch_inputs.csv", selected_rows)

    print(json.dumps({"outdir": str(outdir.resolve()), "selected_count": len(selected_rows), "manifest": str((outdir / 'manifest.json').resolve()), "contact_sheet": str(contact_path.resolve())}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
