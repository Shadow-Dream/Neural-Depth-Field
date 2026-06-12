#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav")
STAGE2 = ROOT / "generation_workspace/outputs/birmingham/stage2"
DEFAULT_OUTDIR = STAGE2 / "03_nb2_default_coastline_inputs_v1"
STAGE1 = ROOT / "generation_workspace/outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1"
RGB_PATH = STAGE1 / "rgb/stage1_rgb_canvas.png"
INVALID_PATH = STAGE1 / "mask/stage1_invalid_mask.png"
SEA_PATH = ROOT / "generation_workspace/outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/mask/boundary_outside_mask.png"
RIVER_PATH = ROOT / "generation_workspace/outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/mask/river_mask_hole_filled.png"
WINDOWS_PATH = STAGE2 / "02_nb2_rgb_1k_dfs_window_plan_v1/tables/windows.json"
EXISTING_SELECTED_PATH = (
    STAGE2
    / "develop/nb2_reviewer_experiments_20260513/coast_mouth_1k_red_prompt_candidates_v2/tables/selected_tiles.json"
)
PROMPT_DIR = ROOT / "generation_workspace/assets/stage2/nb2_prompts"
LAND_PROMPT_PATH = PROMPT_DIR / "prompt_magenta_land_v1.txt"
RIVER_PROMPT_PATH = PROMPT_DIR / "prompt_magenta_land_river_color_locked_v2.txt"
SEA_PROMPT_PATH = PROMPT_DIR / "prompt_magenta_sea_v1.txt"
ESTUARY_PROMPT_PATH = PROMPT_DIR / "prompt_magenta_estuary_v1.txt"

TILE_SIZE = 1024
SEA_BRANCH_SEA_PAD_PX = 128
SEA_BRANCH_CENTER_EXPAND_PX = 8
WINDOW_KNN_KERNEL_SIZE = 5
WINDOW_KNN_K = 5
MAGENTA = np.array([255, 0, 255], dtype=np.uint8)
BLUE = np.array([0, 120, 255], dtype=np.float32)
GREEN = np.array([0, 235, 110], dtype=np.float32)

PROMPT_PATHS = {
    "land": LAND_PROMPT_PATH,
    "river": RIVER_PROMPT_PATH,
    "sea": SEA_PROMPT_PATH,
    "estuary": ESTUARY_PROMPT_PATH,
}

DEFAULT_STRATEGY = {
    "variant": "magenta_dilate3_seapad32",
    "mask_color_rgb": [255, 0, 255],
    "source_rgb": "stage1_rgb_canvas; per-window KNN small-hole fill is applied before NB2 input export",
    "source_invalid": "stage1_invalid_mask; per-window remaining invalid is dilated before NB2 input export",
    "window_knn_kernel_size": WINDOW_KNN_KERNEL_SIZE,
    "window_knn_k": WINDOW_KNN_K,
    "dilation_px": 3,
    "sea_side_pad_px": 32,
    "writeback_extra_sea_side_pad_px": 32,
    "writeback_sea_side_pad_px": 64,
    "dilation_structure": "3x3 square",
    "visual_mask_rule": (
        "binary_dilation(original_invalid, 3px, square) OR "
        "(sea_mask AND binary_dilation(original_invalid, 32px, square))"
    ),
    "writeback_mask_rule": (
        "binary_dilation(original_invalid, 3px, square) OR "
        "(sea_mask AND binary_dilation(original_invalid, 64px, square))"
    ),
    "composite_policy": "Use visual_mask for NB2 input and writeback_mask for composite/review exclusion.",
}


def shifted_slices(height: int, width: int, dy: int, dx: int) -> tuple[slice, slice, slice, slice]:
    if dy >= 0:
        dst_y = slice(dy, height)
        src_y = slice(0, height - dy)
    else:
        dst_y = slice(0, height + dy)
        src_y = slice(-dy, height)
    if dx >= 0:
        dst_x = slice(dx, width)
        src_x = slice(0, width - dx)
    else:
        dst_x = slice(0, width + dx)
        src_x = slice(-dx, width)
    return dst_y, dst_x, src_y, src_x


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export default NB2 coastline 1K magenta dilate3 + sea-pad32 inputs."
    )
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--min-sea-ratio", type=float, default=0.28)
    parser.add_argument("--max-sea-ratio", type=float, default=0.78)
    parser.add_argument("--min-invalid-pixels", type=int, default=40_000)
    parser.add_argument("--min-land-pixels", type=int, default=140_000)
    parser.add_argument("--min-center-distance", type=float, default=1300.0)
    parser.add_argument("--selection-mode", choices=("ranked", "random"), default="ranked")
    parser.add_argument("--random-seed", type=int, default=20260512)
    parser.add_argument(
        "--window-index",
        action="append",
        type=int,
        default=[],
        help="Export exactly these window_index values in the given order. When set, count/auto-selection filters are bypassed.",
    )
    parser.add_argument(
        "--exclude-selected",
        action="append",
        type=Path,
        default=[],
        help="Extra manifest/selected_tiles JSON files whose selected boxes should be excluded.",
    )
    parser.add_argument(
        "--min-center-outside-ratio",
        type=float,
        default=0.0,
        help="Require boundary-outside mask ratio in the window center region to be at least this value.",
    )
    parser.add_argument(
        "--max-center-outside-ratio",
        type=float,
        default=1.0,
        help="Require boundary-outside mask ratio in the window center region to be at most this value.",
    )
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def load_windows(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("windows", data.get("items", []))
    return data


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


def load_existing_boxes(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("selected", []))


def load_selected_boxes(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if isinstance(data.get("selected"), list):
            return list(data["selected"])
        if isinstance(data.get("tiles"), list):
            rows: list[dict] = []
            for tile in data["tiles"]:
                box = tile.get("xyxy")
                if isinstance(box, list) and len(box) == 4:
                    x0, y0, x1, y1 = map(int, box)
                    rows.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1})
            return rows
    return []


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


def center(row: dict) -> tuple[float, float]:
    return ((row["x0"] + row["x1"]) / 2, (row["y0"] + row["y1"]) / 2)


def overlaps(a: dict, b: dict) -> bool:
    return not (a["x1"] <= b["x0"] or b["x1"] <= a["x0"] or a["y1"] <= b["y0"] or b["y1"] <= a["y0"])


def far_enough(row: dict, selected: list[dict], min_center_distance: float) -> bool:
    cx, cy = center(row)
    for other in selected:
        if overlaps(row, other):
            return False
        ox, oy = center(other)
        if ((cx - ox) ** 2 + (cy - oy) ** 2) ** 0.5 < min_center_distance:
            return False
    return True


def score_candidate(row: dict) -> float:
    sea_balance = 1.0 - abs(row["sea_ratio"] - 0.50)
    invalid_score = min(row["invalid_pixels"], 260_000)
    river_score = min(row["river_pixels"], 80_000) * 3.5
    mouth_score = min(row["local_mouth_proxy_pixels"], 80_000) * 5.5
    return invalid_score + sea_balance * 220_000 + river_score + mouth_score


def make_knn_fill_mask(valid: np.ndarray, invalid: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd")
    radius = kernel_size // 2
    candidate_support = binary_dilation_square(valid, iterations=radius)
    return candidate_support & invalid


def fill_from_local_knn(
    rgb: np.ndarray,
    valid: np.ndarray,
    fill_mask: np.ndarray,
    kernel_size: int,
    knn_k: int,
) -> tuple[np.ndarray, int]:
    filled = rgb.copy()
    ys, xs = np.nonzero(fill_mask)
    if len(ys) == 0:
        return filled, 0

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
        if not np.any(inside):
            continue
        active = inside & (count < knn_k)
        supported = active.copy()
        supported[active] = valid[sy[active], sx[active]]
        if not np.any(supported):
            continue
        weight = 1.0 / max(float(dist2), 1.0)
        rgb_sum[supported] += rgb[sy[supported], sx[supported]].astype(np.float32) * weight
        weight_sum[supported] += weight
        count[supported] += 1

    unfilled_mask = count == 0
    unfilled = int(unfilled_mask.sum())
    if unfilled:
        raise RuntimeError(f"{unfilled} KNN-prefill pixels had no valid source in the {kernel_size}x{kernel_size} kernel")
    filled_values = np.clip(rgb_sum / weight_sum[:, None], 0, 255).astype(np.uint8)
    filled[ys, xs] = filled_values
    return filled, unfilled


def apply_window_knn_then_dilate(
    rgb_arr: np.ndarray,
    invalid: np.ndarray,
    *,
    kernel_size: int = WINDOW_KNN_KERNEL_SIZE,
    knn_k: int = WINDOW_KNN_K,
) -> dict[str, np.ndarray | int]:
    valid = ~invalid
    radius = kernel_size // 2
    knn_fill_mask = make_knn_fill_mask(valid, invalid, kernel_size)
    invalid_after_knn = invalid & (~knn_fill_mask)
    remaining_invalid = binary_dilation_square(invalid_after_knn, iterations=radius)
    small_holes = knn_fill_mask & (~remaining_invalid)
    rejected_knn_candidates = knn_fill_mask & (~small_holes)
    knn_candidate_rgb, unfilled = fill_from_local_knn(rgb_arr, valid, knn_fill_mask, kernel_size, knn_k)

    prefilled_rgb = rgb_arr.copy()
    prefilled_rgb[small_holes] = knn_candidate_rgb[small_holes]
    return {
        "rgb": prefilled_rgb,
        "remaining_invalid": remaining_invalid,
        "small_holes": small_holes,
        "knn_candidate_mask": knn_fill_mask,
        "invalid_after_knn": invalid_after_knn,
        "rejected_knn_candidates": rejected_knn_candidates,
        "unfilled_knn_candidate_pixels": int(unfilled),
    }


def make_visual_mask(invalid: np.ndarray, sea: np.ndarray) -> np.ndarray:
    dilated = binary_dilation_square(invalid, iterations=DEFAULT_STRATEGY["dilation_px"])
    sea_pad = sea & binary_dilation_square(invalid, iterations=DEFAULT_STRATEGY["sea_side_pad_px"])
    return dilated | sea_pad


def make_writeback_mask(invalid: np.ndarray, sea: np.ndarray) -> np.ndarray:
    dilated = binary_dilation_square(invalid, iterations=DEFAULT_STRATEGY["dilation_px"])
    sea_pad = sea & binary_dilation_square(invalid, iterations=DEFAULT_STRATEGY["writeback_sea_side_pad_px"])
    return dilated | sea_pad


def binary_dilation_square(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    im = Image.fromarray(mask.astype(np.uint8) * 255, "L")
    for _ in range(iterations):
        im = im.filter(ImageFilter.MaxFilter(3))
    return np.asarray(im) > 127


def make_overlay(rgb_arr: np.ndarray, invalid: np.ndarray, visual_mask: np.ndarray, sea: np.ndarray, river: np.ndarray) -> Image.Image:
    overlay = rgb_arr.astype(np.float32)
    overlay[sea] = overlay[sea] * 0.40 + BLUE * 0.60
    overlay[river] = overlay[river] * 0.35 + GREEN * 0.65
    overlay[visual_mask] = np.array([255, 0, 255], dtype=np.float32)
    original_edge = invalid & visual_mask
    overlay[original_edge] = np.array([255, 255, 255], dtype=np.float32) * 0.18 + overlay[original_edge] * 0.82
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), "RGB")


def draw_center_box(im: Image.Image, center_xyxy: tuple[int, int, int, int], color: tuple[int, int, int] = (255, 255, 0)) -> Image.Image:
    out = im.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    draw.rectangle(center_xyxy, outline=color, width=5)
    return out


def local_center_xyxy(window: dict) -> tuple[int, int, int, int]:
    x0, y0 = int(window["x0"]), int(window["y0"])
    cx0 = int(window.get("center_x0", x0 + TILE_SIZE // 4)) - x0
    cy0 = int(window.get("center_y0", y0 + TILE_SIZE // 4)) - y0
    cx1 = int(window.get("center_x1", x0 + TILE_SIZE * 3 // 4)) - x0
    cy1 = int(window.get("center_y1", y0 + TILE_SIZE * 3 // 4)) - y0
    return max(0, cx0), max(0, cy0), min(TILE_SIZE, cx1), min(TILE_SIZE, cy1)


def expand_xyxy(
    xyxy: tuple[int, int, int, int],
    pad: int,
    *,
    width: int = TILE_SIZE,
    height: int = TILE_SIZE,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = xyxy
    return max(0, x0 - pad), max(0, y0 - pad), min(width, x1 + pad), min(height, y1 + pad)


def make_base_invalid_mask(invalid: np.ndarray) -> np.ndarray:
    return binary_dilation_square(invalid, iterations=DEFAULT_STRATEGY["dilation_px"])


def make_visual_mask_for_tile_type(tile_type: str, invalid: np.ndarray, sea: np.ndarray) -> np.ndarray:
    dilated = make_base_invalid_mask(invalid)
    if tile_type in {"sea", "estuary"}:
        sea_pad = sea & binary_dilation_square(invalid, iterations=DEFAULT_STRATEGY["sea_side_pad_px"])
        return dilated | sea_pad
    return dilated


def make_writeback_mask_for_tile_type(tile_type: str, invalid: np.ndarray, sea: np.ndarray) -> np.ndarray:
    dilated = make_base_invalid_mask(invalid)
    if tile_type in {"sea", "estuary"}:
        sea_pad = sea & binary_dilation_square(invalid, iterations=DEFAULT_STRATEGY["writeback_sea_side_pad_px"])
        return dilated | sea_pad
    return dilated


def classify_window(
    window: dict,
    *,
    sea_local: np.ndarray,
    river_local: np.ndarray,
    include_local_mouth_proxy: bool = False,
) -> dict:
    center_xyxy = local_center_xyxy(window)
    cx0, cy0, cx1, cy1 = center_xyxy
    center_expanded = expand_xyxy(center_xyxy, SEA_BRANCH_CENTER_EXPAND_PX)
    check_xyxy = expand_xyxy(center_expanded, SEA_BRANCH_SEA_PAD_PX)
    sx0, sy0, sx1, sy1 = check_xyxy

    center_river_pixels = int(river_local[cy0:cy1, cx0:cx1].sum())
    sea_pixels_in_check_region = int(sea_local[sy0:sy1, sx0:sx1].sum())
    river_pixels_in_check_region = int(river_local[sy0:sy1, sx0:sx1].sum())
    sea_context = sea_pixels_in_check_region > 0
    center_river_window = center_river_pixels > 0
    river_context = river_pixels_in_check_region > 0
    local_mouth_proxy_pixels = 0
    if include_local_mouth_proxy:
        local_mouth_proxy_pixels = int(
            (sea_local & binary_dilation_square(river_local, iterations=64)).sum()
            + (river_local & binary_dilation_square(sea_local, iterations=64)).sum()
        )
    if center_river_window and sea_context:
        tile_type = "estuary"
    elif center_river_window:
        tile_type = "river"
    elif sea_context:
        tile_type = "sea"
    else:
        tile_type = "land"
    return {
        "tile_type": tile_type,
        "prompt_path": str(PROMPT_PATHS[tile_type].resolve()),
        "center_xyxy_local": [cx0, cy0, cx1, cy1],
        "center_xyxy_local_expanded": list(center_expanded),
        "check_xyxy_local": list(check_xyxy),
        "center_river_pixels": center_river_pixels,
        "center_river_window": center_river_window,
        "sea_pixels_in_check_region": sea_pixels_in_check_region,
        "river_pixels_in_check_region": river_pixels_in_check_region,
        "sea_context": sea_context,
        "river_context": river_context,
        "local_mouth_proxy_pixels": local_mouth_proxy_pixels,
    }


def build_window_type_labels(windows: list[dict], sea_im: Image.Image, river_im: Image.Image) -> list[dict]:
    labels: list[dict] = []
    for window in windows:
        x0, y0, x1, y1 = map(int, (window["x0"], window["y0"], window["x1"], window["y1"]))
        if x1 - x0 != TILE_SIZE or y1 - y0 != TILE_SIZE:
            continue
        sea_local = np.asarray(sea_im.crop((x0, y0, x1, y1)).convert("L")) > 127
        river_local = np.asarray(river_im.crop((x0, y0, x1, y1)).convert("L")) > 127
        labels.append(
            {
                "window_index": int(window.get("window_index", len(labels))),
                "candidate_id": int(window.get("candidate_id", -1)),
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                **classify_window(window, sea_local=sea_local, river_local=river_local),
            }
        )
    return labels


def main() -> None:
    args = parse_args()
    outdir = args.outdir.resolve()
    crops_dir = outdir / "crops"
    masks_dir = outdir / "masks"
    inputs_dir = outdir / "inputs"
    review_dir = outdir / "review"
    tables_dir = outdir / "tables"

    if args.clean and outdir.exists():
        shutil.rmtree(outdir)
    for directory in (crops_dir, masks_dir, inputs_dir, review_dir, tables_dir):
        directory.mkdir(parents=True, exist_ok=True)

    rgb = Image.open(RGB_PATH).convert("RGB")
    invalid_im = Image.open(INVALID_PATH).convert("L")
    sea_im = Image.open(SEA_PATH).convert("L")
    river_im = Image.open(RIVER_PATH).convert("L")
    windows = load_windows(WINDOWS_PATH)
    window_type_labels = build_window_type_labels(windows, sea_im, river_im)
    type_label_by_window_index = {int(row["window_index"]): row for row in window_type_labels}
    window_type_labels_json = tables_dir / "window_tile_type_labels.json"
    window_type_labels_csv = tables_dir / "window_tile_type_labels.csv"
    window_type_labels_json.write_text(
        json.dumps(
            {
                "method": (
                    "For each current 1K window, classify tile_type from the center half, its 8px expansion, "
                    "and the 128px shared check rectangle against Stage 1 sea and river masks."
                ),
                "rule": {
                    "center_river_window": "center_box intersects Stage 1 river mask",
                    "sea_context": "sea mask has any pixel in the shared local check rectangle",
                    "river_context": "river mask has any pixel in the shared local check rectangle",
                    "tile_type": {
                        "estuary": "center_river_window and sea_context",
                        "river": "center_river_window and not sea_context",
                        "sea": "sea_context and not center_river_window",
                        "land": "not sea_context and not center_river_window",
                    },
                    "center_region": "window planner center half",
                    "center_expand_px": SEA_BRANCH_CENTER_EXPAND_PX,
                    "check_region_expand_px": SEA_BRANCH_SEA_PAD_PX,
                },
                "source_windows": str(WINDOWS_PATH.resolve()),
                "sea_mask_boundary_outside": str(SEA_PATH.resolve()),
                "river_mask": str(RIVER_PATH.resolve()),
                "prompt_paths": {key: str(path.resolve()) for key, path in PROMPT_PATHS.items()},
                "labels": window_type_labels,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_csv(window_type_labels_csv, window_type_labels)

    existing = load_existing_boxes(EXISTING_SELECTED_PATH)
    for exclude_path in args.exclude_selected:
        existing.extend(load_selected_boxes(exclude_path))

    if args.window_index:
        wanted = list(args.window_index)
        by_window_index = {int(w["window_index"]): w for w in windows}
        filtered_windows: list[dict] = []
        missing: list[int] = []
        for idx in wanted:
            row = by_window_index.get(int(idx))
            if row is None:
                missing.append(int(idx))
            else:
                filtered_windows.append(row)
        if missing:
            raise RuntimeError(f"Unknown window_index values: {missing}")
    else:
        filtered_windows = windows

    candidates: list[dict] = []
    for w in filtered_windows:
        x0, y0, x1, y1 = map(int, (w["x0"], w["y0"], w["x1"], w["y1"]))
        if x1 - x0 != TILE_SIZE or y1 - y0 != TILE_SIZE:
            continue
        row = {"x0": x0, "y0": y0, "x1": x1, "y1": y1}
        if not args.window_index and any(overlaps(row, old) for old in existing):
            continue

        source_invalid = np.asarray(invalid_im.crop((x0, y0, x1, y1))) > 127
        rgb_arr = np.asarray(rgb.crop((x0, y0, x1, y1)).convert("RGB"))
        window_knn = apply_window_knn_then_dilate(rgb_arr, source_invalid)
        invalid = window_knn["remaining_invalid"]
        sea = np.asarray(sea_im.crop((x0, y0, x1, y1))) > 127
        river = np.asarray(river_im.crop((x0, y0, x1, y1))) > 127
        type_label = type_label_by_window_index[int(w.get("window_index", len(candidates)))]
        cx0, cy0, cx1, cy1 = type_label["center_xyxy_local"]
        center_sea = sea[cy0:cy1, cx0:cx1]
        center_invalid = invalid[cy0:cy1, cx0:cx1]
        center_area = int(center_sea.size)
        center_outside_ratio = float(center_sea.sum() / center_area) if center_area else 0.0
        center_invalid_pixels = int(center_invalid.sum()) if center_area else 0
        invalid_px = int(invalid.sum())
        sea_px = int(sea.sum())
        land_px = TILE_SIZE * TILE_SIZE - sea_px
        sea_ratio = sea_px / float(TILE_SIZE * TILE_SIZE)
        if not args.window_index and (
            invalid_px < args.min_invalid_pixels
            or sea_ratio < args.min_sea_ratio
            or sea_ratio > args.max_sea_ratio
            or land_px < args.min_land_pixels
            or center_outside_ratio < args.min_center_outside_ratio
            or center_outside_ratio > args.max_center_outside_ratio
        ):
            continue

        river_px = int(river.sum())
        local_mouth = int(
            (sea & binary_dilation_square(river, iterations=64)).sum()
            + (river & binary_dilation_square(sea, iterations=64)).sum()
        )
        row.update(
            {
                "window_index": int(w.get("window_index", len(candidates))),
                "invalid_pixels": invalid_px,
                "source_invalid_pixels": int(source_invalid.sum()),
                "window_knn_small_holes_filled_pixels": int(window_knn["small_holes"].sum()),
                "window_knn_candidate_pixels_before_dilation": int(window_knn["knn_candidate_mask"].sum()),
                "window_knn_rejected_candidate_pixels_after_dilation": int(window_knn["rejected_knn_candidates"].sum()),
                "sea_pixels": sea_px,
                "sea_ratio": sea_ratio,
                "land_pixels": land_px,
                "river_pixels": river_px,
                "local_mouth_proxy_pixels": local_mouth,
                "center_invalid_pixels": int(w.get("center_invalid_pixels", 0)),
                "center_outside_ratio": center_outside_ratio,
                "center_outside_pixels": int(center_sea.sum()),
                "center_land_pixels": int(center_area - center_sea.sum()),
                "center_invalid_pixels_actual": center_invalid_pixels,
            }
        )
        row.update(type_label)
        row["score"] = score_candidate(row)
        candidates.append(row)

    if args.window_index:
        selected = candidates
        for idx, row in enumerate(selected):
            row["index"] = idx
    elif args.selection_mode == "random":
        random.Random(args.random_seed).shuffle(candidates)
        selected = []
        blocked = list(existing)
        for row in candidates:
            if far_enough(row, blocked + selected, args.min_center_distance):
                selected.append(row)
            if len(selected) == args.count:
                break
    else:
        candidates.sort(key=lambda item: item["score"], reverse=True)
        selected = []
        blocked = list(existing)
        for row in candidates:
            if far_enough(row, blocked + selected, args.min_center_distance):
                selected.append(row)
            if len(selected) == args.count:
                break
    if not args.window_index and len(selected) < args.count:
        raise RuntimeError(f"Only selected {len(selected)} candidates from {len(candidates)} candidates")

    review_rows: list[Image.Image] = []
    for idx, row in enumerate(selected):
        x0, y0, x1, y1 = row["x0"], row["y0"], row["x1"], row["y1"]
        stem = f"coastline_extra_{idx:02d}_win{row['window_index']:04d}_r{y0:05d}_{y1:05d}_c{x0:05d}_{x1:05d}"

        source_rgb_crop = rgb.crop((x0, y0, x1, y1)).convert("RGB")
        source_rgb_arr = np.asarray(source_rgb_crop)
        source_invalid = np.asarray(invalid_im.crop((x0, y0, x1, y1))) > 127
        window_knn = apply_window_knn_then_dilate(source_rgb_arr, source_invalid)
        rgb_arr = window_knn["rgb"]
        rgb_crop = Image.fromarray(rgb_arr, "RGB")
        invalid = window_knn["remaining_invalid"]
        sea = np.asarray(sea_im.crop((x0, y0, x1, y1))) > 127
        river = np.asarray(river_im.crop((x0, y0, x1, y1))) > 127
        tile_type = str(row["tile_type"])
        visual_mask = make_visual_mask_for_tile_type(tile_type, invalid, sea)
        writeback_mask = make_writeback_mask_for_tile_type(tile_type, invalid, sea)

        magenta_arr = rgb_arr.copy()
        magenta_arr[visual_mask] = MAGENTA
        magenta_input = Image.fromarray(magenta_arr, "RGB")
        visual_mask_img = Image.fromarray((visual_mask.astype(np.uint8) * 255), "L")
        writeback_mask_img = Image.fromarray((writeback_mask.astype(np.uint8) * 255), "L")
        source_invalid_mask_img = Image.fromarray((source_invalid.astype(np.uint8) * 255), "L")
        invalid_mask_img = Image.fromarray((invalid.astype(np.uint8) * 255), "L")
        small_holes_img = Image.fromarray((window_knn["small_holes"].astype(np.uint8) * 255), "L")
        sea_mask_img = Image.fromarray((sea.astype(np.uint8) * 255), "L")
        overlay_img = make_overlay(rgb_arr, invalid, visual_mask, sea, river)
        center_xyxy = tuple(row["center_xyxy_local"])

        paths = {
            "rgb": crops_dir / f"{stem}_rgb.png",
            "source_rgb": crops_dir / f"{stem}_source_rgb_before_window_knn.png",
            "source_invalid_mask": masks_dir / f"{stem}_source_invalid_mask_before_window_knn.png",
            "invalid_mask": masks_dir / f"{stem}_remaining_invalid_mask_after_window_knn_dilate.png",
            "small_holes_filled_mask": masks_dir / f"{stem}_window_knn_small_holes_filled_mask.png",
            "outside_mask": masks_dir / f"{stem}_outside_mask.png",
            "visual_mask": masks_dir / f"{stem}_magenta_dilate3_seapad32_visual_mask.png",
            "writeback_mask": masks_dir / f"{stem}_magenta_dilate3_seapad64_writeback_mask.png",
            "input": inputs_dir / f"{stem}_magenta_dilate3_seapad32_input.png",
            "overlay": review_dir / f"{stem}_sea_river_visualmask_overlay.png",
        }
        rgb_crop.save(paths["rgb"])
        source_rgb_crop.save(paths["source_rgb"])
        source_invalid_mask_img.save(paths["source_invalid_mask"])
        invalid_mask_img.save(paths["invalid_mask"])
        small_holes_img.save(paths["small_holes_filled_mask"])
        sea_mask_img.save(paths["outside_mask"])
        visual_mask_img.save(paths["visual_mask"])
        writeback_mask_img.save(paths["writeback_mask"])
        magenta_input.save(paths["input"])
        overlay_img.save(paths["overlay"])

        row.update(
            {
                "index": idx,
                "stem": stem,
                "visual_mask_pixels": int(visual_mask.sum()),
                "extra_visual_mask_pixels": int((visual_mask & ~invalid).sum()),
                "writeback_mask_pixels": int(writeback_mask.sum()),
                "extra_writeback_mask_pixels": int((writeback_mask & ~visual_mask).sum()),
                "source_invalid_pixels": int(source_invalid.sum()),
                "window_knn_small_holes_filled_pixels": int(window_knn["small_holes"].sum()),
                "window_knn_candidate_pixels_before_dilation": int(window_knn["knn_candidate_mask"].sum()),
                "window_knn_rejected_candidate_pixels_after_dilation": int(window_knn["rejected_knn_candidates"].sum()),
                "outputs": {key: str(path.resolve()) for key, path in paths.items()},
            }
        )

        stats = (
            f"{idx} win {row['window_index']} | sea {row['sea_ratio']:.1%} | "
            f"center outside {row['center_outside_ratio']:.1%} | "
            f"type {row.get('tile_type', 'unknown')} | "
            f"invalid {row['invalid_pixels']} -> visual {row['visual_mask_pixels']}"
        )
        panels = [
            add_label(thumb(draw_center_box(rgb_crop, center_xyxy)), f"RGB | {stats}"),
            add_label(thumb(draw_center_box(sea_mask_img.convert("RGB"), center_xyxy)), "outside mask; yellow=center"),
            add_label(thumb(draw_center_box(source_invalid_mask_img.convert("RGB"), center_xyxy)), "source invalid before window KNN"),
            add_label(thumb(draw_center_box(small_holes_img.convert("RGB"), center_xyxy)), "window KNN small holes filled"),
            add_label(thumb(draw_center_box(invalid_mask_img.convert("RGB"), center_xyxy)), "remaining invalid after window KNN+dilate"),
            add_label(thumb(draw_center_box(visual_mask_img.convert("RGB"), center_xyxy)), f"visual mask: {tile_type} branch"),
            add_label(thumb(draw_center_box(writeback_mask_img.convert("RGB"), center_xyxy)), f"writeback/review mask: {tile_type} branch"),
            add_label(thumb(draw_center_box(magenta_input, center_xyxy)), "NB2 input: magenta mask"),
            add_label(thumb(draw_center_box(overlay_img, center_xyxy)), "overlay: blue sea, green river, magenta mask"),
        ]
        sheet = Image.new("RGB", (sum(p.width for p in panels) + 8 * (len(panels) - 1), max(p.height for p in panels)), "white")
        x = 0
        for panel in panels:
            sheet.paste(panel, (x, 0))
            x += panel.width + 8
        review_path = review_dir / f"{stem}_input_review.png"
        sheet.save(review_path)
        row["review"] = str(review_path.resolve())
        review_rows.append(sheet)

    contact = Image.new(
        "RGB",
        (max(im.width for im in review_rows), sum(im.height for im in review_rows) + 8 * (len(review_rows) - 1)),
        "white",
    )
    y = 0
    for im in review_rows:
        contact.paste(im, (0, y))
        y += im.height + 8
    contact_path = review_dir / "contact_sheet_8_extra_default_magenta_dilate3_seapad32_inputs.png"
    contact.save(contact_path)

    overview_width = 2200
    scale = overview_width / rgb.width
    overview = rgb.resize((overview_width, round(rgb.height * scale)), Image.Resampling.LANCZOS).convert("RGB")
    draw = ImageDraw.Draw(overview)
    f = font(28)
    for idx, old in enumerate(existing):
        box = [round(old[k] * scale) for k in ("x0", "y0", "x1", "y1")]
        draw.rectangle(box, outline=(255, 80, 80), width=4)
        draw.text((box[0] + 6, box[1] + 4), f"old{idx}", fill=(255, 80, 80), font=f)
    for row in selected:
        box = [round(row[k] * scale) for k in ("x0", "y0", "x1", "y1")]
        draw.rectangle(box, outline=(255, 0, 255), width=5)
        draw.text((box[0] + 6, box[1] + 4), f"new{row['index']}", fill=(255, 0, 255), font=f)
    overview_path = review_dir / "global_boxes_old_red_new_magenta.png"
    overview.save(overview_path)

    manifest = {
        "method": (
            "Export type-aware 1K NB2 inputs from the Stage 2 window plan. "
            "When --window-index is provided, export exactly those windows in the given order."
        ),
        "default_strategy": DEFAULT_STRATEGY,
        "source_rgb": str(RGB_PATH.resolve()),
        "source_invalid": str(INVALID_PATH.resolve()),
        "sea_mask_boundary_outside": str(SEA_PATH.resolve()),
        "river_mask": str(RIVER_PATH.resolve()),
        "one_k_windows": str(WINDOWS_PATH.resolve()),
        "prompt_catalog": {key: str(path.resolve()) for key, path in PROMPT_PATHS.items()},
        "prompt": str(SEA_PROMPT_PATH.resolve()),
        "exclude_existing_selected": str(EXISTING_SELECTED_PATH.resolve()),
        "thresholds": {
            "tile_size": TILE_SIZE,
            "count": args.count,
            "min_sea_ratio": args.min_sea_ratio,
            "max_sea_ratio": args.max_sea_ratio,
            "min_invalid_pixels": args.min_invalid_pixels,
            "min_land_pixels": args.min_land_pixels,
            "min_center_distance": args.min_center_distance,
            "selection_mode": args.selection_mode,
            "random_seed": args.random_seed,
            "min_center_outside_ratio": args.min_center_outside_ratio,
            "max_center_outside_ratio": args.max_center_outside_ratio,
            "window_index_override": list(args.window_index),
        },
        "tile_type_labeling": {
            "rule": "center_river_window + sea_context -> estuary/river/sea/land dispatch",
            "sea_mask_scope": "current_window_crop_only",
            "center_expand_px": SEA_BRANCH_CENTER_EXPAND_PX,
            "check_region_expand_px": SEA_BRANCH_SEA_PAD_PX,
            "labels_json": str(window_type_labels_json.resolve()),
            "labels_csv": str(window_type_labels_csv.resolve()),
            "total_labeled_windows": len(window_type_labels),
            "counts": {
                tile_type: sum(1 for item in window_type_labels if item["tile_type"] == tile_type)
                for tile_type in ("land", "river", "sea", "estuary")
            },
        },
        "review": {
            "contact_sheet": str(contact_path.resolve()),
            "global_boxes": str(overview_path.resolve()),
        },
        "selected": selected,
        "top_candidates": candidates[:80],
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (tables_dir / "selected_tiles.json").write_text(json.dumps({"selected": selected}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "outdir": str(outdir),
                "selected_count": len(selected),
                "contact_sheet": str(contact_path.resolve()),
                "global_boxes": str(overview_path.resolve()),
                "selected": [
                    {
                        "index": row["index"],
                        "window_index": row["window_index"],
                        "box": [row["x0"], row["y0"], row["x1"], row["y1"]],
                        "tile_type": row.get("tile_type"),
                        "prompt_path": row.get("prompt_path"),
                        "sea_ratio": row["sea_ratio"],
                        "sea_pixels_in_check_region": row.get("sea_pixels_in_check_region"),
                        "river_pixels_in_check_region": row.get("river_pixels_in_check_region"),
                        "center_river_window": row.get("center_river_window"),
                        "invalid_pixels": row["invalid_pixels"],
                        "visual_mask_pixels": row["visual_mask_pixels"],
                        "extra_visual_mask_pixels": row["extra_visual_mask_pixels"],
                        "writeback_mask_pixels": row["writeback_mask_pixels"],
                        "extra_writeback_mask_pixels": row["extra_writeback_mask_pixels"],
                    }
                    for row in selected
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
