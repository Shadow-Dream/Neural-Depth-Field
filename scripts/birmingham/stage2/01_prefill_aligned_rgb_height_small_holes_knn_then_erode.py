#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav")
WORKSPACE = ROOT / "generation_workspace"


def default_water_prefill(city: str) -> Path:
    return WORKSPACE / "outputs" / city / "stage1" / "03_water_height_aligned_manual_river_v1"


def default_image(city: str) -> Path:
    return default_water_prefill(city) / "rgb" / "stage1_rgb_canvas.png"


def default_height(city: str) -> Path:
    return default_water_prefill(city) / "height" / "stage1_height_canvas.npy"


def default_invalid_mask(city: str) -> Path:
    return default_water_prefill(city) / "mask" / "stage1_invalid_mask.png"


def default_output_dir(city: str) -> Path:
    return WORKSPACE / "outputs" / city / "stage2" / "01_aligned_small_holes_rgb_height_knn_then_erode_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aligned RGB/height KNN-prefill tiny invalid holes before later completion.")
    parser.add_argument("--city", default="birmingham", help="City key used for default input/output paths.")
    parser.add_argument("--image", default=None, help="Full native RGB canvas.")
    parser.add_argument("--height", default=None, help="Full native/padded height canvas .npy.")
    parser.add_argument("--invalid-mask", default=None, help="Binary invalid mask.")
    parser.add_argument("--output-dir", default=None, help="Output directory.")
    parser.add_argument("--kernel-size", type=int, default=5, help="Odd KNN support and erosion kernel size.")
    parser.add_argument("--knn-k", type=int, default=5, help="Maximum nearest valid pixels used for local RGB KNN fill.")
    parser.add_argument("--preview-max-side", type=int, default=1800)
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).copy()


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def load_height(path: Path) -> np.ndarray:
    return np.load(path).astype(np.float32, copy=False)


def save_rgb(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def save_height(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr.astype(np.float32))


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_preview(path: Path, max_side: int) -> str:
    image = Image.open(path).convert("RGB")
    scale = min(float(max_side) / max(image.width, image.height), 1.0)
    out = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    out_path = path.with_name(f"preview_{path.name}")
    out.save(out_path)
    return str(out_path.resolve())


def save_diptych(left: np.ndarray, right: np.ndarray, path: Path) -> None:
    if left.shape != right.shape:
        raise ValueError(f"shape mismatch for diptych: left={left.shape} right={right.shape}")
    height, width = left.shape[:2]
    canvas = Image.new("RGB", (width * 2, height), (255, 255, 255))
    canvas.paste(Image.fromarray(left), (0, 0))
    canvas.paste(Image.fromarray(right), (width, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.45) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    out[mask] = out[mask] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def make_knn_fill_mask(valid: np.ndarray, invalid: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel_size = int(max(1, kernel_size))
    if kernel_size % 2 == 0:
        raise ValueError("kernel size must be odd")
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    valid_u8 = valid.astype(np.uint8)
    candidate_support = cv2.dilate(valid_u8, kernel, iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    return candidate_support & invalid


def dilate_remaining_invalid_after_knn(invalid_after_knn: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(kernel_size), int(kernel_size)))
    return cv2.dilate(
        invalid_after_knn.astype(np.uint8),
        kernel,
        iterations=1,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)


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
    radius = int(kernel_size) // 2
    knn_k = max(1, int(knn_k))
    offsets = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            dist2 = dy * dy + dx * dx
            offsets.append((dist2, dy, dx))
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
        raise RuntimeError(f"{unfilled} KNN-prefill pixels had no original valid source in the {kernel_size}x{kernel_size} kernel")
    filled_values = np.clip(rgb_sum / weight_sum[:, None], 0, 255).astype(np.uint8)
    filled[ys, xs] = filled_values
    return filled, unfilled


def fill_height_from_local_knn(
    height_arr: np.ndarray,
    valid: np.ndarray,
    fill_mask: np.ndarray,
    kernel_size: int,
    knn_k: int,
) -> tuple[np.ndarray, int]:
    filled = height_arr.copy()
    ys, xs = np.nonzero(fill_mask)
    if len(ys) == 0:
        return filled, 0

    h, w = valid.shape
    radius = int(kernel_size) // 2
    knn_k = max(1, int(knn_k))
    offsets = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            offsets.append((dy * dy + dx * dx, dy, dx))
    offsets.sort()

    count = np.zeros(len(ys), dtype=np.int16)
    weight_sum = np.zeros(len(ys), dtype=np.float32)
    value_sum = np.zeros(len(ys), dtype=np.float32)
    for dist2, dy, dx in offsets:
        if int((count < knn_k).sum()) == 0:
            break
        sy = ys + dy
        sx = xs + dx
        inside = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
        if not np.any(inside):
            continue
        active = inside & (count < knn_k)
        supported = active.copy()
        supported[active] = valid[sy[active], sx[active]]
        if not np.any(supported):
            continue
        weight = 1.0 / max(float(dist2), 1.0)
        value_sum[supported] += height_arr[sy[supported], sx[supported]].astype(np.float32) * weight
        weight_sum[supported] += weight
        count[supported] += 1

    unfilled_mask = count == 0
    unfilled = int(unfilled_mask.sum())
    if unfilled:
        raise RuntimeError(f"{unfilled} height KNN-prefill pixels had no original valid source in the {kernel_size}x{kernel_size} kernel")
    filled[ys, xs] = value_sum / weight_sum
    return filled, unfilled


def height_to_vis(height_arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    vis = np.zeros((*height_arr.shape, 3), dtype=np.uint8)
    values = height_arr[valid & np.isfinite(height_arr)]
    if values.size == 0:
        return vis
    lo, hi = np.percentile(values.astype(np.float32), [1.0, 99.0])
    if float(hi) <= float(lo):
        hi = float(lo) + 1.0
    norm = np.zeros(height_arr.shape, dtype=np.uint8)
    scaled = np.clip((height_arr - float(lo)) / (float(hi) - float(lo)) * 255.0, 0, 255)
    norm[valid] = scaled[valid].astype(np.uint8)
    color = cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS)
    return cv2.cvtColor(color, cv2.COLOR_BGR2RGB)


def main() -> int:
    args = parse_args()
    city = str(args.city).strip()
    out_dir = ensure_dir(Path(args.output_dir).resolve() if args.output_dir else default_output_dir(city).resolve())
    image_path = Path(args.image).resolve() if args.image else default_image(city).resolve()
    height_path = Path(args.height).resolve() if args.height else default_height(city).resolve()
    invalid_path = Path(args.invalid_mask).resolve() if args.invalid_mask else default_invalid_mask(city).resolve()

    rgb = load_rgb(image_path)
    height = load_height(height_path)
    invalid = load_mask(invalid_path)
    if rgb.shape[:2] != invalid.shape:
        raise ValueError(f"shape mismatch: rgb={rgb.shape[:2]} invalid={invalid.shape}")
    if height.shape != invalid.shape:
        raise ValueError(f"shape mismatch: height={height.shape} invalid={invalid.shape}")
    if not np.array_equal(invalid, ~np.isfinite(height)):
        raise ValueError("input invalid mask does not match NaN layout in height canvas")

    valid = ~invalid
    knn_fill_mask = make_knn_fill_mask(valid, invalid, int(args.kernel_size))
    remaining_invalid_after_knn = invalid & (~knn_fill_mask)
    remaining_invalid = dilate_remaining_invalid_after_knn(remaining_invalid_after_knn, int(args.kernel_size))
    small_holes = knn_fill_mask & (~remaining_invalid)
    rejected_knn_candidates = knn_fill_mask & (~small_holes)
    knn_candidate_canvas, unfilled_candidates = fill_from_local_knn(rgb, valid, knn_fill_mask, int(args.kernel_size), int(args.knn_k))
    knn_candidate_height, unfilled_height_candidates = fill_height_from_local_knn(
        height,
        valid,
        knn_fill_mask,
        int(args.kernel_size),
        int(args.knn_k),
    )
    prefilled = rgb.copy()
    prefilled[small_holes] = knn_candidate_canvas[small_holes]
    height_prefilled = height.copy()
    height_prefilled[small_holes] = knn_candidate_height[small_holes]
    height_prefilled[remaining_invalid] = np.nan

    rgb_dir = ensure_dir(out_dir / "rgb")
    height_dir = ensure_dir(out_dir / "height")
    mask_dir = ensure_dir(out_dir / "mask")
    review_dir = ensure_dir(out_dir / "review")

    canvas_path = rgb_dir / "stage2_01_rgb_knn_prefilled.png"
    candidate_canvas_path = out_dir / "00a_knn_candidate_canvas_before_erosion.png"
    height_out_path = height_dir / "stage2_01_height_knn_prefilled.npy"
    small_path = mask_dir / "stage2_01_small_holes_filled_mask.png"
    remaining_path = mask_dir / "stage2_01_remaining_invalid_mask.png"
    before_overlay_path = review_dir / "03_before_invalid_overlay.png"
    filled_overlay_path = review_dir / "04_small_holes_filled_overlay.png"
    remaining_overlay_path = review_dir / "05_remaining_invalid_overlay.png"
    candidate_path = mask_dir / "stage2_01_knn_candidate_mask.png"
    invalid_after_knn_path = mask_dir / "stage2_01_invalid_after_knn_mask.png"
    rejected_path = mask_dir / "stage2_01_rejected_knn_candidates_mask.png"
    candidate_diptych_path = review_dir / "08_input_vs_knn_candidate_before_erosion.png"
    final_diptych_path = review_dir / "09_input_vs_final_small_hole_prefill_after_erosion.png"
    height_vis_path = review_dir / "10_height_after_small_hole_prefill.png"
    height_remaining_overlay_path = review_dir / "11_height_remaining_invalid_overlay.png"

    save_rgb(prefilled, canvas_path)
    save_rgb(knn_candidate_canvas, candidate_canvas_path)
    save_height(height_prefilled, height_out_path)
    save_mask(small_holes, small_path)
    save_mask(remaining_invalid, remaining_path)
    save_rgb(overlay_mask(rgb, invalid, (255, 64, 64)), before_overlay_path)
    save_rgb(overlay_mask(prefilled, small_holes, (64, 255, 64), alpha=0.65), filled_overlay_path)
    save_rgb(overlay_mask(prefilled, remaining_invalid, (255, 64, 64)), remaining_overlay_path)
    save_mask(knn_fill_mask, candidate_path)
    save_mask(remaining_invalid_after_knn, invalid_after_knn_path)
    save_mask(rejected_knn_candidates, rejected_path)
    save_diptych(rgb, knn_candidate_canvas, candidate_diptych_path)
    save_diptych(rgb, prefilled, final_diptych_path)
    height_vis = height_to_vis(height_prefilled, (~remaining_invalid) & np.isfinite(height_prefilled))
    save_rgb(height_vis, height_vis_path)
    save_rgb(overlay_mask(height_vis, remaining_invalid, (255, 64, 64)), height_remaining_overlay_path)

    summary = {
        "script": str(Path(__file__).resolve()),
        "inputs": {
            "image": str(image_path),
            "height": str(height_path),
            "invalid_mask": str(invalid_path),
        },
        "method": {
            "support_sequence": (
                f"1) KNN-fill invalid pixels that have original valid support within a {int(args.kernel_size)}x{int(args.kernel_size)} "
                f"kernel; 2) dilate the remaining invalid mask with the same kernel; "
                "3) keep only KNN-filled pixels outside that dilated remaining invalid mask"
            ),
            "rgb_fill": "local weighted KNN from original valid RGB, written only to erosion-surviving small-hole pixels",
            "height_fill": "local weighted KNN from original valid height, written with the same small-hole mask; final invalid height is NaN",
            "knn_k": int(args.knn_k),
            "large_holes": "KNN candidates rejected by dilation of remaining invalid stay invalid for later completion",
        },
        "counts": {
            "invalid_pixels_before": int(invalid.sum()),
            "knn_candidate_pixels_before_erosion": int(knn_fill_mask.sum()),
            "invalid_pixels_after_knn_before_dilation": int(remaining_invalid_after_knn.sum()),
            "rejected_knn_candidate_pixels_after_erosion": int(rejected_knn_candidates.sum()),
            "small_holes_filled_pixels": int(small_holes.sum()),
            "remaining_invalid_pixels": int(remaining_invalid.sum()),
            "unfilled_knn_candidate_pixels": int(unfilled_candidates),
            "unfilled_height_knn_candidate_pixels": int(unfilled_height_candidates),
            "unfilled_small_hole_pixels": 0,
        },
        "checks": {
            "input_invalid_equals_height_nan": bool(np.array_equal(invalid, ~np.isfinite(height))),
            "output_invalid_equals_height_nan": bool(np.array_equal(remaining_invalid, ~np.isfinite(height_prefilled))),
            "rgb_height_shared_knn_candidate_mask": True,
            "rgb_height_shared_final_invalid_mask": True,
        },
        "outputs": {
            "prefilled_canvas": str(canvas_path.resolve()),
            "stage2_01_rgb_knn_prefilled": str(canvas_path.resolve()),
            "stage2_01_height_knn_prefilled": str(height_out_path.resolve()),
            "knn_candidate_canvas_before_erosion": str(candidate_canvas_path.resolve()),
            "small_holes_filled_mask": str(small_path.resolve()),
            "remaining_invalid_mask": str(remaining_path.resolve()),
            "invalid_after_knn_mask": str(invalid_after_knn_path.resolve()),
            "before_invalid_overlay": str(before_overlay_path.resolve()),
            "small_holes_filled_overlay": str(filled_overlay_path.resolve()),
            "remaining_invalid_overlay": str(remaining_overlay_path.resolve()),
            "knn_candidate_mask_before_erosion": str(candidate_path.resolve()),
            "rejected_knn_candidates_after_erosion": str(rejected_path.resolve()),
            "input_vs_knn_candidate_before_erosion": str(candidate_diptych_path.resolve()),
            "input_vs_final_small_hole_prefill_after_erosion": str(final_diptych_path.resolve()),
            "height_after_small_hole_prefill": str(height_vis_path.resolve()),
            "height_remaining_invalid_overlay": str(height_remaining_overlay_path.resolve()),
            "preview_prefilled_canvas": save_preview(canvas_path, int(args.preview_max_side)),
            "preview_small_holes_filled_overlay": save_preview(filled_overlay_path, int(args.preview_max_side)),
            "preview_remaining_invalid_overlay": save_preview(remaining_overlay_path, int(args.preview_max_side)),
            "preview_height_remaining_invalid_overlay": save_preview(height_remaining_overlay_path, int(args.preview_max_side)),
        },
    }
    save_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
