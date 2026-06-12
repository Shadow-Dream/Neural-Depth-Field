from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
RGB_PATH = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
HEIGHT_PATH = ROOT / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/height/stage3_d2_fixed_window_completed_height_m.npy"
SOURCE_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/20260603_r00_c06_context_2048_pruned_overlay_extract_v1/summary.json"
OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260603_r00_c06_context2048_mainline_rgbd_crop_v1"


def colorize_depth(depth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if not np.any(valid):
        return out
    vals = depth[valid].astype(np.float32)
    lo = float(np.quantile(vals, 0.02))
    hi = float(np.quantile(vals, 0.98))
    if hi <= lo:
        hi = lo + 1.0
    norm = np.clip((depth.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    r = np.clip(255.0 * np.abs(norm * 2.0 - 1.0), 0.0, 255.0).astype(np.uint8)
    g = np.clip(255.0 * (1.0 - np.abs(norm * 2.0 - 1.0)), 0.0, 255.0).astype(np.uint8)
    b = np.clip(255.0 * (1.0 - norm), 0.0, 255.0).astype(np.uint8)
    out[..., 0] = r
    out[..., 1] = g
    out[..., 2] = b
    out[~valid] = 0
    return out


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SOURCE_SUMMARY.read_text())
    x0, y0, x1, y1 = summary["selection"]["context_pixel_xyxy"]

    rgb = Image.open(RGB_PATH).convert("RGB")
    rgb_np = np.asarray(rgb, dtype=np.uint8)
    height = np.load(HEIGHT_PATH, mmap_mode="r")

    rgb_crop = rgb_np[y0:y1, x0:x1]
    height_crop = np.asarray(height[y0:y1, x0:x1], dtype=np.float32)
    valid = np.isfinite(height_crop)

    Image.fromarray(rgb_crop).save(OUTDIR / "rgb_crop.png")
    np.save(OUTDIR / "height_crop_m.npy", height_crop)
    Image.fromarray((valid.astype(np.uint8) * 255)).save(OUTDIR / "height_valid_mask.png")
    Image.fromarray(colorize_depth(height_crop, valid)).save(OUTDIR / "height_crop_preview.png")

    payload = {
        "role": "r00_c06_context2048_mainline_rgbd_crop",
        "develop_only": True,
        "do_not_use_as_default": True,
        "inputs": {
            "rgb": str(RGB_PATH),
            "height": str(HEIGHT_PATH),
            "selection_summary": str(SOURCE_SUMMARY),
        },
        "selection": summary["selection"],
        "outputs": {
            "rgb_crop": str(OUTDIR / "rgb_crop.png"),
            "height_crop_npy": str(OUTDIR / "height_crop_m.npy"),
            "height_valid_mask": str(OUTDIR / "height_valid_mask.png"),
            "height_preview": str(OUTDIR / "height_crop_preview.png"),
        },
        "stats": {
            "shape_hw": [int(height_crop.shape[0]), int(height_crop.shape[1])],
            "valid_pixels": int(valid.sum()),
            "valid_ratio": float(valid.mean()),
            "height_min_m": float(np.nanmin(height_crop)),
            "height_max_m": float(np.nanmax(height_crop)),
        },
    }
    (OUTDIR / "summary.json").write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
