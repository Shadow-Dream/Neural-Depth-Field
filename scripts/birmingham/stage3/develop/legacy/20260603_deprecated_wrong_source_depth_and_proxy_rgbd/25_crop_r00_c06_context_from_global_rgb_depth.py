#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
EXTRACT_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/20260603_r00_c06_context_2048_pruned_overlay_extract_v1/summary.json"
RGB_PATH = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
DEPTH_PATH = ROOT / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/height/stage3_d2_fixed_window_completed_height_m.npy"
OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260603_r00_c06_context_global_rgb_depth_crop_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop the exact r00_c06 2048x2048 context directly from the global RGB canvas and global depth raster."
    )
    parser.add_argument("--extract-summary", type=Path, default=EXTRACT_SUMMARY)
    parser.add_argument("--rgb", type=Path, default=RGB_PATH)
    parser.add_argument("--depth", type=Path, default=DEPTH_PATH)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def encode_depth_u8(depth_m: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros(depth_m.shape, dtype=np.uint8)
    if not np.any(valid):
        return out
    lo = float(depth_m[valid].min())
    hi = float(depth_m[valid].max())
    if hi <= lo + 1.0e-6:
        out[valid] = 255
        return out
    norm = 1.0 - ((depth_m[valid] - lo) / (hi - lo))
    out[valid] = np.clip(norm * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    extract = load_json(args.extract_summary)
    x0, y0, x1, y1 = [int(v) for v in extract["selection"]["context_pixel_xyxy"]]

    rgb = Image.open(args.rgb).convert("RGB")
    depth = np.load(args.depth, mmap_mode="r")
    rgb_crop = np.asarray(rgb.crop((x0, y0, x1, y1)), dtype=np.uint8)
    depth_crop = np.asarray(depth[y0:y1, x0:x1], dtype=np.float32)
    valid = np.isfinite(depth_crop) & (depth_crop > 0.0)
    mask = (valid.astype(np.uint8) * 255)

    rgb_path = args.outdir / "rgb.png"
    depth_npy_path = args.outdir / "depth_m.npy"
    depth_png_path = args.outdir / "depth.png"
    mask_path = args.outdir / "mask.png"

    Image.fromarray(rgb_crop).save(rgb_path)
    np.save(depth_npy_path, depth_crop)
    Image.fromarray(encode_depth_u8(depth_crop, valid)).save(depth_png_path)
    Image.fromarray(mask).save(mask_path)

    summary = {
        "role": "r00_c06_context_global_rgb_depth_crop",
        "develop_only": True,
        "do_not_use_as_default": True,
        "inputs": {
            "extract_summary": str(args.extract_summary),
            "rgb": str(args.rgb),
            "depth": str(args.depth),
        },
        "selection": extract["selection"],
        "counts": {
            "crop_width": int(x1 - x0),
            "crop_height": int(y1 - y0),
            "valid_depth_pixels": int(valid.sum()),
            "valid_depth_ratio": float(valid.mean()),
        },
        "depth_range_m": {
            "min": float(depth_crop[valid].min()) if np.any(valid) else None,
            "max": float(depth_crop[valid].max()) if np.any(valid) else None,
        },
        "outputs": {
            "rgb_png": str(rgb_path),
            "depth_npy": str(depth_npy_path),
            "depth_png": str(depth_png_path),
            "mask_png": str(mask_path),
        },
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
