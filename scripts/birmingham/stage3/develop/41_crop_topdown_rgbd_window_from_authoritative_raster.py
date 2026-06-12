from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path("/data/data_jyz/uav/generation_workspace")
POINTER = ROOT / "outputs/birmingham/stage3/CURRENT_FULL_GENERATED_RASTER.json"
WINDOWS_JSON = ROOT / "outputs/birmingham/stage3/04_infinidepth_remaining_dfs_window_plan_v1/tables/windows.json"
RGB_CANVAS = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
DEFAULT_OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260604_win0356_topdown_rgbd_authoritative_crop_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop one Stage 3 window as top-down RGBD from the current authoritative full generated raster."
    )
    parser.add_argument("--window-index", type=int, default=356)
    parser.add_argument("--pointer", type=Path, default=POINTER)
    parser.add_argument("--windows-json", type=Path, default=WINDOWS_JSON)
    parser.add_argument("--rgb-canvas", type=Path, default=RGB_CANVAS)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    return parser.parse_args()


def colorize_depth(depth_m: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth_m)
    out = np.zeros((*depth_m.shape, 3), dtype=np.uint8)
    if not np.any(valid):
        return out
    values = depth_m[valid].astype(np.float32)
    lo = float(np.quantile(values, 0.02))
    hi = float(np.quantile(values, 0.98))
    if hi <= lo:
        hi = lo + 1.0
    norm = np.clip((depth_m.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    out[..., 0] = np.clip(255.0 * np.abs(norm * 2.0 - 1.0), 0.0, 255.0).astype(np.uint8)
    out[..., 1] = np.clip(255.0 * (1.0 - np.abs(norm * 2.0 - 1.0)), 0.0, 255.0).astype(np.uint8)
    out[..., 2] = np.clip(255.0 * (1.0 - norm), 0.0, 255.0).astype(np.uint8)
    return out


def main() -> None:
    args = parse_args()
    pointer = json.loads(args.pointer.read_text(encoding="utf-8"))
    windows = json.loads(args.windows_json.read_text(encoding="utf-8"))
    matches = [w for w in windows if int(w["window_index"]) == int(args.window_index)]
    if not matches:
        raise ValueError(f"window_index not found: {args.window_index}")
    win = matches[0]

    depth_path = Path(pointer["authoritative_topdown_depth_npy"])
    depth_full = np.load(depth_path).astype(np.float32)
    if int((~np.isfinite(depth_full)).sum()) != 0:
        raise RuntimeError("Authoritative topdown depth contains NaN")

    rgb_full = cv2.imread(str(args.rgb_canvas), cv2.IMREAD_COLOR)
    if rgb_full is None:
        raise FileNotFoundError(str(args.rgb_canvas))

    x0, y0, x1, y1 = [int(win[k]) for k in ("x0", "y0", "x1", "y1")]
    depth_crop = depth_full[y0:y1, x0:x1].copy()
    rgb_crop = rgb_full[y0:y1, x0:x1].copy()
    valid_mask = np.isfinite(depth_crop)

    args.outdir.mkdir(parents=True, exist_ok=True)
    rgb_out = args.outdir / "rgb_crop.png"
    depth_preview_out = args.outdir / "depth_crop_preview.png"
    depth_npy_out = args.outdir / "depth_crop_m.npy"
    mask_out = args.outdir / "depth_valid_mask.png"

    cv2.imwrite(str(rgb_out), rgb_crop)
    cv2.imwrite(str(depth_preview_out), cv2.cvtColor(colorize_depth(depth_crop), cv2.COLOR_RGB2BGR))
    np.save(depth_npy_out, depth_crop.astype(np.float32))
    cv2.imwrite(str(mask_out), valid_mask.astype(np.uint8) * 255)

    summary = {
        "role": "topdown_rgbd_window_crop_from_authoritative_raster",
        "window_index": int(args.window_index),
        "definition": "Crop one Stage 3 window directly from the current authoritative full-city RGB canvas and authoritative top-down depth raster.",
        "inputs": {
            "pointer": str(args.pointer),
            "windows_json": str(args.windows_json),
            "rgb_canvas": str(args.rgb_canvas),
            "topdown_depth_npy": str(depth_path),
        },
        "window": win,
        "verification": {
            "loaded_full_depth_nan": int((~np.isfinite(depth_full)).sum()),
            "crop_depth_nan": int((~np.isfinite(depth_crop)).sum()),
            "crop_valid_pixels": int(valid_mask.sum()),
            "crop_total_pixels": int(valid_mask.size),
        },
        "outputs": {
            "rgb_crop_png": str(rgb_out),
            "depth_preview_png": str(depth_preview_out),
            "depth_crop_npy": str(depth_npy_out),
            "valid_mask_png": str(mask_out),
        },
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
