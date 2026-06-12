from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path("/data/data_jyz/uav/generation_workspace")
POINTER = ROOT / "outputs/birmingham/stage3/develop/CURRENT_AUTHORITATIVE_FULL_GENERATED_RASTER.json"
CONTEXT_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/20260603_r00_c06_context_2048_pruned_overlay_extract_v1/summary.json"
WATER_PREFILL_SUMMARY = ROOT / "outputs/birmingham/stage3/02_water_prefilled_depth_stage2_completed_v1/summary.json"
OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260603_r00_c06_context2048_topdown_rgbd_authoritative_v1"


def resolve_path(raw: str) -> Path:
    path = Path(raw)
    if path.exists():
        return path
    fixed = raw.replace("/file/share/data_jyz", "/data/data_jyz", 1)
    path = Path(fixed)
    if path.exists():
        return path
    raise FileNotFoundError(raw)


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
    r = np.clip(255.0 * np.abs(norm * 2.0 - 1.0), 0.0, 255.0).astype(np.uint8)
    g = np.clip(255.0 * (1.0 - np.abs(norm * 2.0 - 1.0)), 0.0, 255.0).astype(np.uint8)
    b = np.clip(255.0 * (1.0 - norm), 0.0, 255.0).astype(np.uint8)
    out[..., 0] = r
    out[..., 1] = g
    out[..., 2] = b
    out[~valid] = 0
    return out


def main() -> None:
    pointer = json.loads(POINTER.read_text())
    context_summary = json.loads(CONTEXT_SUMMARY.read_text())
    water_summary = json.loads(WATER_PREFILL_SUMMARY.read_text())

    depth_path = resolve_path(pointer["authoritative_topdown_depth_npy"])
    rgb_path = resolve_path(water_summary["rgb_canvas"])
    x0, y0, x1, y1 = [int(v) for v in context_summary["selection"]["context_pixel_xyxy"]]

    depth_full = np.load(depth_path).astype(np.float32)
    rgb_full = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if rgb_full is None:
        raise FileNotFoundError(str(rgb_path))
    if int((~np.isfinite(depth_full)).sum()) != 0:
        raise RuntimeError("Authoritative topdown depth contains NaN.")

    depth_crop = depth_full[y0:y1, x0:x1].copy()
    rgb_crop = rgb_full[y0:y1, x0:x1].copy()
    valid_mask = np.isfinite(depth_crop)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    rgb_out = OUTDIR / "rgb_crop.png"
    depth_preview_out = OUTDIR / "depth_crop_preview.png"
    depth_npy_out = OUTDIR / "depth_crop_m.npy"
    mask_out = OUTDIR / "depth_valid_mask.png"

    cv2.imwrite(str(rgb_out), rgb_crop)
    cv2.imwrite(str(depth_preview_out), cv2.cvtColor(colorize_depth(depth_crop), cv2.COLOR_RGB2BGR))
    np.save(depth_npy_out, depth_crop.astype(np.float32))
    cv2.imwrite(str(mask_out), valid_mask.astype(np.uint8) * 255)

    summary = {
        "role": "r00_c06_context2048_topdown_rgbd_from_authoritative_raster",
        "develop_only": True,
        "definition": "Crop the exact r00_c06 2048x2048 context directly from the canonical full-city RGB canvas and the current authoritative full generated top-down depth raster.",
        "inputs": {
            "pointer": str(POINTER),
            "context_summary": str(CONTEXT_SUMMARY),
            "water_prefill_summary": str(WATER_PREFILL_SUMMARY),
            "rgb_canvas": str(rgb_path),
            "topdown_depth_npy": str(depth_path),
        },
        "selection": {
            "tile_tag": context_summary["selection"]["tile_tag"],
            "context_size_px": int(context_summary["selection"]["context_size_px"]),
            "context_pixel_xyxy": [x0, y0, x1, y1],
            "context_world_xy_edges": context_summary["selection"]["context_world_xy_edges"],
        },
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
    (OUTDIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
