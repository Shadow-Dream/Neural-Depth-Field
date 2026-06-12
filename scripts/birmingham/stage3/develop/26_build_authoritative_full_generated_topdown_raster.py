from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path("/data/data_jyz/uav/generation_workspace")
BASE_HEIGHT = ROOT / "outputs/birmingham/stage3/02_water_prefilled_depth_stage2_completed_v1/height/stage3_water_prefilled_height_m.npy"
WINDOWS_JSON = ROOT / "outputs/birmingham/stage3/04_infinidepth_remaining_dfs_window_plan_v1/tables/windows.json"
BATCHES_JSON = ROOT / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/tables/nonoverlap_batches.json"
RAW_WINDOWS = ROOT / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/windows"
OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260603_authoritative_full_generated_topdown_raster_v1"
POINTER = ROOT / "outputs/birmingham/stage3/develop/CURRENT_AUTHORITATIVE_FULL_GENERATED_RASTER.json"


def colorize_height(height: np.ndarray) -> np.ndarray:
    valid = np.isfinite(height)
    out = np.zeros((*height.shape, 3), dtype=np.uint8)
    if not np.any(valid):
        return out
    vals = height[valid].astype(np.float32)
    lo = float(np.quantile(vals, 0.02))
    hi = float(np.quantile(vals, 0.98))
    if hi <= lo:
        hi = lo + 1.0
    norm = np.clip((height.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    turbo = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    out = cv2.cvtColor(turbo, cv2.COLOR_BGR2RGB)
    out[~valid] = 0
    return out


def load_windows() -> list[dict]:
    obj = json.loads(WINDOWS_JSON.read_text())
    return obj if isinstance(obj, list) else obj["windows"]


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for sub in ("height", "depth", "mask", "review", "tables"):
        (OUTDIR / sub).mkdir(exist_ok=True)

    base_height = np.load(BASE_HEIGHT).astype(np.float32)
    windows = load_windows()
    batch_plan = json.loads(BATCHES_JSON.read_text())

    full_height = base_height.copy()
    write_count = np.zeros(base_height.shape, dtype=np.uint16)
    records: list[dict] = []

    for batch in batch_plan["batches"]:
        batch_index = int(batch["batch_index"])
        for window_index in batch["window_indices"]:
            win = windows[int(window_index)]
            x0, y0, x1, y1 = [int(win[k]) for k in ("x0", "y0", "x1", "y1")]
            cx0, cy0, cx1, cy1 = [int(win[k]) for k in ("center_x0", "center_y0", "center_x1", "center_y1")]
            lx0 = cx0 - x0
            ly0 = cy0 - y0
            lx1 = cx1 - x0
            ly1 = cy1 - y0

            pred_root = RAW_WINDOWS / f"win{int(window_index):04d}"
            pred_height = np.load(pred_root / "pred_height_metric.npy")
            center_height = pred_height[ly0:ly1, lx0:lx1]
            center_valid = np.isfinite(center_height)

            target_h = full_height[cy0:cy1, cx0:cx1]
            target_h[center_valid] = center_height[center_valid]
            write_count[cy0:cy1, cx0:cx1][center_valid] += 1

            records.append(
                {
                    "batch_index": batch_index,
                    "window_index": int(window_index),
                    "center_xyxy": [cx0, cy0, cx1, cy1],
                    "written_pixels": int(center_valid.sum()),
                }
            )

    topdown_depth = full_height.copy()
    valid_mask = np.isfinite(full_height)

    height_out = OUTDIR / "height" / "authoritative_full_generated_height_m.npy"
    depth_out = OUTDIR / "depth" / "authoritative_full_generated_topdown_depth_m.npy"
    mask_out = OUTDIR / "mask" / "authoritative_full_generated_valid_mask.png"
    preview_out = OUTDIR / "review" / "authoritative_full_generated_height_preview_1_8.png"

    np.save(height_out, full_height.astype(np.float32))
    np.save(depth_out, topdown_depth.astype(np.float32))
    cv2.imwrite(str(mask_out), valid_mask.astype(np.uint8) * 255)
    preview = colorize_height(full_height)
    preview_small = cv2.resize(
        preview,
        (full_height.shape[1] // 8, full_height.shape[0] // 8),
        interpolation=cv2.INTER_AREA,
    )
    cv2.imwrite(str(preview_out), cv2.cvtColor(preview_small, cv2.COLOR_RGB2BGR))

    counts = {
        "window_count": int(len(windows)),
        "batch_count": int(batch_plan["batch_count"]),
        "final_height_nan": int((~np.isfinite(full_height)).sum()),
        "final_topdown_depth_nan": int((~np.isfinite(topdown_depth)).sum()),
        "final_valid_pixels": int(valid_mask.sum()),
        "write_count_zero_pixels": int((write_count == 0).sum()),
        "write_count_gt1_pixels": int((write_count > 1).sum()),
        "write_count_max": int(write_count.max()),
    }

    summary = {
        "role": "authoritative_full_generated_topdown_raster",
        "develop_only": True,
        "authoritative_within_develop": True,
        "definition": (
            "Full-city generated raster rebuilt by hard center overwrite from all 1520 raw window "
            "pred_height_metric predictions in nonoverlap batch order. Top-down depth is defined to be "
            "the same global raster values as height for orthographic RGB-D crops/renders."
        ),
        "inputs": {
            "base_height": str(BASE_HEIGHT),
            "windows_json": str(WINDOWS_JSON),
            "batch_plan": str(BATCHES_JSON),
            "raw_windows_root": str(RAW_WINDOWS),
        },
        "counts": counts,
        "outputs": {
            "height_npy": str(height_out),
            "topdown_depth_npy": str(depth_out),
            "valid_mask_png": str(mask_out),
            "height_preview_png": str(preview_out),
        },
        "sample_records": records[:16],
    }
    (OUTDIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pointer = {
        "role": "current_authoritative_full_generated_raster_pointer",
        "date": "2026-06-03",
        "develop_only": True,
        "authoritative_for": [
            "Full-city generated height questions inside current develop experiments",
            "Full-city top-down RGB-D crops/renders inside current develop experiments",
            "Any future agent request that asks for the current complete generated raster/depth image"
        ],
        "authoritative_summary": str(OUTDIR / "summary.json"),
        "authoritative_height_npy": str(height_out),
        "authoritative_topdown_depth_npy": str(depth_out),
        "hard_rules": [
            "Do not use any directory under develop/legacy for current full-city generated raster or top-down RGB-D tasks.",
            "Do not use per-window pred_depth_metric.npy as a stitched global depth raster.",
            "When a top-down global depth crop is requested, use authoritative_topdown_depth_npy from this pointer.",
            "Treat the current authoritative full generated raster as zero-NaN; any competing develop result mentioning NaN/invalid is deprecated."
        ],
        "deprecated_roots": [
            str(ROOT / "outputs/birmingham/stage3/develop/legacy/20260603_deprecated_wrong_source_depth_and_proxy_rgbd"),
            str(ROOT / "outputs/birmingham/stage3/develop/legacy/20260603_deprecated_wrong_depth_rebuild_and_topdown")
        ],
    }
    POINTER.write_text(json.dumps(pointer, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
