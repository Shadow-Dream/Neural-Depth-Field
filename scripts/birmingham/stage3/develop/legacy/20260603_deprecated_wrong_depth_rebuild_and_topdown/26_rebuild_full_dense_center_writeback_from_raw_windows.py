from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path("/data/data_jyz/uav/generation_workspace")
BASE_HEIGHT = ROOT / "outputs/birmingham/stage3/02_water_prefilled_depth_stage2_completed_v1/height/stage3_water_prefilled_height_m.npy"
BASE_DEPTH = ROOT / "outputs/birmingham/stage3/02_water_prefilled_depth_stage2_completed_v1/depth/stage3_water_prefilled_depth_m.npy"
WINDOWS_JSON = ROOT / "outputs/birmingham/stage3/04_infinidepth_remaining_dfs_window_plan_v1/tables/windows.json"
BATCHES_JSON = ROOT / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/tables/nonoverlap_batches.json"
RAW_WINDOWS = ROOT / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/windows"
OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260603_rebuilt_full_dense_center_writeback_v1"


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
    r = np.clip(255.0 * np.abs(norm * 2.0 - 1.0), 0.0, 255.0).astype(np.uint8)
    g = np.clip(255.0 * (1.0 - np.abs(norm * 2.0 - 1.0)), 0.0, 255.0).astype(np.uint8)
    b = np.clip(255.0 * (1.0 - norm), 0.0, 255.0).astype(np.uint8)
    out[..., 0] = r
    out[..., 1] = g
    out[..., 2] = b
    out[~valid] = 0
    return out


def load_windows() -> list[dict]:
    obj = json.loads(WINDOWS_JSON.read_text())
    return obj if isinstance(obj, list) else obj["windows"]


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for sub in ("height", "depth", "mask", "review"):
        (OUTDIR / sub).mkdir(exist_ok=True)

    base_height = np.load(BASE_HEIGHT).astype(np.float32)
    base_depth = np.load(BASE_DEPTH).astype(np.float32)
    windows = load_windows()
    batch_plan = json.loads(BATCHES_JSON.read_text())

    rebuilt_height = base_height.copy()
    rebuilt_depth = base_depth.copy()
    write_count = np.zeros(base_height.shape, dtype=np.uint16)

    total_center_pixels = 0
    total_written_pixels = 0
    write_records: list[dict] = []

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
            pred_depth = np.load(pred_root / "pred_depth_metric.npy")

            center_height = pred_height[ly0:ly1, lx0:lx1]
            center_depth = pred_depth[ly0:ly1, lx0:lx1]
            center_valid = np.isfinite(center_height) & np.isfinite(center_depth)

            total_center_pixels += int(center_valid.size)
            total_written_pixels += int(center_valid.sum())

            target_h = rebuilt_height[cy0:cy1, cx0:cx1]
            target_d = rebuilt_depth[cy0:cy1, cx0:cx1]
            target_h[center_valid] = center_height[center_valid]
            target_d[center_valid] = center_depth[center_valid]
            write_count[cy0:cy1, cx0:cx1][center_valid] += 1

            write_records.append(
                {
                    "batch_index": batch_index,
                    "window_index": int(window_index),
                    "crop_xyxy": [x0, y0, x1, y1],
                    "center_xyxy": [cx0, cy0, cx1, cy1],
                    "center_pixels": int(center_valid.size),
                    "written_pixels": int(center_valid.sum()),
                }
            )

    final_valid = np.isfinite(rebuilt_height) & np.isfinite(rebuilt_depth)
    valid_mask = (final_valid.astype(np.uint8) * 255)
    cv2.imwrite(str(OUTDIR / "mask" / "rebuilt_valid_mask.png"), valid_mask)

    np.save(OUTDIR / "height" / "rebuilt_full_dense_center_writeback_height_m.npy", rebuilt_height.astype(np.float32))
    np.save(OUTDIR / "depth" / "rebuilt_full_dense_center_writeback_depth_m.npy", rebuilt_depth.astype(np.float32))

    preview = colorize_height(rebuilt_height)
    preview_small = cv2.resize(
        preview,
        (rebuilt_height.shape[1] // 8, rebuilt_height.shape[0] // 8),
        interpolation=cv2.INTER_AREA,
    )
    cv2.imwrite(
        str(OUTDIR / "review" / "rebuilt_full_dense_center_writeback_height_preview_1_8.png"),
        cv2.cvtColor(preview_small, cv2.COLOR_RGB2BGR),
    )

    summary = {
        "role": "rebuilt_full_dense_center_writeback_from_raw_windows",
        "develop_only": True,
        "do_not_use_as_default": True,
        "definition": (
            "Initialize from stage3/02 full-city water-prefilled height/depth, then apply direct center overwrite "
            "from stage3/05 raw per-window predictions in nonoverlap batch order. No global_target/no_depth/fallback logic."
        ),
        "inputs": {
            "base_height": str(BASE_HEIGHT),
            "base_depth": str(BASE_DEPTH),
            "windows_json": str(WINDOWS_JSON),
            "batch_plan": str(BATCHES_JSON),
            "raw_windows_root": str(RAW_WINDOWS),
        },
        "counts": {
            "window_count": int(len(windows)),
            "batch_count": int(batch_plan["batch_count"]),
            "total_center_pixels": int(total_center_pixels),
            "total_written_pixels": int(total_written_pixels),
            "final_height_nan": int((~np.isfinite(rebuilt_height)).sum()),
            "final_depth_nan": int((~np.isfinite(rebuilt_depth)).sum()),
            "final_valid_pixels": int(final_valid.sum()),
            "write_count_zero_pixels": int((write_count == 0).sum()),
            "write_count_gt1_pixels": int((write_count > 1).sum()),
            "write_count_max": int(write_count.max()),
        },
        "outputs": {
            "height_npy": str(OUTDIR / "height" / "rebuilt_full_dense_center_writeback_height_m.npy"),
            "depth_npy": str(OUTDIR / "depth" / "rebuilt_full_dense_center_writeback_depth_m.npy"),
            "valid_mask_png": str(OUTDIR / "mask" / "rebuilt_valid_mask.png"),
            "height_preview_png": str(OUTDIR / "review" / "rebuilt_full_dense_center_writeback_height_preview_1_8.png"),
        },
        "sample_records": write_records[:16],
    }
    (OUTDIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
