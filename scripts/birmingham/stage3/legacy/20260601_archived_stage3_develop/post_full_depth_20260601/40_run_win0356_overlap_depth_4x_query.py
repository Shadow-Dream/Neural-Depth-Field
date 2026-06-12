#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT = Path("/data/data_jyz/uav/generation_workspace")
INF_ROOT = Path("/data/data_jyz/uav/third_party/InfiniDepth")

INITIAL_INPUT_CURRENT = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/manifests/initial_input_current.json"
SUPERRES_CURRENT = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/manifests/superres_current.json"
WINDOWS_PATH = ROOT / "outputs/birmingham/stage3/27_infinidepth_remaining_dfs_window_plan_v1/tables/windows.json"
GLOBAL_RGB = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
GLOBAL_HEIGHT = ROOT / "outputs/birmingham/stage3/12_water_prefilled_depth_stage2_completed_v1/height/stage3_water_prefilled_height_m.npy"
CKPT_PATH = ROOT / "outputs/birmingham/stage3/60_b1_overlap_consistency_continuation_v1/workspace/outputs/infinidepth_depthsensor/D2_b1_epoch035_overlap_consistency_w005_e15/selected_epoch_checkpoints/epoch015.ckpt"
OUT = ROOT / "outputs/birmingham/stage3/69_win0356_overlap_depth_4x_query_v1"

CROP_W = 672
CROP_H = 512
UPSCALE = 4
UPSAMPLED_W = CROP_W * UPSCALE
UPSAMPLED_H = CROP_H * UPSCALE
EPS = 1.0e-6


def load_stage3_module():
    path = ROOT / "scripts/stage3/17_run_infinidepth_original_true_invalid_completion.py"
    spec = importlib.util.spec_from_file_location("stage3_completion", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_shared_path(path: str | Path) -> Path:
    text = str(path)
    prefix = "/file/share/data_jyz/uav/generation_workspace"
    if text.startswith(prefix):
        text = str(ROOT) + text[len(prefix) :]
    return Path(text)


def crop_intersection(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    x0 = max(ax0, bx0)
    y0 = max(ay0, by0)
    x1 = min(ax1, bx1)
    y1 = min(ay1, by1)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def dense_query(h: int, w: int, device: torch.device) -> torch.Tensor:
    ys = ((torch.arange(h, device=device, dtype=torch.float32) + 0.5) / float(h)) * 2.0 - 1.0
    xs = ((torch.arange(w, device=device, dtype=torch.float32) + 0.5) / float(w)) * 2.0 - 1.0
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([grid_y, grid_x], dim=-1).reshape(1, -1, 2).contiguous()


def colorize_height(height: np.ndarray, valid: np.ndarray) -> np.ndarray:
    vals = height[valid & np.isfinite(height)]
    if vals.size == 0:
        lo, hi = 0.0, 1.0
    else:
        lo, hi = np.percentile(vals, [1, 99])
        if hi <= lo:
            hi = lo + 1.0
    norm = np.zeros(height.shape, dtype=np.float32)
    ok = valid & np.isfinite(height)
    norm[ok] = np.clip((height[ok] - float(lo)) / max(float(hi - lo), EPS), 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8)
    vis = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    vis[~ok] = (255, 0, 255)
    return vis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run D2 on all DFS depth windows overlapping RGB win0356, with 4x native query density.")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--checkpoint", type=Path, default=CKPT_PATH)
    parser.add_argument("--windows", type=Path, default=WINDOWS_PATH)
    parser.add_argument("--global-rgb", type=Path, default=GLOBAL_RGB)
    parser.add_argument("--global-height", type=Path, default=GLOBAL_HEIGHT)
    parser.add_argument("--initial-input-current", type=Path, default=INITIAL_INPUT_CURRENT)
    parser.add_argument("--superres-current", type=Path, default=SUPERRES_CURRENT)
    parser.add_argument("--prompt-points", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=20260607)
    parser.add_argument("--batch-forward-size", type=int, default=200000)
    parser.add_argument("--max-windows", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    os.environ.setdefault("PYTHONPATH", str(INF_ROOT))
    if str(INF_ROOT) not in sys.path:
        sys.path.insert(0, str(INF_ROOT))

    from InfiniDepth.model.model import _InferenceState
    from InfiniDepth.utils.model_utils import build_model

    mod = load_stage3_module()
    mod.PROMPT_POINTS = int(args.prompt_points)

    args.out.mkdir(parents=True, exist_ok=True)
    for sub in ("inputs", "predictions", "reviews", "tables"):
        (args.out / sub).mkdir(exist_ok=True)

    initial = read_json(args.initial_input_current)
    initial_summary = read_json(normalize_shared_path(initial["current_initial_input"]))
    win = initial_summary["window"]
    rgb_box = (int(win["x0"]), int(win["y0"]), int(win["x1"]), int(win["y1"]))

    superres = read_json(args.superres_current)
    with open(args.windows, "r", encoding="utf-8") as f:
        windows = json.load(f)

    overlap_windows = []
    for w in windows:
        crop = (int(w["x0"]), int(w["y0"]), int(w["x1"]), int(w["y1"]))
        inter = crop_intersection(rgb_box, crop)
        if inter is None:
            continue
        overlap_windows.append(
            {
                "window_index": int(w["window_index"]),
                "crop_xyxy": list(crop),
                "overlap_xyxy": list(inter),
                "overlap_area": int((inter[2] - inter[0]) * (inter[3] - inter[1])),
            }
        )
    overlap_windows.sort(key=lambda item: (item["crop_xyxy"][1], item["crop_xyxy"][0], item["window_index"]))
    if args.max_windows is not None:
        overlap_windows = overlap_windows[: int(args.max_windows)]

    rgb_bgr = cv2.imread(str(args.global_rgb), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise FileNotFoundError(args.global_rgb)
    global_rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    global_height = np.load(args.global_height).astype(np.float32)

    device = torch.device("cuda")
    model = build_model("InfiniDepth_DepthSensor", model_path=str(args.checkpoint))
    query = dense_query(UPSAMPLED_H, UPSAMPLED_W, device)

    records = []
    t0 = time.time()
    for ordinal, item in enumerate(overlap_windows):
        x0, y0, x1, y1 = item["crop_xyxy"]
        rgb_crop = global_rgb[y0:y1, x0:x1]
        height_crop = global_height[y0:y1, x0:x1]
        height_filled, valid, final_invalid, prep = mod.preprocess_height_crop(height_crop)
        camera_height_m, camera_stats = mod.camera_height_for_crop(height_filled, valid)
        camera_depth = np.zeros_like(height_filled, dtype=np.float32)
        camera_depth[valid] = camera_height_m - height_filled[valid]
        valid &= np.isfinite(camera_depth) & (camera_depth > EPS)
        camera_depth[~valid] = 0.0
        prompt_depth, prompt_mask = mod.sample_prompt_depth(
            camera_depth,
            valid,
            n=int(args.prompt_points),
            seed=int(args.seed) + int(item["window_index"]) * 1000003,
        )
        if int(prompt_mask.sum()) == 0:
            raise ValueError(f"No valid prompt points for window {item['window_index']}")

        image = mod.torch_image_from_rgb(rgb_crop, device=device)
        gt_disp = torch.from_numpy(mod.depth_to_disparity_np(camera_depth)).unsqueeze(0).unsqueeze(0).float().to(device)
        prompt_disp = torch.from_numpy(mod.depth_to_disparity_np(prompt_depth)).unsqueeze(0).unsqueeze(0).float().to(device)
        gt_mask = torch.from_numpy(valid.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device) > 0.5
        prompt_mask_t = torch.from_numpy(prompt_mask.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device) > 0.5

        state = _InferenceState(
            gt_depth=gt_disp,
            gt_depth_mask=gt_mask,
            prompt_depth=prompt_disp,
            prompt_mask=prompt_mask_t,
            query_coord=query,
        )
        state = model._prepare_inference(state)
        with torch.no_grad():
            raw_pred = model.batch_forward(
                image,
                query,
                prompt_depth=state.prompt_depth,
                prompt_mask=state.prompt_mask,
                bsize=int(args.batch_forward_size),
                return_dino_tokens=False,
            )
        raw_pred_grid = raw_pred.detach().view(UPSAMPLED_H, UPSAMPLED_W).cpu().numpy().astype(np.float32)
        reference_meta = float(state.reference_meta.squeeze().detach().cpu().item())
        completed_disp = raw_pred_grid * reference_meta
        pred_valid = np.isfinite(completed_disp) & (completed_disp > EPS)
        pred_depth = np.zeros_like(completed_disp, dtype=np.float32)
        pred_depth[pred_valid] = 1.0 / completed_disp[pred_valid]
        pred_height = np.full_like(pred_depth, np.nan, dtype=np.float32)
        pred_height[pred_valid] = camera_height_m - pred_depth[pred_valid]

        local_overlap = (
            (item["overlap_xyxy"][0] - x0) * UPSCALE,
            (item["overlap_xyxy"][1] - y0) * UPSCALE,
            (item["overlap_xyxy"][2] - x0) * UPSCALE,
            (item["overlap_xyxy"][3] - y0) * UPSCALE,
        )
        win0356_local_1024 = (
            item["overlap_xyxy"][0] - rgb_box[0],
            item["overlap_xyxy"][1] - rgb_box[1],
            item["overlap_xyxy"][2] - rgb_box[0],
            item["overlap_xyxy"][3] - rgb_box[1],
        )
        win0356_local_4096 = tuple(v * UPSCALE for v in win0356_local_1024)

        stem = f"win{item['window_index']:04d}_x{x0}_y{y0}"
        pred_path = args.out / "predictions" / f"{stem}_pred_height_4x.npy"
        pred_overlap_path = args.out / "predictions" / f"{stem}_pred_height_4x_overlap.npy"
        np.save(pred_path, pred_height.astype(np.float32))
        np.save(
            pred_overlap_path,
            pred_height[local_overlap[1] : local_overlap[3], local_overlap[0] : local_overlap[2]].astype(np.float32),
        )

        input_rgb_path = args.out / "inputs" / f"{stem}_rgb.png"
        input_height_path = args.out / "inputs" / f"{stem}_height_input.npy"
        np.save(input_height_path, height_crop.astype(np.float32))
        cv2.imwrite(str(input_rgb_path), cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2BGR))

        review_path = args.out / "reviews" / f"{stem}_pred_height_4x_vis.png"
        vis = colorize_height(pred_height, pred_valid)
        cv2.imwrite(str(review_path), vis)

        records.append(
            {
                "window_index": int(item["window_index"]),
                "crop_xyxy": item["crop_xyxy"],
                "overlap_xyxy_global": item["overlap_xyxy"],
                "overlap_xyxy_in_window_4x": list(local_overlap),
                "overlap_xyxy_in_win0356_1024": list(win0356_local_1024),
                "overlap_xyxy_in_win0356_4096": list(win0356_local_4096),
                "overlap_area": int(item["overlap_area"]),
                "reference_meta": reference_meta,
                "camera_height_m": float(camera_height_m),
                "valid_pixels_for_gt_depth": int(valid.sum()),
                "prompt_points": int(prompt_mask.sum()),
                "pred_valid_pixels": int(pred_valid.sum()),
                "prediction_height_4x_npy": str(pred_path),
                "prediction_height_4x_overlap_npy": str(pred_overlap_path),
                "input_rgb": str(input_rgb_path),
                "input_height": str(input_height_path),
                "review_vis": str(review_path),
                **prep,
                **camera_stats,
            }
        )
        print(
            json.dumps(
                {
                    "processed": ordinal + 1,
                    "total": len(overlap_windows),
                    "window_index": int(item["window_index"]),
                    "elapsed_sec": time.time() - t0,
                }
            ),
            flush=True,
        )
        del image, gt_disp, prompt_disp, gt_mask, prompt_mask_t, state, raw_pred
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {
        "role": "win0356_overlap_depth_4x_query",
        "window0356_global_xyxy": list(rgb_box),
        "window0356_rgb": str(initial["rgb"]),
        "window0356_nb2_4096_rgb": str(normalize_shared_path(superres["rgb_4096_nb2"])),
        "checkpoint": str(args.checkpoint),
        "upscale_query_factor": UPSCALE,
        "query_hw": [UPSAMPLED_H, UPSAMPLED_W],
        "overlap_window_count": len(records),
        "records": records,
    }
    (args.out / "tables" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
