#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.stage3 import current_d2_common as common


ROOT = Path("/data/data_jyz/uav/generation_workspace")
INF_ROOT = Path("/data/data_jyz/uav/third_party/InfiniDepth")

RGB_PATH = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
HEIGHT_PATH = ROOT / "outputs/birmingham/stage3/02_water_prefilled_depth_stage2_completed_v1/height/stage3_water_prefilled_height_m.npy"
NO_DEPTH_MASK_PATH = ROOT / "outputs/birmingham/stage3/03_no_depth_sea_estuary_sam3_no_pure_river_v1/mask/sea_estuary_no_depth_raw_plus_exterior_no_pure_river.png"
WINDOWS_PATH = ROOT / "outputs/birmingham/stage3/04_infinidepth_remaining_dfs_window_plan_v1/tables/windows.json"
CKPT_PATH = ROOT / "outputs/birmingham/stage3/model_d2_overlap_consistency_checkpoint_v1/workspace/outputs/infinidepth_depthsensor/D2_b1_epoch035_overlap_consistency_w005_e15/selected_epoch_checkpoints/epoch015.ckpt"
OUT = ROOT / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1"

CROP_W = 672
CROP_H = 512
EPS = common.EPS


def read_mask(path: Path) -> np.ndarray:
    arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise FileNotFoundError(path)
    return arr > 0


def boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)


def build_nonoverlap_batches(windows: list[dict], max_batch_windows: int) -> list[list[int]]:
    remaining = list(range(len(windows)))
    batches: list[list[int]] = []
    boxes = [(int(w["x0"]), int(w["y0"]), int(w["x1"]), int(w["y1"])) for w in windows]
    while remaining:
        batch: list[int] = []
        batch_boxes: list[tuple[int, int, int, int]] = []
        keep: list[int] = []
        for idx in remaining:
            box = boxes[idx]
            if len(batch) < max_batch_windows and all(not boxes_overlap(box, prev) for prev in batch_boxes):
                batch.append(idx)
                batch_boxes.append(box)
            else:
                keep.append(idx)
        batches.append(batch)
        remaining = keep
    return batches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the D2 global fixed-window completion flow on multiple GPUs, saving raw dense predictions and feature pyramid per window."
    )
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--rgb", type=Path, default=RGB_PATH)
    parser.add_argument("--height", type=Path, default=HEIGHT_PATH)
    parser.add_argument("--windows", type=Path, default=WINDOWS_PATH)
    parser.add_argument("--no-depth-mask", type=Path, default=NO_DEPTH_MASK_PATH)
    parser.add_argument("--checkpoint", type=Path, default=CKPT_PATH)
    parser.add_argument("--prompt-points", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=20260606)
    parser.add_argument("--batch-forward-size", type=int, default=12000)
    parser.add_argument("--max-batch-windows", type=int, default=6)
    parser.add_argument("--save-every-batches", type=int, default=10)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--feature-dtype", choices=["fp32", "fp16"], default="fp16")
    parser.add_argument("--gpu-ids", default="2,3,4,5,6,7")
    return parser.parse_args()


def worker_loop(
    gpu_id: int,
    checkpoint: str,
    batch_forward_size: int,
    feature_dtype_name: str,
    task_q: mp.Queue,
    result_q: mp.Queue,
) -> None:
    os.environ.setdefault("PYTHONPATH", str(INF_ROOT))
    if str(INF_ROOT) not in sys.path:
        sys.path.insert(0, str(INF_ROOT))
    import torch

    from InfiniDepth.model.model import _InferenceState
    from InfiniDepth.utils.model_utils import build_model

    feature_dtype = torch.float16 if feature_dtype_name == "fp16" else torch.float32
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    model = build_model("InfiniDepth_DepthSensor", model_path=checkpoint)

    while True:
        job = task_q.get()
        if job is None:
            break

        rgb_crop = job["rgb_crop"]
        camera_depth = job["camera_depth"]
        valid = job["valid_mask"]
        prompt_depth = job["prompt_depth"]
        prompt_mask = job["prompt_mask"]
        camera_height_m = float(job["camera_height_m"])
        query_np = job["query_np"]
        outdir = Path(job["outdir"])

        image = common.torch_image_from_rgb(rgb_crop, device=device)
        gt_disp = torch.from_numpy(common.depth_to_disparity_np(camera_depth)).unsqueeze(0).unsqueeze(0).float().to(device)
        prompt_disp = torch.from_numpy(common.depth_to_disparity_np(prompt_depth)).unsqueeze(0).unsqueeze(0).float().to(device)
        gt_mask = torch.from_numpy(valid.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device) > 0.5
        prompt_mask_t = torch.from_numpy(prompt_mask.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device) > 0.5
        query = torch.from_numpy(query_np).to(device=device, dtype=torch.float32)

        state = _InferenceState(
            gt_depth=gt_disp,
            gt_depth_mask=gt_mask,
            prompt_depth=prompt_disp,
            prompt_mask=prompt_mask_t,
            query_coord=query,
        )
        state = model._prepare_inference(state)

        feat_state = _InferenceState(prompt_depth=state.prompt_depth, prompt_mask=state.prompt_mask)
        features, basic_feat, patch_h, patch_w, dino_tokens = model._prepare_backbone_features(image, feat_state)
        feat = model.depth_implicit_head._encode_feat(features, patch_h, patch_w)

        n = query.shape[1]
        ql = 0
        preds = []
        while ql < n:
            qr = min(ql + int(batch_forward_size), n)
            pred = model.depth_implicit_head._decode_dpt(feat, basic_feat, query[:, ql:qr, :])
            preds.append(pred)
            ql = qr
        raw_pred = torch.cat(preds, dim=1)
        raw_pred_grid = raw_pred.detach().view(1, CROP_H, CROP_W).cpu().numpy().astype(np.float32)[0]
        reference_meta = float(state.reference_meta.detach().view(1, -1).cpu().numpy().astype(np.float32)[0, 0])

        pred_depth, pred_disparity = model._postprocess_inference(raw_pred, image, state)
        pred_depth_grid = pred_depth.detach().view(1, CROP_H, CROP_W).cpu().numpy().astype(np.float32)[0]
        pred_disparity_grid = pred_disparity.detach().view(1, CROP_H, CROP_W).cpu().numpy().astype(np.float32)[0]
        warped_prompt_disparity_grid = state.prompt_depth.detach().view(1, CROP_H, CROP_W).cpu().numpy().astype(np.float32)[0]
        warped_prompt_mask_grid = state.prompt_mask.detach().view(1, CROP_H, CROP_W).cpu().numpy().astype(np.uint8)[0]

        warped_gt_disp = gt_disp[0, 0].detach().cpu().numpy().astype(np.float32) / max(reference_meta, 1.0e-3)
        valid_gt = gt_mask[0, 0].detach().cpu().numpy() > 0.5
        completed_disp_warped = np.where(valid_gt, warped_gt_disp, raw_pred_grid).astype(np.float32)
        completed_disp = completed_disp_warped * reference_meta
        completed_depth = np.zeros_like(completed_disp, dtype=np.float32)
        pred_valid = np.isfinite(completed_disp) & (completed_disp > EPS)
        completed_depth[pred_valid] = 1.0 / completed_disp[pred_valid]
        completed_crop = np.full_like(completed_depth, np.nan, dtype=np.float32)
        completed_crop[pred_valid] = camera_height_m - completed_depth[pred_valid]

        outdir.mkdir(parents=True, exist_ok=True)
        np.save(outdir / "pred_disparity_warped_raw.npy", raw_pred_grid.astype(np.float32))
        np.save(outdir / "pred_disparity_metric.npy", pred_disparity_grid.astype(np.float32))
        np.save(outdir / "pred_depth_metric.npy", pred_depth_grid.astype(np.float32))
        np.save(outdir / "pred_height_metric.npy", completed_crop.astype(np.float32))
        np.save(outdir / "camera_depth_input.npy", camera_depth.astype(np.float32))
        np.save(outdir / "prompt_depth_input.npy", prompt_depth.astype(np.float32))
        np.save(outdir / "warped_prompt_disparity.npy", warped_prompt_disparity_grid.astype(np.float32))
        np.save(outdir / "reference_meta.npy", np.asarray([reference_meta], dtype=np.float32))
        cv2.imwrite(str(outdir / "valid_mask.png"), valid.astype(np.uint8) * 255)
        cv2.imwrite(str(outdir / "prompt_mask.png"), prompt_mask.astype(np.uint8) * 255)
        cv2.imwrite(str(outdir / "warped_prompt_mask.png"), warped_prompt_mask_grid * 255)

        features_cpu = [
            [
                layer[0][0].detach().to("cpu", dtype=feature_dtype).contiguous(),
                layer[1][0].detach().to("cpu", dtype=feature_dtype).contiguous(),
            ]
            for layer in features
        ]
        basic_feat_cpu = basic_feat[0].detach().to("cpu", dtype=feature_dtype).contiguous()
        dino_tokens_cpu = dino_tokens[0].detach().to("cpu", dtype=feature_dtype).contiguous()
        torch.save(
            {
                "window_index": int(job["window_index"]),
                "crop_xyxy": job["crop_xyxy"],
                "patch_hw": [int(patch_h), int(patch_w)],
                "feature_dtype": feature_dtype_name,
                "reference_meta": reference_meta,
                "feature_tokens": [layer[0].clone() for layer in features_cpu],
                "feature_cls_tokens": [layer[1].clone() for layer in features_cpu],
                "basic_feat": basic_feat_cpu.clone(),
                "dino_tokens": dino_tokens_cpu.clone(),
            },
            outdir / "feature_pyramid.pt",
        )

        result_q.put(
            {
                "window_index": int(job["window_index"]),
                "completed_crop": completed_crop,
                "reference_meta": reference_meta,
                "pred_valid_pixels": int(pred_valid.sum()),
                "raw_dense_outputs": {
                    "pred_disparity_warped_raw": str(outdir / "pred_disparity_warped_raw.npy"),
                    "pred_disparity_metric": str(outdir / "pred_disparity_metric.npy"),
                    "pred_depth_metric": str(outdir / "pred_depth_metric.npy"),
                    "pred_height_metric": str(outdir / "pred_height_metric.npy"),
                    "feature_pyramid": str(outdir / "feature_pyramid.pt"),
                },
            }
        )


def main() -> None:
    args = parse_args()
    os.environ.setdefault("PYTHONPATH", str(INF_ROOT))
    if str(INF_ROOT) not in sys.path:
        sys.path.insert(0, str(INF_ROOT))
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    args.out.mkdir(parents=True, exist_ok=True)
    for sub in ("height", "depth", "mask", "review", "tables", "windows"):
        (args.out / sub).mkdir(exist_ok=True)

    gpu_ids = [int(x) for x in args.gpu_ids.split(",") if x.strip()]
    max_batch_windows = min(int(args.max_batch_windows), len(gpu_ids))
    if max_batch_windows <= 0:
        raise ValueError("No available GPU ids.")

    rgb_bgr = cv2.imread(str(args.rgb), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise FileNotFoundError(args.rgb)
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    original_height = np.load(args.height).astype(np.float32)
    no_depth = read_mask(args.no_depth_mask)
    with open(args.windows, "r", encoding="utf-8") as f:
        obj = json.load(f)
    windows = obj if isinstance(obj, list) else obj["windows"]
    if args.max_windows is not None:
        windows = windows[: int(args.max_windows)]

    raw_valid_global = np.isfinite(original_height) & (original_height > EPS)
    global_final_invalid, global_knn_fill, global_remaining = common.final_depth_invalid(raw_valid_global)
    global_target = global_final_invalid & (~no_depth)
    knn_prefilled_height = common.local_depth_knn_fill(original_height, raw_valid_global, global_knn_fill)
    knn_prefilled_height = knn_prefilled_height.astype(np.float32, copy=False)
    knn_prefilled_height[global_final_invalid] = np.nan
    working_height = knn_prefilled_height.copy()

    batches = build_nonoverlap_batches(windows, max_batch_windows=max_batch_windows)
    (args.out / "tables" / "nonoverlap_batches.json").write_text(
        json.dumps(
            {
                "window_count": len(windows),
                "batch_count": len(batches),
                "max_batch_windows": max_batch_windows,
                "gpu_ids": gpu_ids,
                "batches": [
                    {
                        "batch_index": bi,
                        "size": len(batch),
                        "window_indices": [int(windows[idx]["window_index"]) for idx in batch],
                    }
                    for bi, batch in enumerate(batches)
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    query_np = (
        torch.stack(
            torch.meshgrid(
                ((torch.arange(CROP_H, dtype=torch.float32) + 0.5) / float(CROP_H)) * 2.0 - 1.0,
                ((torch.arange(CROP_W, dtype=torch.float32) + 0.5) / float(CROP_W)) * 2.0 - 1.0,
            ),
            dim=-1,
        )
        .reshape(1, CROP_H * CROP_W, 2)
        .numpy()
        .astype(np.float32)
    )
    # reorder to (y, x)
    query_np = query_np[:, :, [0, 1]]

    ctx = mp.get_context("spawn")
    task_q: mp.Queue = ctx.Queue(maxsize=max(2 * len(gpu_ids), 8))
    result_q: mp.Queue = ctx.Queue()
    workers = [
        ctx.Process(
            target=worker_loop,
            args=(gpu_id, str(args.checkpoint), int(args.batch_forward_size), args.feature_dtype, task_q, result_q),
            daemon=True,
        )
        for gpu_id in gpu_ids
    ]
    for proc in workers:
        proc.start()

    records = []
    filled_mask = np.zeros(original_height.shape, dtype=bool)
    t0 = time.time()

    try:
        for batch_idx, batch in enumerate(batches):
            metas = {}
            for win_idx in batch:
                win = windows[win_idx]
                window_index = int(win["window_index"])
                x0, y0, x1, y1 = [int(win[k]) for k in ("x0", "y0", "x1", "y1")]
                cx0, cy0, cx1, cy1 = [int(win[k]) for k in ("center_x0", "center_y0", "center_x1", "center_y1")]
                rgb_crop = rgb[y0:y1, x0:x1]
                base_crop = knn_prefilled_height[y0:y1, x0:x1]
                base_valid = np.isfinite(base_crop) & (base_crop > EPS)
                camera_height_m, camera_stats = common.camera_height_for_crop(base_crop, base_valid)

                height_crop = working_height[y0:y1, x0:x1]
                current_valid = np.isfinite(height_crop) & (height_crop > EPS)
                camera_depth = np.zeros_like(height_crop, dtype=np.float32)
                camera_depth[current_valid] = camera_height_m - height_crop[current_valid]
                valid = current_valid & np.isfinite(camera_depth) & (camera_depth > EPS)
                camera_depth[~valid] = 0.0
                prompt_depth, prompt_mask = common.sample_prompt_depth(
                    camera_depth,
                    valid,
                    n=int(args.prompt_points),
                    seed=int(args.seed) + window_index * 1000003,
                )
                local_center = np.zeros((CROP_H, CROP_W), dtype=bool)
                local_center[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0] = True
                global_target_crop = global_target[y0:y1, x0:x1]

                metas[window_index] = {
                    "crop_xyxy": [x0, y0, x1, y1],
                    "center_xyxy": [cx0, cy0, cx1, cy1],
                    "local_center": local_center,
                    "global_target_crop": global_target_crop,
                    "valid_pixels_for_gt_depth": int(valid.sum()),
                    "base_valid_pixels": int(base_valid.sum()),
                    "prompt_points": int(prompt_mask.sum()),
                    "camera_height_m": float(camera_height_m),
                    **camera_stats,
                }
                task_q.put(
                    {
                        "window_index": window_index,
                        "crop_xyxy": [x0, y0, x1, y1],
                        "rgb_crop": rgb_crop,
                        "camera_depth": camera_depth.astype(np.float32),
                        "valid_mask": valid.astype(bool),
                        "prompt_depth": prompt_depth.astype(np.float32),
                        "prompt_mask": prompt_mask.astype(bool),
                        "camera_height_m": float(camera_height_m),
                        "query_np": query_np,
                        "outdir": str(args.out / "windows" / f"win{window_index:04d}"),
                    }
                )

            batch_results = []
            for _ in batch:
                batch_results.append(result_q.get())

            for result in batch_results:
                window_index = int(result["window_index"])
                meta = metas[window_index]
                x0, y0, x1, y1 = meta["crop_xyxy"]
                completed_crop = result["completed_crop"]
                write_mask = meta["local_center"] & meta["global_target_crop"] & np.isfinite(completed_crop)
                working_crop = working_height[y0:y1, x0:x1]
                working_crop[write_mask] = completed_crop[write_mask]
                filled_mask[y0:y1, x0:x1][write_mask] = True

                records.append(
                    {
                        "batch_index": batch_idx,
                        "batch_size": len(batch),
                        "window_index": window_index,
                        "crop_xyxy": meta["crop_xyxy"],
                        "center_xyxy": meta["center_xyxy"],
                        "write_pixels": int(write_mask.sum()),
                        "global_target_pixels_in_crop": int(meta["global_target_crop"].sum()),
                        "reference_meta": float(result["reference_meta"]),
                        "pred_valid_pixels": int(result["pred_valid_pixels"]),
                        "raw_dense_outputs": result["raw_dense_outputs"],
                        **{k: v for k, v in meta.items() if k not in {"crop_xyxy", "center_xyxy", "local_center", "global_target_crop"}},
                    }
                )

            if (batch_idx + 1) % int(args.save_every_batches) == 0 or batch_idx == len(batches) - 1:
                np.save(args.out / "height/stage3_d2_fixed_window_completed_height_m.partial.npy", working_height.astype(np.float32))
                progress = {
                    "processed_batches": batch_idx + 1,
                    "total_batches": len(batches),
                    "processed_windows": int(sum(len(b) for b in batches[: batch_idx + 1])),
                    "total_windows": len(windows),
                    "filled_unique_pixels_so_far": int(filled_mask.sum()),
                    "elapsed_sec": time.time() - t0,
                    "sec_per_batch": (time.time() - t0) / float(batch_idx + 1),
                    "gpu_ids": gpu_ids,
                }
                (args.out / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
                print(json.dumps(progress), flush=True)
    finally:
        for _ in workers:
            task_q.put(None)
        for proc in workers:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()

    np.save(args.out / "height/stage3_d2_fixed_window_completed_height_m.npy", working_height.astype(np.float32))
    np.save(args.out / "depth/stage3_d2_fixed_window_completed_depth_m.npy", working_height.astype(np.float32))
    cv2.imwrite(str(args.out / "mask/filled_true_invalid_mask.png"), filled_mask.astype(np.uint8) * 255)
    cv2.imwrite(str(args.out / "mask/global_true_invalid_target_mask.png"), global_target.astype(np.uint8) * 255)
    valid_completed = np.isfinite(working_height) & (working_height > EPS)
            preview = common.colorize_height(working_height, valid_completed)
    preview_small = cv2.resize(
        preview,
        (working_height.shape[1] // 8, working_height.shape[0] // 8),
        interpolation=cv2.INTER_AREA,
    )
    cv2.imwrite(str(args.out / "review/completed_height_preview_1_8.png"), cv2.cvtColor(preview_small, cv2.COLOR_RGB2BGR))

    summary = {
        "status": "completed",
        "script": str(Path(__file__).resolve()),
        "checkpoint": str(args.checkpoint),
        "model_type": "InfiniDepth_DepthSensor",
        "window_count_processed": len(windows),
        "batch_count": len(batches),
        "max_batch_windows": max_batch_windows,
        "gpu_ids": gpu_ids,
        "prompt_points_per_window": int(args.prompt_points),
        "feature_dtype": args.feature_dtype,
        "global_raw_invalid_pixels": int((~raw_valid_global).sum()),
        "global_knn_fill_pixels": int(global_knn_fill.sum()),
        "global_remaining_after_knn_pixels": int(global_remaining.sum()),
        "global_final_invalid_pixels": int(global_final_invalid.sum()),
        "global_target_pixels": int(global_target.sum()),
        "filled_unique_pixels": int(filled_mask.sum()),
        "target_pixels_unfilled": int((global_target & (~filled_mask)).sum()),
        "global_knn_prefill_valid_pixels": int((np.isfinite(knn_prefilled_height) & (knn_prefilled_height > EPS)).sum()),
        "outputs": {
            "completed_height": str(args.out / "height/stage3_d2_fixed_window_completed_height_m.npy"),
            "completed_depth": str(args.out / "depth/stage3_d2_fixed_window_completed_depth_m.npy"),
            "filled_mask": str(args.out / "mask/filled_true_invalid_mask.png"),
            "preview": str(args.out / "review/completed_height_preview_1_8.png"),
            "batch_plan": str(args.out / "tables/nonoverlap_batches.json"),
            "raw_windows_root": str(args.out / "windows"),
        },
        "records": records,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
