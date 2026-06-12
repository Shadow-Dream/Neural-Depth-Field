#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path(__file__).resolve().parents[4]
PROMPT_ROOT = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/05_prompt_depth_experiments_win0356_v1"
INITIAL_SUMMARY = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/01_initial_input_win0356_v1/summary.json"

DA3_PYTHON = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/depth_benchmark_round00/da3/.venv/bin/python"
DA3_REPO = Path("/file/share/data_jyz/uav/spmem/Depth-Anything-3")
DA3_MODEL = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/depth_benchmark_round00/da3/checkpoints/DA3-SMALL"

INFINI_PYTHON = Path("/data/clawdex-cityrepair/envs/infinidepth-py310/bin/python")
INFINI_REPO = Path("/data/data_jyz/uav/third_party/InfiniDepth")
INFINI_CKPT = Path("/data/data_jyz/uav/third_party/InfiniDepth/checkpoints/depth/infinidepth.ckpt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DA3 and RGB-only InfiniDepth for prompt experiment tiles, then export metric RGB PLYs.")
    parser.add_argument("--prompt-root", type=Path, default=PROMPT_ROOT)
    parser.add_argument("--initial-summary", type=Path, default=INITIAL_SUMMARY)
    parser.add_argument("--da3-gpu", default="2")
    parser.add_argument("--mono-gpu", default="3")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--child-mode", choices=["da3", "mono"], default=None)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def selected_tiles(prompt_root: Path) -> list[dict]:
    return read_json(prompt_root / "summary.json")["selected_tiles"]


def resize_depth(depth: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    if depth.shape == (size_wh[1], size_wh[0]):
        return depth.astype(np.float32, copy=False)
    return np.asarray(Image.fromarray(depth.astype(np.float32), mode="F").resize(size_wh, Image.Resampling.BILINEAR))


def save_depth_vis(depth: np.ndarray, path: Path) -> None:
    finite = np.isfinite(depth)
    if not finite.any():
        vis = np.zeros(depth.shape, dtype=np.uint8)
    else:
        vals = depth[finite]
        lo, hi = np.percentile(vals, [2.0, 98.0])
        norm = np.clip((depth - lo) / max(float(hi - lo), 1.0e-6), 0.0, 1.0)
        norm[~finite] = 0.0
        vis = (norm * 255.0).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(vis, mode="L").save(path)


def finite_positive(arr: np.ndarray) -> np.ndarray:
    return np.isfinite(arr) & (arr > 1.0e-6)


def child_da3(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(DA3_REPO / "src"))
    import torch
    from depth_anything_3.api import DepthAnything3

    prompt_root = args.prompt_root.resolve()
    model = DepthAnything3.from_pretrained(str(DA3_MODEL.resolve())).to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    records = []
    for tile in selected_tiles(prompt_root):
        tile_id = tile["tile_id"]
        tile_dir = prompt_root / "tiles" / tile_id
        rgb_path = Path(tile["rgb"])
        outdir = tile_dir / "models/da3"
        raw_path = outdir / "raw_depth.npy"
        if raw_path.exists() and not args.force:
            records.append({"tile_id": tile_id, "status": "skipped", "raw_depth": str(raw_path)})
            continue
        outdir.mkdir(parents=True, exist_ok=True)
        with Image.open(rgb_path) as img:
            size_wh = img.size
        with torch.inference_mode():
            pred = model.inference(
                [str(rgb_path)],
                process_res=1024,
                process_res_method="upper_bound_resize",
                export_dir=None,
            )
        native = np.asarray(pred.depth[0], dtype=np.float32)
        depth = resize_depth(native, size_wh)
        np.save(raw_path, depth.astype(np.float32, copy=False))
        np.save(outdir / "raw_depth_native.npy", native.astype(np.float32, copy=False))
        save_depth_vis(depth, outdir / "raw_depth_vis.png")
        records.append(
            {
                "tile_id": tile_id,
                "status": "ok",
                "rgb": str(rgb_path),
                "raw_depth": str(raw_path),
                "native_shape_hw": list(native.shape),
                "shape_hw": list(depth.shape),
                "min": float(np.nanmin(depth)),
                "max": float(np.nanmax(depth)),
            }
        )
        print(json.dumps(records[-1], ensure_ascii=False), flush=True)
    write_json(prompt_root / "da3_depth_summary.json", {"model": str(DA3_MODEL.resolve()), "records": records})
    return 0


def child_mono(args: argparse.Namespace) -> int:
    import torch

    sys.path.insert(0, str(INFINI_REPO))
    from InfiniDepth.utils.io_utils import load_image
    from InfiniDepth.utils.model_utils import build_model
    from InfiniDepth.utils.sampling_utils import SAMPLING_METHODS

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for RGB-only InfiniDepth.")
    prompt_root = args.prompt_root.resolve()
    model = build_model("InfiniDepth", model_path=str(INFINI_CKPT))
    query = SAMPLING_METHODS["2d_uniform"]((768, 1024)).unsqueeze(0).cuda()
    records = []
    for tile in selected_tiles(prompt_root):
        tile_id = tile["tile_id"]
        tile_dir = prompt_root / "tiles" / tile_id
        rgb_path = Path(tile["rgb"])
        outdir = tile_dir / "models/pure_monocular"
        raw_path = outdir / "raw_depth.npy"
        if raw_path.exists() and not args.force:
            records.append({"tile_id": tile_id, "status": "skipped", "raw_depth": str(raw_path)})
            continue
        outdir.mkdir(parents=True, exist_ok=True)
        _org_img, image, _org_hw = load_image(str(rgb_path), (768, 1024))
        image = image.cuda()
        with torch.inference_mode():
            pred_depth, pred_disp = model.inference(
                image=image,
                query_coord=query,
                gt_depth=None,
                gt_depth_mask=None,
                prompt_depth=None,
                prompt_mask=None,
            )
        depth = pred_depth.permute(0, 2, 1).reshape(1, 1, 768, 1024).squeeze().detach().cpu().numpy().astype(np.float32)
        disparity = pred_disp.permute(0, 2, 1).reshape(1, 1, 768, 1024).squeeze().detach().cpu().numpy().astype(np.float32)
        np.save(raw_path, depth)
        np.save(outdir / "raw_disparity.npy", disparity)
        save_depth_vis(depth, outdir / "raw_depth_vis.png")
        save_depth_vis(disparity, outdir / "raw_disparity_vis.png")
        records.append(
            {
                "tile_id": tile_id,
                "status": "ok",
                "rgb": str(rgb_path),
                "raw_depth": str(raw_path),
                "raw_disparity": str(outdir / "raw_disparity.npy"),
                "shape_hw": list(depth.shape),
                "min": float(np.nanmin(depth)),
                "max": float(np.nanmax(depth)),
                "disparity_min": float(np.nanmin(disparity)),
                "disparity_max": float(np.nanmax(disparity)),
            }
        )
        print(json.dumps(records[-1], ensure_ascii=False), flush=True)
    write_json(prompt_root / "pure_monocular_depth_summary.json", {"model": "InfiniDepth", "checkpoint": str(INFINI_CKPT), "records": records})
    return 0


def align_depth_to_height(depth: np.ndarray, height_ref: np.ndarray) -> tuple[np.ndarray, dict]:
    valid = np.isfinite(depth) & np.isfinite(height_ref) & (height_ref > 1.0e-6)
    if int(valid.sum()) < 100:
        raise ValueError(f"Not enough calibration pixels: {int(valid.sum())}")
    d = depth[valid].astype(np.float64)
    h = height_ref[valid].astype(np.float64)
    lo, hi = np.percentile(d[np.isfinite(d)], [1.0, 99.0])
    keep = valid & (depth >= lo) & (depth <= hi)
    d = depth[keep].astype(np.float64)
    h = height_ref[keep].astype(np.float64)
    a, b = np.linalg.lstsq(np.stack([d, np.ones_like(d)], axis=1), h, rcond=None)[0]
    clipped_depth = np.clip(depth.astype(np.float32), np.float32(lo), np.float32(hi))
    aligned = (clipped_depth * np.float32(a) + np.float32(b)).astype(np.float32)
    aligned[~np.isfinite(depth)] = np.nan
    residual = aligned[keep] - height_ref[keep]
    return aligned, {
        "fit": "height_m = a * raw_depth + b",
        "a": float(a),
        "b": float(b),
        "calibration_pixels": int(keep.sum()),
        "clipped_raw_pixels": int((np.isfinite(depth) & ((depth < lo) | (depth > hi))).sum()),
        "residual_mean_m": float(np.mean(residual)),
        "residual_rmse_m": float(np.sqrt(np.mean(residual.astype(np.float64) ** 2))),
        "raw_depth_p01": float(lo),
        "raw_depth_p99": float(hi),
    }


class LinearRansacFit(NamedTuple):
    a: float
    b: float
    threshold: float
    inliers: int
    candidates: int
    sample_points: int
    residual_mean: float
    residual_rmse: float
    residual_median: float


def fit_linear_ransac(
    x_full: np.ndarray,
    y_full: np.ndarray,
    *,
    seed: int = 20260527,
    max_trials: int = 1000,
    sample_points: int = 80_000,
) -> LinearRansacFit:
    x = np.asarray(x_full, dtype=np.float64).reshape(-1)
    y = np.asarray(y_full, dtype=np.float64).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if x.size < 100:
        raise ValueError(f"Not enough RANSAC fit points: {x.size}")

    rng = np.random.default_rng(seed)
    if x.size > sample_points:
        idx = rng.choice(x.size, size=sample_points, replace=False)
        xs = x[idx]
        ys = y[idx]
    else:
        xs = x
        ys = y

    q25, q75 = np.percentile(ys, [25.0, 75.0])
    threshold = max(0.005, 0.15 * float(q75 - q25))
    best: tuple[int, float, float, float] | None = None
    candidates = 0
    n = xs.size
    for _ in range(max_trials):
        i, j = rng.integers(0, n, size=2)
        if i == j:
            continue
        dx = xs[j] - xs[i]
        if abs(dx) < 1.0e-8:
            continue
        a = float((ys[j] - ys[i]) / dx)
        b = float(ys[i] - a * xs[i])
        pred = a * xs + b
        residual = np.abs(pred - ys)
        inliers = int((residual <= threshold).sum())
        if inliers < 2:
            continue
        med = float(np.median(residual[residual <= threshold]))
        candidates += 1
        if best is None or inliers > best[0] or (inliers == best[0] and med < best[3]):
            best = (inliers, a, b, med)

    if best is None:
        a, b = np.linalg.lstsq(np.stack([x, np.ones_like(x)], axis=1), y, rcond=None)[0]
    else:
        _, a0, b0, _ = best
        full_residual = np.abs(a0 * x + b0 - y)
        inlier_mask = full_residual <= threshold
        if int(inlier_mask.sum()) < 100:
            inlier_mask = np.ones_like(x, dtype=bool)
        a, b = np.linalg.lstsq(
            np.stack([x[inlier_mask], np.ones_like(x[inlier_mask])], axis=1),
            y[inlier_mask],
            rcond=None,
        )[0]

    residual = (float(a) * x + float(b)) - y
    inlier_mask = np.abs(residual) <= threshold
    fit_residual = residual[inlier_mask] if int(inlier_mask.sum()) >= 100 else residual
    return LinearRansacFit(
        a=float(a),
        b=float(b),
        threshold=float(threshold),
        inliers=int(inlier_mask.sum()),
        candidates=int(candidates),
        sample_points=int(xs.size),
        residual_mean=float(np.mean(fit_residual)),
        residual_rmse=float(np.sqrt(np.mean(fit_residual**2))),
        residual_median=float(np.median(np.abs(fit_residual))),
    )


def align_disparity_to_height(
    disparity: np.ndarray,
    height_ref: np.ndarray,
    camera_height: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    ref_camera_depth = np.zeros_like(height_ref, dtype=np.float32)
    ref_valid = finite_positive(height_ref)
    ref_camera_depth[ref_valid] = np.float32(camera_height) - height_ref[ref_valid]
    ref_camera_disp = np.zeros_like(height_ref, dtype=np.float32)
    depth_valid = ref_valid & (ref_camera_depth > 1.0e-6)
    ref_camera_disp[depth_valid] = 1.0 / ref_camera_depth[depth_valid]

    valid = finite_positive(disparity) & depth_valid
    if int(valid.sum()) < 100:
        raise ValueError(f"Not enough disparity calibration pixels: {int(valid.sum())}")
    raw = disparity[valid].astype(np.float64)
    ref = ref_camera_disp[valid].astype(np.float64)
    lo, hi = np.percentile(raw[np.isfinite(raw)], [1.0, 99.0])
    keep = valid & (disparity >= lo) & (disparity <= hi)
    raw = disparity[keep].astype(np.float64)
    ref = ref_camera_disp[keep].astype(np.float64)
    ransac = fit_linear_ransac(raw, ref)

    raw_valid = finite_positive(disparity)
    clipped = np.clip(disparity.astype(np.float32), np.float32(lo), np.float32(hi))
    aligned_disp = (clipped * np.float32(ransac.a) + np.float32(ransac.b)).astype(np.float32)
    aligned_disp[~raw_valid] = np.nan
    aligned_disp[aligned_disp <= 1.0e-6] = np.nan

    aligned_depth = np.full_like(aligned_disp, np.nan, dtype=np.float32)
    disp_valid = finite_positive(aligned_disp)
    aligned_depth[disp_valid] = 1.0 / aligned_disp[disp_valid]
    aligned_height = np.float32(camera_height) - aligned_depth

    return aligned_height.astype(np.float32), aligned_depth.astype(np.float32), {
        "fit": "RANSAC camera_disparity = a * raw_disparity + b; camera_depth_m = 1 / camera_disparity; height_m = camera_height_m - camera_depth_m",
        "a": float(ransac.a),
        "b": float(ransac.b),
        "camera_height_m": float(camera_height),
        "calibration_pixels": int(keep.sum()),
        "ransac_inliers": int(ransac.inliers),
        "ransac_threshold_disparity": float(ransac.threshold),
        "ransac_candidates": int(ransac.candidates),
        "ransac_sample_points": int(ransac.sample_points),
        "invalid_raw_pixels": int((~raw_valid).sum()),
        "clipped_raw_pixels": int((raw_valid & ((disparity < lo) | (disparity > hi))).sum()),
        "residual_mean_disparity": float(ransac.residual_mean),
        "residual_rmse_disparity": float(ransac.residual_rmse),
        "residual_median_abs_disparity": float(ransac.residual_median),
        "raw_disparity_p01": float(lo),
        "raw_disparity_p99": float(hi),
    }


def valid_height(height: np.ndarray) -> np.ndarray:
    return finite_positive(height)


def write_binary_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vertex = np.empty(
        xyz.shape[0],
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    vertex["x"] = xyz[:, 0].astype(np.float32)
    vertex["y"] = xyz[:, 1].astype(np.float32)
    vertex["z"] = xyz[:, 2].astype(np.float32)
    vertex["red"] = rgb[:, 0]
    vertex["green"] = rgb[:, 1]
    vertex["blue"] = rgb[:, 2]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(vertex)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    with path.open("wb") as f:
        f.write(header)
        vertex.tofile(f)


def tile_world_xyz(height: np.ndarray, valid: np.ndarray, tile_box_4k: list[int], coord_summary: dict) -> np.ndarray:
    coord = coord_summary["coordinate_system"]
    win = coord_summary["window"]
    pixel_size_m = float(coord["pixel_size_m"])
    pixel_size_4k_m = pixel_size_m / 4.0
    global_left, global_top = [float(v) for v in coord["global_top_left_xy"]]
    off_x, off_y = [float(v) for v in coord["original_canvas_offset_xy"]]
    win_x0 = float(win["x0"])
    win_y0 = float(win["y0"])
    tile_x0, tile_y0, _tile_x1, _tile_y1 = [float(v) for v in tile_box_4k]
    ys, xs = np.nonzero(valid)
    world_x = global_left + (win_x0 - off_x) * pixel_size_m + (tile_x0 + xs.astype(np.float32) + 0.5) * pixel_size_4k_m
    world_y = global_top - (win_y0 - off_y) * pixel_size_m - (tile_y0 + ys.astype(np.float32) + 0.5) * pixel_size_4k_m
    world_z = height[ys, xs].astype(np.float32)
    return np.stack([world_x.astype(np.float32), world_y.astype(np.float32), world_z], axis=1)


def export_model_pointclouds(args: argparse.Namespace) -> int:
    prompt_root = args.prompt_root.resolve()
    summary = read_json(prompt_root / "summary.json")
    coord_summary = read_json(args.initial_summary.resolve())
    records = []
    for tile in summary["selected_tiles"]:
        tile_id = tile["tile_id"]
        tile_dir = prompt_root / "tiles" / tile_id
        rgb = np.asarray(Image.open(tile["rgb"]).convert("RGB"), dtype=np.uint8)
        height_ref = np.load(tile["height_sparse"]).astype(np.float32)
        camera_height = float(tile.get("camera_height_m", np.nanmax(height_ref[valid_height(height_ref)]) + 5.0))
        for model_name in ("da3", "pure_monocular"):
            model_dir = tile_dir / "models" / model_name
            raw_depth_path = model_dir / "raw_depth.npy"
            aligned_path = model_dir / "aligned_height_m.npy"
            ply_path = tile_dir / f"{model_name}.ply"
            if not raw_depth_path.exists():
                raise FileNotFoundError(raw_depth_path)
            if model_name == "pure_monocular":
                raw_disparity_path = model_dir / "raw_disparity.npy"
                if not raw_disparity_path.exists():
                    raise FileNotFoundError(raw_disparity_path)
                raw_disparity = resize_depth(np.load(raw_disparity_path).astype(np.float32), (rgb.shape[1], rgb.shape[0]))
                aligned_height, aligned_depth, fit = align_disparity_to_height(raw_disparity, height_ref, camera_height)
                np.save(model_dir / "aligned_camera_depth_m.npy", aligned_depth.astype(np.float32))
                save_depth_vis(aligned_depth, model_dir / "aligned_camera_depth_vis.png")
                raw_source = str(raw_disparity_path)
            else:
                raw_depth = resize_depth(np.load(raw_depth_path).astype(np.float32), (rgb.shape[1], rgb.shape[0]))
                aligned_height, fit = align_depth_to_height(raw_depth, height_ref)
                raw_source = str(raw_depth_path)
            np.save(aligned_path, aligned_height.astype(np.float32))
            save_depth_vis(aligned_height, model_dir / "aligned_height_vis.png")
            valid = valid_height(aligned_height)
            xyz = tile_world_xyz(aligned_height, valid, tile["box_xyxy_4k"], coord_summary)
            colors = rgb[np.nonzero(valid)]
            write_binary_ply(ply_path, xyz, colors)
            vals = aligned_height[valid]
            records.append(
                {
                    "tile_id": tile_id,
                    "model": model_name,
                    "raw_depth": str(raw_depth_path),
                    "raw_scale_source": raw_source,
                    "aligned_height_m": str(aligned_path),
                    "ply": str(ply_path),
                    "points": int(xyz.shape[0]),
                    "height_min_m": float(vals.min()) if vals.size else None,
                    "height_max_m": float(vals.max()) if vals.size else None,
                    "world_x_min": float(xyz[:, 0].min()) if xyz.size else None,
                    "world_x_max": float(xyz[:, 0].max()) if xyz.size else None,
                    "world_y_min": float(xyz[:, 1].min()) if xyz.size else None,
                    "world_y_max": float(xyz[:, 1].max()) if xyz.size else None,
                    **fit,
                }
            )
    out = {
        "role": "stage3_da3_and_pure_monocular_pointclouds",
        "prompt_root": str(prompt_root),
        "coordinate_mode": "x/y are world meters at 0.025m per 4K pixel; z is affine-aligned height in meters",
        "records": records,
    }
    write_json(prompt_root / "da3_pure_monocular_pointcloud_summary.json", out)
    print(json.dumps({"summary": str(prompt_root / "da3_pure_monocular_pointcloud_summary.json"), "exports": len(records)}, indent=2))
    return 0


def run_child(args: argparse.Namespace, mode: str, python: Path, gpu: str) -> tuple[subprocess.Popen, object]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if mode == "mono":
        env["PYTHONPATH"] = str(INFINI_REPO)
    cmd = [
        str(python),
        str(Path(__file__).resolve()),
        "--prompt-root",
        str(args.prompt_root),
        "--initial-summary",
        str(args.initial_summary),
        "--child-mode",
        mode,
    ]
    if args.force:
        cmd.append("--force")
    log = args.prompt_root / f"{mode}_run.log"
    log_handle = log.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(WORKSPACE), env=env, stdout=log_handle, stderr=subprocess.STDOUT)
    return proc, log_handle


def orchestrate(args: argparse.Namespace) -> int:
    args.prompt_root.mkdir(parents=True, exist_ok=True)
    procs = [
        ("da3", run_child(args, "da3", DA3_PYTHON, args.da3_gpu)),
        ("mono", run_child(args, "mono", INFINI_PYTHON, args.mono_gpu)),
    ]
    failed = []
    for name, (proc, log_handle) in procs:
        try:
            code = proc.wait()
            if code != 0:
                failed.append((name, code, str(args.prompt_root / f"{name}_run.log")))
        finally:
            log_handle.close()
    if failed:
        raise RuntimeError(f"Child runs failed: {failed}")
    return export_model_pointclouds(args)


def main() -> int:
    args = parse_args()
    if args.child_mode == "da3":
        return child_da3(args)
    if args.child_mode == "mono":
        return child_mono(args)
    return orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
