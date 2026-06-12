#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav")
WORKSPACE = ROOT / "generation_workspace"
INFINI_SCRIPT = ROOT / "pipeline_workspace/step01_satellite_completion_infinidepth/code/original_scripts/run_infini_pred_fill_completion.py"

DEFAULT_STEM = "triptych_b00_j000_win0003_r00660_01988_c06636_07964"
DEFAULT_TAG = "knn03_erode03"


def default_rgb(stem: str) -> Path:
    return (
        WORKSPACE
        / "outputs/birmingham/stage2/04_flux_inpaint_all_batches_v1/review_alt_models_selected_windows_v1/nano_banana_2_crop1024_v1/nano_raw"
        / f"{stem}_nano_banana_2_crop1024_00.png"
    )


def default_original_rgb(stem: str) -> Path:
    return (
        WORKSPACE
        / "outputs/birmingham/stage2/04_flux_inpaint_all_batches_v1/review_alt_models_selected_windows_v1/nano_banana_2_crop1024_v1/inputs_crop1024"
        / f"{stem}_input_crop1024.png"
    )


def default_height(stem: str, tag: str) -> Path:
    return (
        WORKSPACE
        / "outputs/birmingham/stage2/12_height_knn_erode_param_sweep_crop1024_v1"
        / stem
        / "grid_corrected_knn03_erode03/height_npy"
        / f"{stem}_{tag}_height_remaining_invalid_nan.npy"
    )


def default_outdir(stem: str, tag: str) -> Path:
    return WORKSPACE / "outputs/birmingham/stage2/21_infinidepth_manual_sequential_tiles_v1" / stem / tag


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run InfiniDepth on explicitly selected sliding-window tiles, with optional manual writeback."
    )
    parser.add_argument("--stem", default=DEFAULT_STEM)
    parser.add_argument("--tag", default=DEFAULT_TAG)
    parser.add_argument("--rgb", type=Path, default=None)
    parser.add_argument("--original-rgb", type=Path, default=None)
    parser.add_argument("--height", type=Path, default=None, help="Initial sparse 1024 elevation prior.")
    parser.add_argument("--prior-height-2048", type=Path, default=None, help="Current 2048 global prior to crop from.")
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--tiles", nargs="+", required=True, help="Tile names to run in order.")
    parser.add_argument("--writeback", action="store_true", help="Overwrite valid completed elevation into global prior.")
    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cuda-visible-devices", default=None)
    parser.add_argument("--camera-margin-m", type=float, default=5.0)
    parser.add_argument("--camera-height-m", type=float, default=None)
    return parser.parse_args()


def is_valid(arr: np.ndarray) -> np.ndarray:
    return np.isfinite(arr) & (arr > 1.0e-6)


def stats(arr: np.ndarray) -> dict:
    valid = is_valid(arr)
    vals = arr[valid]
    return {
        "shape": list(arr.shape),
        "valid_pixels": int(valid.sum()),
        "invalid_pixels": int((~valid).sum()),
        "valid_ratio": float(valid.mean()),
        "min_valid": float(vals.min()) if vals.size else None,
        "max_valid": float(vals.max()) if vals.size else None,
        "p01": float(np.percentile(vals, 1)) if vals.size else None,
        "p50": float(np.percentile(vals, 50)) if vals.size else None,
        "p99": float(np.percentile(vals, 99)) if vals.size else None,
    }


def colorize(arr: np.ndarray, lo: float | None = None, hi: float | None = None) -> Image.Image:
    arr = np.asarray(arr, dtype=np.float32)
    valid = is_valid(arr)
    vals = arr[valid]
    if lo is None:
        lo = float(np.percentile(vals, 1)) if vals.size else 0.0
    if hi is None:
        hi = float(np.percentile(vals, 99)) if vals.size else 1.0
    norm = np.zeros(arr.shape, np.float32)
    norm[valid] = np.clip((arr[valid] - lo) / max(hi - lo, 1.0e-6), 0.0, 1.0)
    rgb = (matplotlib.colormaps["turbo"](norm)[..., :3] * 255.0).astype(np.uint8)
    rgb[~valid] = np.array([255, 0, 255], dtype=np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def label(image: Image.Image, text: str) -> Image.Image:
    image = image.convert("RGB")
    header = 34
    canvas = Image.new("RGB", (image.width, image.height + header), "white")
    canvas.paste(image, (0, header))
    ImageDraw.Draw(canvas).text((8, 10), text, fill="black")
    return canvas


def tile_plan() -> dict[str, dict]:
    x_starts = [0, 512, 1024]
    y_starts = [0, 256, 512, 768, 1024, 1280]
    items = {}
    for row, y0 in enumerate(y_starts):
        for col, x0 in enumerate(x_starts):
            tile = f"tile_r{row:02d}_c{col:02d}_x{x0:04d}_y{y0:04d}"
            items[tile] = {
                "tile": tile,
                "row": row,
                "col": col,
                "box_xyxy_2048": [x0, y0, x0 + 1024, y0 + 768],
            }
    return items


def prepare_inputs(
    stem: str,
    tag: str,
    rgb_path: Path,
    original_rgb_path: Path,
    height_path: Path,
    prior_height_2048: Path | None,
    outdir: Path,
) -> tuple[Image.Image, Image.Image, np.ndarray, dict]:
    inputs = outdir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    rgb = Image.open(rgb_path).convert("RGB")
    original_rgb = Image.open(original_rgb_path).convert("RGB")
    if rgb.size != (1024, 1024):
        raise ValueError(f"expected completed RGB size 1024x1024, got {rgb.size}")
    if original_rgb.size != (1024, 1024):
        raise ValueError(f"expected original RGB size 1024x1024, got {original_rgb.size}")

    rgb_2048 = rgb.resize((2048, 2048), Image.Resampling.LANCZOS)
    original_rgb_2048 = original_rgb.resize((2048, 2048), Image.Resampling.LANCZOS)
    rgb_2048_path = inputs / f"{stem}_nano_completed_rgb_up2048.png"
    original_rgb_2048_path = inputs / f"{stem}_original_defect_rgb_up2048.png"
    rgb_2048.save(rgb_2048_path)
    original_rgb_2048.save(original_rgb_2048_path)

    if prior_height_2048 is not None:
        current_height = np.load(prior_height_2048).astype(np.float32)
    else:
        height = np.load(height_path).astype(np.float32)
        if height.shape != (1024, 1024):
            raise ValueError(f"expected height shape 1024x1024, got {height.shape}")
        current_height = np.asarray(
            Image.fromarray(height, mode="F").resize((2048, 2048), Image.Resampling.NEAREST)
        ).astype(np.float32)
    if current_height.shape != (2048, 2048):
        raise ValueError(f"expected 2048 prior shape, got {current_height.shape}")

    prior_path = inputs / f"{stem}_{tag}_prior_before_selected_tiles.npy"
    np.save(prior_path, current_height)
    manifest = {
        "stem": stem,
        "tag": tag,
        "source_rgb_completed_1024": str(rgb_path),
        "source_original_defect_rgb_1024": str(original_rgb_path),
        "source_height_1024": str(height_path),
        "source_prior_height_2048": str(prior_height_2048) if prior_height_2048 else None,
        "rgb_completed_up2048": str(rgb_2048_path),
        "original_defect_rgb_up2048": str(original_rgb_2048_path),
        "prior_before_selected_tiles": str(prior_path),
        "prior_before_stats": stats(current_height),
    }
    return rgb_2048, original_rgb_2048, current_height, manifest


def run_tile(
    rgb_path: Path,
    height_path: Path,
    tile_dir: Path,
    cuda_visible_devices: str | None,
    force: bool,
    camera_margin_m: float,
    camera_height_m: float | None,
) -> None:
    done = tile_dir / "18_completed_elevation.npy"
    if done.exists() and not force:
        return
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "third_party/InfiniDepth")
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    cmd = [
        sys.executable,
        str(INFINI_SCRIPT),
        "--rgb",
        str(rgb_path),
        "--depth",
        str(height_path),
        "--depth-semantics",
        "elevation",
        "--camera-margin-m",
        str(camera_margin_m),
        "--input-height",
        "768",
        "--input-width",
        "1024",
        "--outdir",
        str(tile_dir),
    ]
    if camera_height_m is not None:
        cmd.extend(["--camera-height-m", str(camera_height_m)])
    with (tile_dir / "run.log").open("w", encoding="utf-8") as log:
        subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def save_review(tile_dir: Path, rgb_tile: Image.Image, sparse: np.ndarray) -> Path | None:
    summary_path = tile_dir / "summary.json"
    completed_path = tile_dir / "18_completed_elevation.npy"
    if not summary_path.exists() or not completed_path.exists():
        return None
    completed = np.load(completed_path).astype(np.float32)
    valid_arrays = [a[is_valid(a)] for a in (sparse, completed) if is_valid(a).any()]
    vals = np.concatenate(valid_arrays) if valid_arrays else np.array([], dtype=np.float32)
    lo = float(np.percentile(vals, 1)) if vals.size else 0.0
    hi = float(np.percentile(vals, 99)) if vals.size else 1.0
    panels = [
        label(rgb_tile, "Nano completed tile"),
        label(colorize(sparse, lo, hi), "input sparse/current prior"),
        label(colorize(completed, lo, hi), "completed elevation"),
    ]
    gap = 10
    canvas = Image.new("RGB", (3 * 1024 + 2 * gap, panels[0].height), "white")
    for idx, panel in enumerate(panels):
        canvas.paste(panel, (idx * (1024 + gap), 0))
    review_path = tile_dir / "manual_tile_review.png"
    canvas.save(review_path)
    return review_path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    stem = str(args.stem)
    tag = str(args.tag)
    rgb_path = (args.rgb or default_rgb(stem)).resolve()
    original_rgb_path = (args.original_rgb or default_original_rgb(stem)).resolve()
    height_path = (args.height or default_height(stem, tag)).resolve()
    outdir = (args.outdir or default_outdir(stem, tag)).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    rgb_2048, original_rgb_2048, current_height, manifest = prepare_inputs(
        stem,
        tag,
        rgb_path,
        original_rgb_path,
        height_path,
        args.prior_height_2048.resolve() if args.prior_height_2048 else None,
        outdir,
    )

    plans = tile_plan()
    records = []
    for tile in args.tiles:
        if tile not in plans:
            raise KeyError(f"unknown tile {tile}; expected one of {sorted(plans)}")
        plan = plans[tile]
        x0, y0, x1, y1 = plan["box_xyxy_2048"]
        tile_dir = outdir / "tile_runs" / tile
        tile_dir.mkdir(parents=True, exist_ok=True)
        rgb_tile_path = tile_dir / f"{tile}_nano_completed_rgb.png"
        original_tile_path = tile_dir / f"{tile}_original_defect_rgb.png"
        height_tile_path = tile_dir / f"{tile}_height_sparse_from_current_prior.npy"
        rgb_tile = rgb_2048.crop((x0, y0, x1, y1))
        original_tile = original_rgb_2048.crop((x0, y0, x1, y1))
        height_tile = current_height[y0:y1, x0:x1].astype(np.float32)
        height_tile_vis_path = tile_dir / f"{tile}_height_sparse_from_current_prior_vis.png"
        rgb_tile.save(rgb_tile_path)
        original_tile.save(original_tile_path)
        np.save(height_tile_path, height_tile)
        colorize(height_tile).save(height_tile_vis_path)

        if not args.skip_inference:
            print(f"RUN {tile}", flush=True)
            run_tile(
                rgb_tile_path,
                height_tile_path,
                tile_dir,
                args.cuda_visible_devices,
                args.force,
                args.camera_margin_m,
                args.camera_height_m,
            )
            print(f"DONE {tile}", flush=True)

        completed_path = tile_dir / "18_completed_elevation.npy"
        writeback_stats = None
        if args.writeback and completed_path.exists():
            before_valid = is_valid(current_height)
            completed = np.load(completed_path).astype(np.float32)
            valid_completed = is_valid(completed)
            patch = current_height[y0:y1, x0:x1]
            patch[valid_completed] = completed[valid_completed]
            current_height[y0:y1, x0:x1] = patch
            after_valid = is_valid(current_height)
            writeback_stats = {
                "valid_pixels_before": int(before_valid.sum()),
                "valid_pixels_after": int(after_valid.sum()),
                "new_valid_pixels": int((after_valid & ~before_valid).sum()),
            }

        review_path = save_review(tile_dir, rgb_tile, height_tile)
        records.append(
            {
                **plan,
                "rgb": str(rgb_tile_path),
                "original_defect_rgb": str(original_tile_path),
                "height_sparse": str(height_tile_path),
                "height_sparse_vis": str(height_tile_vis_path),
                "height_sparse_stats": stats(height_tile),
                "infini_dir": str(tile_dir),
                "completed_elevation": str(completed_path) if completed_path.exists() else None,
                "review": str(review_path) if review_path else None,
                "writeback": writeback_stats,
            }
        )

    final_prior_path = outdir / "global_states" / f"{stem}_{tag}_height_after_selected_tiles.npy"
    final_prior_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(final_prior_path, current_height.astype(np.float32))
    colorize(current_height).save(final_prior_path.with_suffix(".png"))

    manifest.update(
        {
            "tiles": args.tiles,
            "writeback_enabled": bool(args.writeback),
            "camera_margin_m": float(args.camera_margin_m),
            "camera_height_m": float(args.camera_height_m) if args.camera_height_m is not None else None,
            "records": records,
            "prior_after_selected_tiles": str(final_prior_path),
            "prior_after_stats": stats(current_height),
        }
    )
    write_json(outdir / "summary.json", manifest)
    print(json.dumps({"outdir": str(outdir), "summary": str(outdir / "summary.json"), "records": records}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
