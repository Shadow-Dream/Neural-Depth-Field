#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageChops, ImageDraw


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
    return WORKSPACE / "outputs/birmingham/stage2/20_infinidepth_nano_completed_2048_sliding_v1" / stem / tag


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run InfiniDepth on Nano Banana 2 completed 1024 RGB upsampled to 2048, "
            "using overlapping 3x6 1024x768 sliding windows. Each non-overlapping "
            "batch writes completed elevation back to the global 2048 prior before "
            "the next batch is cropped."
        )
    )
    parser.add_argument("--stem", default=DEFAULT_STEM)
    parser.add_argument("--tag", default=DEFAULT_TAG)
    parser.add_argument("--rgb", type=Path, default=None, help="Completed Nano Banana 2 1024 RGB.")
    parser.add_argument("--original-rgb", type=Path, default=None, help="Defect original 1024 RGB, only used for review.")
    parser.add_argument("--height", type=Path, default=None, help="Sparse 1024 elevation prior.")
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--cuda-visible-devices", default=None)
    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument(
        "--camera-margin-m",
        type=float,
        default=5.0,
        help="Global margin above max valid elevation when deriving the fixed camera height.",
    )
    parser.add_argument(
        "--camera-height-m",
        type=float,
        default=None,
        help="Optional fixed camera height for every InfiniDepth tile. Defaults to per-tile max valid elevation + margin.",
    )
    parser.add_argument(
        "--reuse-inference-from",
        type=Path,
        default=None,
        help="Reuse existing infinidepth_tiles from another run directory instead of running inference.",
    )
    parser.add_argument(
        "--fusion-mode",
        choices=("weighted_raw", "overwrite_completed"),
        default="overwrite_completed",
        help=(
            "overwrite_completed reproduces the old first-write locking behavior. "
            "weighted_raw blends per-window raw predictions with center weights while "
            "keeping the original sparse height as a hard constraint."
        ),
    )
    return parser.parse_args()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def clean_files(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for child in path.iterdir():
        if child.is_file():
            child.unlink()
    return path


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


def colorize(arr: np.ndarray, lo: float | None = None, hi: float | None = None, invalid_rgb=(255, 0, 255)) -> Image.Image:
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
    rgb[~valid] = np.array(invalid_rgb, dtype=np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def label(image: Image.Image, text: str) -> Image.Image:
    image = image.convert("RGB")
    header = 34
    canvas = Image.new("RGB", (image.width, image.height + header), "white")
    canvas.paste(image, (0, header))
    ImageDraw.Draw(canvas).text((8, 10), text, fill="black")
    return canvas


def overlay_invalid(rgb: Image.Image, height: np.ndarray) -> Image.Image:
    base = rgb.convert("RGBA")
    invalid = ~is_valid(height)
    overlay = np.zeros((height.shape[0], height.shape[1], 4), dtype=np.uint8)
    overlay[invalid] = np.array([255, 0, 255, 120], dtype=np.uint8)
    return Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA")).convert("RGB")


def tile_plan() -> tuple[list[dict], list[dict]]:
    x_starts = [0, 512, 1024]
    y_starts = [0, 256, 512, 768, 1024, 1280]
    items = []
    for row, y0 in enumerate(y_starts):
        for col, x0 in enumerate(x_starts):
            items.append(
                {
                    "tile": f"tile_r{row:02d}_c{col:02d}_x{x0:04d}_y{y0:04d}",
                    "row": row,
                    "col": col,
                    "box_xyxy_2048": [x0, y0, x0 + 1024, y0 + 768],
                }
            )

    batches = []
    by_rc = {(item["row"], item["col"]): item for item in items}
    batch_id = 0
    for row_mod in [0, 1, 2]:
        rows = [r for r in range(6) if r % 3 == row_mod]
        for col_group, cols in enumerate(([0, 2], [1])):
            batch_items = [by_rc[(r, c)] for r in rows for c in cols]
            batches.append(
                {
                    "batch": batch_id,
                    "row_mod": row_mod,
                    "col_group": col_group,
                    "items": [item["tile"] for item in batch_items],
                }
            )
            batch_id += 1
    return items, batches


def prepare_base_inputs(
    stem: str,
    tag: str,
    rgb_path: Path,
    original_rgb_path: Path,
    height_path: Path,
    outdir: Path,
    max_batches: int | None,
    camera_margin_m: float,
    camera_height_m: float | None,
) -> dict:
    inputs = clean_files(outdir / "inputs")
    rgb = Image.open(rgb_path).convert("RGB")
    original_rgb = Image.open(original_rgb_path).convert("RGB")
    height = np.load(height_path).astype(np.float32)
    if rgb.size != (1024, 1024):
        raise ValueError(f"expected completed RGB size 1024x1024, got {rgb.size}")
    if original_rgb.size != (1024, 1024):
        raise ValueError(f"expected original RGB size 1024x1024, got {original_rgb.size}")
    if height.shape != (1024, 1024):
        raise ValueError(f"expected height shape 1024x1024, got {height.shape}")

    rgb_2048 = rgb.resize((2048, 2048), Image.Resampling.LANCZOS)
    original_rgb_2048 = original_rgb.resize((2048, 2048), Image.Resampling.LANCZOS)
    height_2048 = np.asarray(Image.fromarray(height, mode="F").resize((2048, 2048), Image.Resampling.NEAREST)).astype(np.float32)
    height_valid = is_valid(height_2048)
    if not height_valid.any():
        raise ValueError("height prior has no valid positive elevations")
    global_max_elevation = float(height_2048[height_valid].max())
    fixed_camera_height = float(camera_height_m) if camera_height_m is not None else None
    if fixed_camera_height is not None and fixed_camera_height <= global_max_elevation:
        raise ValueError(
            f"camera height must be above global max elevation; got {fixed_camera_height} <= {global_max_elevation}"
        )

    rgb_2048_path = inputs / f"{stem}_nano_completed_rgb_up2048.png"
    original_rgb_2048_path = inputs / f"{stem}_original_defect_rgb_up2048.png"
    height_2048_path = inputs / f"{stem}_{tag}_height_initial_up2048.npy"
    rgb_2048.save(rgb_2048_path)
    original_rgb_2048.save(original_rgb_2048_path)
    np.save(height_2048_path, height_2048)

    items, batches = tile_plan()
    if max_batches is not None:
        allowed_tiles = set()
        batches = batches[:max_batches]
        for batch in batches:
            allowed_tiles.update(batch["items"])
        items = [item for item in items if item["tile"] in allowed_tiles]

    for item in items:
        tile = item["tile"]
        x0, y0, x1, y1 = item["box_xyxy_2048"]
        rgb_tile = rgb_2048.crop((x0, y0, x1, y1))
        original_tile = original_rgb_2048.crop((x0, y0, x1, y1))
        rgb_out = inputs / f"{tile}_nano_completed_rgb.png"
        original_out = inputs / f"{tile}_original_defect_rgb.png"
        rgb_tile.save(rgb_out)
        original_tile.save(original_out)
        item["rgb"] = str(rgb_out)
        item["original_defect_rgb"] = str(original_out)

    manifest = {
        "stem": stem,
        "tag": tag,
        "source_rgb_completed_1024": str(rgb_path),
        "source_original_defect_rgb_1024": str(original_rgb_path),
        "source_height_1024": str(height_path),
        "rgb_completed_up2048": str(rgb_2048_path),
        "original_defect_rgb_up2048": str(original_rgb_2048_path),
        "height_initial_up2048": str(height_2048_path),
        "tile_size": [1024, 768],
        "canvas_size": [2048, 2048],
        "camera": {
            "fixed_camera_height_m": fixed_camera_height,
            "camera_margin_m": float(camera_margin_m),
            "global_max_valid_elevation_m": global_max_elevation,
        },
        "grid": {
            "cols": 3,
            "rows": 6,
            "x_starts": [0, 512, 1024],
            "y_starts": [0, 256, 512, 768, 1024, 1280],
        },
        "batching": {
            "rule": "Each batch is non-overlapping: row groups are separated by 3*256=768 pixels; col groups are [0,2] or [1].",
            "after_each_batch": "Write valid 18_completed_elevation.npy pixels back to the global 2048 elevation prior before cropping the next batch.",
            "batches": batches,
        },
        "method": (
            "Use Nano Banana 2 completed 1024 RGB, upsample to 2048 with Lanczos, "
            "upsample the selected sparse elevation prior to 2048 with nearest-neighbor mask preservation, "
            "then run 3x6 overlapping 1024x768 InfiniDepth windows in non-overlapping batches with batch-to-batch prior writeback."
        ),
        "items": items,
    }
    write_json(inputs / "tile_manifest.json", manifest)
    return manifest


def run_tile(
    item: dict,
    tile_dir: Path,
    cuda_visible_devices: str | None,
    force: bool,
    camera_height_m: float | None,
    camera_margin_m: float,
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
        item["rgb"],
        "--depth",
        item["height_sparse"],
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


def save_global_state(outdir: Path, stem: str, tag: str, batch_idx: int, height: np.ndarray) -> dict:
    states = outdir / "global_states"
    states.mkdir(parents=True, exist_ok=True)
    npy = states / f"{stem}_{tag}_height_after_batch_{batch_idx:02d}.npy"
    png = states / f"{stem}_{tag}_height_after_batch_{batch_idx:02d}_vis.png"
    np.save(npy, height.astype(np.float32))
    colorize(height).save(png)
    return {"npy": str(npy), "vis": str(png), **stats(height)}


def center_weight(shape: tuple[int, int], min_weight: float = 0.05) -> np.ndarray:
    h, w = shape
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    wy = np.clip(1.0 - np.abs(yy), 0.0, 1.0)
    wx = np.clip(1.0 - np.abs(xx), 0.0, 1.0)
    weight = wy[:, None] * wx[None, :]
    return np.maximum(weight, np.float32(min_weight))


def load_raw_pred_elevation(tile_dir: Path) -> np.ndarray:
    summary_path = tile_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"missing InfiniDepth summary: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return raw_pred_elevation(tile_dir, summary)


def compose_context_height(initial_height: np.ndarray, pred_sum: np.ndarray, pred_weight: np.ndarray) -> np.ndarray:
    context = initial_height.copy()
    initial_valid = is_valid(initial_height)
    inferred = (~initial_valid) & (pred_weight > 1.0e-6)
    context[inferred] = pred_sum[inferred] / pred_weight[inferred]
    return context.astype(np.float32)


def run_sliding_batches(
    manifest: dict,
    outdir: Path,
    cuda_visible_devices: str | None,
    force: bool,
    skip_inference: bool,
    fusion_mode: str,
    reuse_inference_from: Path | None,
) -> dict:
    tile_by_name = {item["tile"]: item for item in manifest["items"]}
    initial_height = np.load(manifest["height_initial_up2048"]).astype(np.float32)
    initial_valid = is_valid(initial_height)
    current_height = initial_height.copy()
    pred_sum = np.zeros_like(initial_height, dtype=np.float32)
    pred_weight = np.zeros_like(initial_height, dtype=np.float32)
    batch_records = []

    save_global_state(outdir, manifest["stem"], manifest["tag"], -1, current_height)
    manifest["fusion"] = {
        "mode": fusion_mode,
        "original_sparse_height_is_hard_constraint": True,
        "weighted_raw": (
            "For original invalid pixels, blend each tile's raw InfiniDepth elevation prediction "
            "with a center-weighted window. After every batch, compose the weighted global "
            "height and feed it to the next batch as context."
        ),
        "overwrite_completed": (
            "Legacy behavior: copy every valid 18_completed_elevation pixel into the global "
            "height map after each batch."
        ),
    }

    for batch in manifest["batching"]["batches"]:
        batch_idx = int(batch["batch"])
        batch_dir = outdir / "batch_inputs" / f"batch_{batch_idx:02d}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        before_valid = is_valid(current_height)
        tile_records = []
        print(f"BATCH {batch_idx:02d} START tiles={len(batch['items'])}", flush=True)
        for tile_name in batch["items"]:
            item = tile_by_name[tile_name]
            x0, y0, x1, y1 = item["box_xyxy_2048"]
            height_tile = current_height[y0:y1, x0:x1].astype(np.float32)
            height_out = batch_dir / f"{tile_name}_height_sparse_from_current_prior.npy"
            np.save(height_out, height_tile)
            item["height_sparse"] = str(height_out)
            item["height_sparse_batch"] = batch_idx
            item["input_height_stats"] = stats(height_tile)

            tile_dir = outdir / "infinidepth_tiles" / tile_name
            source_tile_dir = (
                reuse_inference_from / "infinidepth_tiles" / tile_name
                if reuse_inference_from is not None
                else tile_dir
            )
            tile_dir.mkdir(parents=True, exist_ok=True)
            if reuse_inference_from is not None:
                if not (source_tile_dir / "18_completed_elevation.npy").exists():
                    raise FileNotFoundError(f"missing reused inference for {tile_name}: {source_tile_dir}")
            elif not skip_inference:
                print(f"RUN batch={batch_idx:02d} {tile_name}", flush=True)
                run_tile(
                    item,
                    tile_dir,
                    cuda_visible_devices,
                    force,
                    (
                        float(manifest["camera"]["fixed_camera_height_m"])
                        if manifest["camera"]["fixed_camera_height_m"] is not None
                        else None
                    ),
                    float(manifest["camera"]["camera_margin_m"]),
                )
                print(f"DONE batch={batch_idx:02d} {tile_name}", flush=True)
            item["infini_dir"] = str(source_tile_dir)
            tile_records.append({"tile": tile_name, "height_sparse": str(height_out), "infini_dir": str(source_tile_dir)})

        if not skip_inference or reuse_inference_from is not None:
            for tile_name in batch["items"]:
                item = tile_by_name[tile_name]
                tile_dir = Path(item["infini_dir"])
                x0, y0, x1, y1 = item["box_xyxy_2048"]
                if fusion_mode == "overwrite_completed":
                    completed_path = tile_dir / "18_completed_elevation.npy"
                    if not completed_path.exists():
                        raise FileNotFoundError(f"missing completed elevation for {tile_name}: {completed_path}")
                    completed = np.load(completed_path).astype(np.float32)
                    valid_completed = is_valid(completed)
                    patch = current_height[y0:y1, x0:x1]
                    patch[valid_completed] = completed[valid_completed]
                    current_height[y0:y1, x0:x1] = patch
                    continue

                raw_elev = load_raw_pred_elevation(tile_dir)
                valid_raw = is_valid(raw_elev)
                target_invalid = ~initial_valid[y0:y1, x0:x1]
                use = valid_raw & target_invalid
                weight = center_weight(raw_elev.shape)
                pred_sum[y0:y1, x0:x1][use] += raw_elev[use] * weight[use]
                pred_weight[y0:y1, x0:x1][use] += weight[use]

            if fusion_mode == "weighted_raw":
                current_height = compose_context_height(initial_height, pred_sum, pred_weight)

        after_valid = is_valid(current_height)
        state = save_global_state(outdir, manifest["stem"], manifest["tag"], batch_idx, current_height)
        batch_records.append(
            {
                **batch,
                "tile_records": tile_records,
                "valid_pixels_before": int(before_valid.sum()),
                "valid_pixels_after": int(after_valid.sum()),
                "new_valid_pixels_after_batch": int((after_valid & ~before_valid).sum()),
                "global_state_after_batch": state,
            }
        )
        print(
            f"BATCH {batch_idx:02d} DONE valid {int(before_valid.sum())}->{int(after_valid.sum())}",
            flush=True,
        )

    manifest["batching"]["batch_records"] = batch_records
    manifest["height_final_after_sliding_batches"] = batch_records[-1]["global_state_after_batch"]["npy"] if batch_records else None
    if fusion_mode == "weighted_raw":
        weights_dir = outdir / "global_states"
        sum_path = weights_dir / f"{manifest['stem']}_{manifest['tag']}_raw_pred_weighted_sum.npy"
        weight_path = weights_dir / f"{manifest['stem']}_{manifest['tag']}_raw_pred_weight_sum.npy"
        np.save(sum_path, pred_sum.astype(np.float32))
        np.save(weight_path, pred_weight.astype(np.float32))
        manifest["fusion"]["weighted_sum_npy"] = str(sum_path)
        manifest["fusion"]["weight_sum_npy"] = str(weight_path)
    if reuse_inference_from is not None:
        manifest["reused_inference_from"] = str(reuse_inference_from)
    write_json(outdir / "inputs/tile_manifest.json", manifest)
    return manifest


def raw_pred_elevation(tile_dir: Path, summary: dict) -> np.ndarray:
    pred_depth = np.load(tile_dir / "12_pred_depth_final.npy").astype(np.float32)
    camera_height = float(summary["camera_height_if_from_elevation"])
    pred_elev = np.zeros_like(pred_depth, dtype=np.float32)
    valid = is_valid(pred_depth)
    pred_elev[valid] = camera_height - pred_depth[valid]
    return pred_elev


def build_reviews(manifest: dict, outdir: Path) -> dict:
    review = clean_files(outdir / "review_sixpacks")
    records = []
    contact_rows = []
    for item in manifest["items"]:
        tile = item["tile"]
        tile_dir = Path(item.get("infini_dir", str(outdir / "infinidepth_tiles" / tile)))
        summary_path = tile_dir / "summary.json"
        if not summary_path.exists():
            records.append({"tile": tile, "status": "missing_inference", "box_xyxy_2048": item["box_xyxy_2048"]})
            continue

        inf_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        sparse = np.load(item["height_sparse"]).astype(np.float32)
        completed = np.load(tile_dir / "18_completed_elevation.npy").astype(np.float32)
        raw_elev = raw_pred_elevation(tile_dir, inf_summary)
        valid_arrays = [a[is_valid(a)] for a in (sparse, completed, raw_elev) if is_valid(a).any()]
        all_valid = np.concatenate(valid_arrays) if valid_arrays else np.array([], dtype=np.float32)
        lo = float(np.percentile(all_valid, 1)) if all_valid.size else 0.0
        hi = float(np.percentile(all_valid, 99)) if all_valid.size else 1.0

        panels = [
            label(Image.open(item["original_defect_rgb"]).convert("RGB"), "defect original up2048 tile"),
            label(Image.open(item["rgb"]).convert("RGB"), "Nano completed up2048 tile"),
            label(overlay_invalid(Image.open(item["rgb"]).convert("RGB"), sparse), "tile input prior invalid overlay"),
            label(colorize(sparse, lo, hi), "batch input sparse/prior elevation"),
            label(colorize(completed, lo, hi), "completed elevation"),
            label(colorize(raw_elev, lo, hi), "InfiniDepth raw pred elevation"),
        ]

        gap = 10
        row_w = 3 * 1024 + 2 * gap
        row_h = panels[0].height
        canvas = Image.new("RGB", (row_w, 2 * row_h + gap), "white")
        for idx, panel in enumerate(panels):
            x = (idx % 3) * (1024 + gap)
            y = (idx // 3) * (row_h + gap)
            canvas.paste(panel, (x, y))

        six_path = review / f"{tile}_sixpack.png"
        canvas.save(six_path)
        thumb = canvas.resize((round(canvas.width * 0.25), round(canvas.height * 0.25)), Image.Resampling.BILINEAR)
        contact_rows.append(thumb)
        records.append(
            {
                "tile": tile,
                "row": item["row"],
                "col": item["col"],
                "batch": item.get("height_sparse_batch"),
                "box_xyxy_2048": item["box_xyxy_2048"],
                "sixpack": str(six_path),
                "infini_dir": str(tile_dir),
                "rgb": item["rgb"],
                "original_defect_rgb": item["original_defect_rgb"],
                "height_sparse": item["height_sparse"],
                "completed_elevation": str(tile_dir / "18_completed_elevation.npy"),
                "raw_pred_depth": str(tile_dir / "12_pred_depth_final.npy"),
                "input_height_stats": item.get("input_height_stats"),
                "completed_depth_stats": inf_summary["completed_depth_stats"],
                "display_minmax_p01_p99": [lo, hi],
            }
        )

    contact_path = None
    if contact_rows:
        contact = Image.new("RGB", (max(row.width for row in contact_rows), sum(row.height for row in contact_rows)), "white")
        y = 0
        for row in contact_rows:
            contact.paste(row, (0, y))
            y += row.height
        contact_path = review / f"{manifest['stem']}_{manifest['tag']}_nano2048_sliding_sixpack_contact_sheet.png"
        contact.save(contact_path)

    global_review = build_global_review(manifest, outdir)
    summary = {
        "stem": manifest["stem"],
        "tag": manifest["tag"],
        "method": manifest["method"],
        "inputs": manifest,
        "contact_sheet": str(contact_path) if contact_path else None,
        "global_review": global_review,
        "items": records,
    }
    write_json(outdir / "summary.json", summary)
    return summary


def build_global_review(manifest: dict, outdir: Path) -> dict:
    review = outdir / "review_global"
    review.mkdir(parents=True, exist_ok=True)
    rgb = Image.open(manifest["rgb_completed_up2048"]).convert("RGB")
    original = Image.open(manifest["original_defect_rgb_up2048"]).convert("RGB")
    initial = np.load(manifest["height_initial_up2048"]).astype(np.float32)
    final_path = manifest.get("height_final_after_sliding_batches")
    final = np.load(final_path).astype(np.float32) if final_path else initial
    vals = np.concatenate([a[is_valid(a)] for a in (initial, final) if is_valid(a).any()])
    lo = float(np.percentile(vals, 1)) if vals.size else 0.0
    hi = float(np.percentile(vals, 99)) if vals.size else 1.0
    panels = [
        label(original, "defect original up2048"),
        label(rgb, "Nano completed up2048"),
        label(colorize(initial, lo, hi), "initial sparse elevation"),
        label(colorize(final, lo, hi), "final sliding prior after batches"),
    ]
    thumbs = [p.resize((512, round(p.height * 512 / p.width)), Image.Resampling.BILINEAR) for p in panels]
    gap = 8
    sheet = Image.new("RGB", (2 * 512 + gap, 2 * thumbs[0].height + gap), "white")
    for idx, panel in enumerate(thumbs):
        x = (idx % 2) * (512 + gap)
        y = (idx // 2) * (thumbs[0].height + gap)
        sheet.paste(panel, (x, y))
    sheet_path = review / f"{manifest['stem']}_{manifest['tag']}_global_review.png"
    final_vis_path = review / f"{manifest['stem']}_{manifest['tag']}_final_height_vis.png"
    final_overlay_path = review / f"{manifest['stem']}_{manifest['tag']}_final_invalid_overlay.png"
    sheet.save(sheet_path)
    colorize(final, lo, hi).save(final_vis_path)
    overlay_invalid(rgb, final).save(final_overlay_path)
    diff_valid = Image.fromarray(((is_valid(final) & ~is_valid(initial)).astype(np.uint8) * 255), mode="L")
    diff_edge = ImageChops.subtract(diff_valid.filter(Image.Filter.MaxFilter(5)), diff_valid.filter(Image.Filter.MinFilter(5))) if False else None
    return {
        "global_review_sheet": str(sheet_path),
        "final_height_vis": str(final_vis_path),
        "final_invalid_overlay": str(final_overlay_path),
        "initial_height_stats": stats(initial),
        "final_height_stats": stats(final),
    }


def main() -> int:
    args = parse_args()
    stem = str(args.stem)
    tag = str(args.tag)
    rgb_path = (args.rgb or default_rgb(stem)).resolve()
    original_rgb_path = (args.original_rgb or default_original_rgb(stem)).resolve()
    height_path = (args.height or default_height(stem, tag)).resolve()
    outdir = (args.outdir or default_outdir(stem, tag)).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    manifest = prepare_base_inputs(
        stem,
        tag,
        rgb_path,
        original_rgb_path,
        height_path,
        outdir,
        args.max_batches,
        args.camera_margin_m,
        args.camera_height_m,
    )
    manifest = run_sliding_batches(
        manifest,
        outdir,
        args.cuda_visible_devices,
        args.force,
        args.skip_inference,
        args.fusion_mode,
        args.reuse_inference_from.resolve() if args.reuse_inference_from is not None else None,
    )
    summary = build_reviews(manifest, outdir)
    print(json.dumps({"outdir": str(outdir), "contact_sheet": summary["contact_sheet"], "global_review": summary["global_review"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
