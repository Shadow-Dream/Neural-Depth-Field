#!/usr/bin/env python3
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


def default_rgb(stem: str) -> Path:
    return (
        WORKSPACE
        / "outputs/birmingham/stage2/04_flux_inpaint_all_batches_v1/review_alt_models_selected_windows_v1/nano_banana_2_crop1024_v1/nano_raw"
        / f"{stem}_nano_banana_2_crop1024_00.png"
    )


def default_height(stem: str, tag: str) -> Path:
    return (
        WORKSPACE
        / "outputs/birmingham/stage2/12_height_knn_erode_param_sweep_crop1024_v1"
        / stem
        / "grid_corrected_knn3_5_7_erode5_9_13_17"
        / "height_npy"
        / f"{stem}_{tag}_height_remaining_invalid_nan.npy"
    )


def default_out(stem: str, tag: str) -> Path:
    return (
        WORKSPACE
        / "outputs/birmingham/stage2/13_infinidepth_upsample2048_tiles1024x768_knn_erode_v1"
        / stem
        / tag
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run InfiniDepth on 2048-upsampled 1024x768 tiles for one stage2 crop.")
    parser.add_argument("--stem", default="triptych_b00_j000_win0003_r00660_01988_c06636_07964")
    parser.add_argument("--tag", default="knn03_erode09")
    parser.add_argument("--rgb", type=Path, default=None)
    parser.add_argument("--height", type=Path, default=None)
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--cuda-visible-devices", default=None)
    parser.add_argument("--skip-inference", action="store_true")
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


def stats(arr: np.ndarray) -> dict:
    valid = np.isfinite(arr) & (arr > 1.0e-6)
    vals = arr[valid]
    return {
        "shape": list(arr.shape),
        "valid_pixels": int(valid.sum()),
        "invalid_pixels": int((~valid).sum()),
        "valid_ratio": float(valid.mean()),
        "min_valid": float(vals.min()) if vals.size else None,
        "max_valid": float(vals.max()) if vals.size else None,
    }


def prepare_inputs(stem: str, rgb_path: Path, height_path: Path, out_dir: Path) -> dict:
    input_dir = clean_files(out_dir / "inputs")
    rgb = Image.open(rgb_path).convert("RGB")
    height = np.load(height_path).astype(np.float32)
    if rgb.size != (1024, 1024) or height.shape != (1024, 1024):
        raise ValueError(f"expected 1024 crop, got rgb={rgb.size}, height={height.shape}")

    rgb_2k = rgb.resize((2048, 2048), Image.Resampling.LANCZOS)
    height_2k = np.asarray(Image.fromarray(height, mode="F").resize((2048, 2048), Image.Resampling.NEAREST)).astype(np.float32)
    rgb_up = input_dir / f"{stem}_rgb_up2048.png"
    height_up = input_dir / f"{stem}_height_up2048.npy"
    rgb_2k.save(rgb_up)
    np.save(height_up, height_2k)

    tiles = [
        ("tile00_top_left", 0, 0, 1024, 768),
        ("tile01_top_right", 1024, 0, 2048, 768),
        ("tile02_bottom_left", 0, 1280, 1024, 2048),
        ("tile03_bottom_right", 1024, 1280, 2048, 2048),
    ]
    items = []
    for tile, x0, y0, x1, y1 in tiles:
        rgb_tile = rgb_2k.crop((x0, y0, x1, y1))
        height_tile = height_2k[y0:y1, x0:x1]
        rgb_out = input_dir / f"{stem}_{tile}_rgb.png"
        height_out = input_dir / f"{stem}_{tile}_height_sparse.npy"
        rgb_tile.save(rgb_out)
        np.save(height_out, height_tile)
        items.append(
            {
                "tile": tile,
                "box_xyxy_2048": [x0, y0, x1, y1],
                "rgb": str(rgb_out),
                "height_sparse": str(height_out),
                **stats(height_tile),
            }
        )

    manifest = {
        "stem": stem,
        "source_rgb": str(rgb_path),
        "source_height": str(height_path),
        "rgb_up2048": str(rgb_up),
        "height_up2048": str(height_up),
        "method": "Upsample 1024x1024 RGB/height to 2048x2048 with nearest height mask preservation, then extract four 1024x768 tiles.",
        "items": items,
    }
    write_json(input_dir / "tile_manifest.json", manifest)
    return manifest


def run_infinidepth(manifest: dict, out_dir: Path, cuda_visible_devices: str | None) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "third_party/InfiniDepth")
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)

    tile_out = out_dir / "infinidepth_tiles"
    tile_out.mkdir(parents=True, exist_ok=True)
    for item in manifest["items"]:
        tile = item["tile"]
        dst = tile_out / tile
        dst.mkdir(parents=True, exist_ok=True)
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
            "5",
            "--input-height",
            "768",
            "--input-width",
            "1024",
            "--outdir",
            str(dst),
        ]
        print(f"RUN {tile}", flush=True)
        log_path = dst / "run.log"
        with log_path.open("w", encoding="utf-8") as log:
            subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"DONE {tile}", flush=True)


def valid(arr: np.ndarray) -> np.ndarray:
    return np.isfinite(arr) & (arr > 1.0e-6)


def colorize(arr: np.ndarray, mask: np.ndarray, lo: float, hi: float) -> Image.Image:
    cmap = matplotlib.colormaps["turbo"]
    norm = np.zeros(arr.shape, np.float32)
    norm[mask] = np.clip((arr[mask] - lo) / max(hi - lo, 1.0e-6), 0, 1)
    rgb = (cmap(norm)[..., :3] * 255).astype(np.uint8)
    rgb[~mask] = np.array([255, 0, 0], dtype=np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def label(image: Image.Image, text: str) -> Image.Image:
    image = image.convert("RGB")
    canvas = Image.new("RGB", (image.width, image.height + 34), "white")
    canvas.paste(image, (0, 34))
    ImageDraw.Draw(canvas).text((8, 10), text, fill="black")
    return canvas


def build_review(manifest: dict, out_dir: Path, tag: str) -> dict:
    review_dir = clean_files(out_dir / "review")
    items = []
    sheets = []
    for item in manifest["items"]:
        tile = item["tile"]
        tile_dir = out_dir / "infinidepth_tiles" / tile
        tile_summary = json.loads((tile_dir / "summary.json").read_text(encoding="utf-8"))
        sparse = np.load(item["height_sparse"]).astype(np.float32)
        completed = np.load(tile_dir / "18_completed_elevation.npy").astype(np.float32)
        raw_pred_disp = np.load(tile_dir / "11_pred_disparity_raw.npy").astype(np.float32)
        reference_meta = float(tile_summary["reference_meta_median"])
        camera_height = float(tile_summary["camera_height_if_from_elevation"])
        raw_disp = raw_pred_disp * max(reference_meta, 1.0e-3)
        pred_depth = np.zeros_like(raw_disp, np.float32)
        pred_mask = valid(raw_disp)
        pred_depth[pred_mask] = 1.0 / raw_disp[pred_mask]
        pred_elev = np.zeros_like(pred_depth, np.float32)
        pred_elev[pred_mask] = camera_height - pred_depth[pred_mask]

        vals = completed[valid(completed)]
        lo = float(np.percentile(vals, 1))
        hi = float(np.percentile(vals, 99))
        panels = [
            label(Image.open(item["rgb"]).convert("RGB"), "RGB tile"),
            label(colorize(sparse, valid(sparse), lo, hi), "sparse height"),
            label(colorize(completed, valid(completed), lo, hi), "completed elevation"),
            label(colorize(pred_elev, valid(pred_elev), lo, hi), "raw pred elevation"),
        ]
        scale = 0.375
        panels = [p.resize((round(p.width * scale), round(p.height * scale)), Image.Resampling.BILINEAR) for p in panels]
        gap = 8
        canvas = Image.new("RGB", (sum(p.width for p in panels) + gap * (len(panels) - 1), panels[0].height), "white")
        x = 0
        for panel in panels:
            canvas.paste(panel, (x, 0))
            x += panel.width + gap
        review_path = review_dir / f"{manifest['stem']}_{tag}_{tile}_review_4panel.png"
        canvas.save(review_path)
        sheets.append(canvas)
        items.append(
            {
                "tile": tile,
                "box_xyxy_2048": item["box_xyxy_2048"],
                "review": str(review_path),
                "infini_dir": str(tile_dir),
                "completed_elevation": str(tile_dir / "18_completed_elevation.npy"),
                "raw_pred_disparity": str(tile_dir / "11_pred_disparity_raw.npy"),
                "camera_height": camera_height,
                "reference_meta_median": reference_meta,
                "display_minmax_completed_p01_p99": [lo, hi],
                "completed_depth_stats": tile_summary["completed_depth_stats"],
                "input_valid_ratio": item["valid_ratio"],
            }
        )

    contact = Image.new("RGB", (max(s.width for s in sheets), sum(s.height for s in sheets)), "white")
    y = 0
    for sheet in sheets:
        contact.paste(sheet, (0, y))
        y += sheet.height
    contact_path = review_dir / f"{manifest['stem']}_{tag}_all_tiles_contact_sheet.png"
    contact.save(contact_path)
    summary = {
        "stem": manifest["stem"],
        "tag": tag,
        "method": "2048 upsample + four 1024x768 InfiniDepth DepthSensor tile predictions.",
        "inputs": manifest,
        "contact_sheet": str(contact_path),
        "items": items,
    }
    write_json(out_dir / "summary.json", summary)
    return summary


def main() -> int:
    args = parse_args()
    stem = str(args.stem)
    tag = str(args.tag)
    rgb_path = (args.rgb or default_rgb(stem)).resolve()
    height_path = (args.height or default_height(stem, tag)).resolve()
    out_dir = (args.outdir or default_out(stem, tag)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = prepare_inputs(stem, rgb_path, height_path, out_dir)
    if not args.skip_inference:
        run_infinidepth(manifest, out_dir, args.cuda_visible_devices)
    summary = build_review(manifest, out_dir, tag)
    print(json.dumps({"out_dir": str(out_dir), "contact_sheet": summary["contact_sheet"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
