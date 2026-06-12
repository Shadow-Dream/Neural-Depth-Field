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

STEM = "triptych_b00_j000_win0003_r00660_01988_c06636_07964"
TAG = "knn03_erode03"


def default_rgb_4k() -> Path:
    return (
        ROOT
        / "sr_workspace/nano_banana_pro_crop1024_sr/nano_banana_2_superres_j000_test/outputs/4k_jpg_p01_reference_locked"
        / f"{STEM}_nano_banana_2_crop1024_00_4k_jpg_p01_reference_locked_00.png"
    )


def default_original_rgb() -> Path:
    return (
        WORKSPACE
        / "outputs/birmingham/stage2/04_flux_inpaint_all_batches_v1/review_alt_models_selected_windows_v1/nano_banana_2_crop1024_v1/inputs_crop1024"
        / f"{STEM}_input_crop1024.png"
    )


def default_height() -> Path:
    return (
        WORKSPACE
        / "outputs/birmingham/stage2/12_height_knn_erode_param_sweep_crop1024_v1"
        / STEM
        / "grid_corrected_knn03_erode03/height_npy"
        / f"{STEM}_{TAG}_height_remaining_invalid_nan.npy"
    )


def default_outdir() -> Path:
    return WORKSPACE / "outputs/birmingham/stage2/17_infinidepth_nano_banana_2_4k_tiles_v1" / STEM / TAG


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run InfiniDepth on 4K Nano Banana 2 SR RGB using 4x6 1024x768 tiles.")
    parser.add_argument("--rgb-4k", type=Path, default=default_rgb_4k())
    parser.add_argument("--original-rgb", type=Path, default=default_original_rgb())
    parser.add_argument("--height", type=Path, default=default_height())
    parser.add_argument("--outdir", type=Path, default=default_outdir())
    parser.add_argument("--cuda-visible-devices", default=None)
    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--force", action="store_true", help="Rerun tiles even when summary outputs already exist.")
    parser.add_argument("--max-tiles", type=int, default=None, help="Debug limit for smoke tests.")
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


def valid(arr: np.ndarray) -> np.ndarray:
    return np.isfinite(arr) & (arr > 1.0e-6)


def stats(arr: np.ndarray) -> dict:
    m = valid(arr)
    vals = arr[m]
    return {
        "shape": list(arr.shape),
        "valid_pixels": int(m.sum()),
        "invalid_pixels": int((~m).sum()),
        "valid_ratio": float(m.mean()),
        "min_valid": float(vals.min()) if vals.size else None,
        "max_valid": float(vals.max()) if vals.size else None,
    }


def tile_plan() -> list[dict]:
    xs = [0, 1024, 2048, 3072]
    ys = [int(round(v)) for v in np.linspace(0, 4096 - 768, 6)]
    items = []
    for row, y0 in enumerate(ys):
        for col, x0 in enumerate(xs):
            items.append(
                {
                    "tile": f"tile_r{row:02d}_c{col:02d}_x{x0:04d}_y{y0:04d}",
                    "row": row,
                    "col": col,
                    "box_xyxy_4k": [x0, y0, x0 + 1024, y0 + 768],
                }
            )
    return items


def prepare_inputs(rgb_4k_path: Path, original_rgb_path: Path, height_path: Path, outdir: Path, max_tiles: int | None) -> dict:
    inputs = clean_files(outdir / "inputs")
    rgb_4k = Image.open(rgb_4k_path).convert("RGB")
    original_rgb = Image.open(original_rgb_path).convert("RGB")
    height = np.load(height_path).astype(np.float32)

    if rgb_4k.size != (4096, 4096):
        raise ValueError(f"expected 4K RGB size (4096,4096), got {rgb_4k.size}")
    if original_rgb.size != (1024, 1024):
        raise ValueError(f"expected original RGB size (1024,1024), got {original_rgb.size}")
    if height.shape != (1024, 1024):
        raise ValueError(f"expected sparse height shape (1024,1024), got {height.shape}")

    original_rgb_4k = original_rgb.resize((4096, 4096), Image.Resampling.LANCZOS)
    height_4k = np.asarray(Image.fromarray(height, mode="F").resize((4096, 4096), Image.Resampling.NEAREST)).astype(np.float32)

    original_rgb_4k_path = inputs / f"{STEM}_original_rgb_up4096.png"
    height_4k_path = inputs / f"{STEM}_{TAG}_height_up4096.npy"
    original_rgb_4k.save(original_rgb_4k_path)
    np.save(height_4k_path, height_4k)

    items = tile_plan()
    if max_tiles is not None:
        items = items[:max_tiles]

    prepared = []
    for item in items:
        tile = item["tile"]
        x0, y0, x1, y1 = item["box_xyxy_4k"]
        rgb_tile = rgb_4k.crop((x0, y0, x1, y1))
        original_tile = original_rgb_4k.crop((x0, y0, x1, y1))
        height_tile = height_4k[y0:y1, x0:x1]
        rgb_out = inputs / f"{tile}_rgb_4k_crop_1024x768.png"
        original_out = inputs / f"{tile}_original_rgb_up4k_crop_1024x768.png"
        height_out = inputs / f"{tile}_height_sparse_1024x768.npy"
        rgb_tile.save(rgb_out)
        original_tile.save(original_out)
        np.save(height_out, height_tile)
        prepared.append(
            {
                **item,
                "rgb": str(rgb_out),
                "original_rgb_up4k_crop": str(original_out),
                "height_sparse": str(height_out),
                **stats(height_tile),
            }
        )

    manifest = {
        "stem": STEM,
        "tag": TAG,
        "source_rgb_4k": str(rgb_4k_path),
        "source_original_rgb": str(original_rgb_path),
        "source_height": str(height_path),
        "original_rgb_up4096": str(original_rgb_4k_path),
        "height_up4096": str(height_4k_path),
        "tile_size": [1024, 768],
        "grid": {"cols": 4, "rows": 6, "x_starts": [0, 1024, 2048, 3072], "y_starts": [0, 666, 1331, 1997, 2662, 3328]},
        "method": (
            "Use the selected 4096x4096 Nano Banana 2 reference-locked SR RGB. "
            "Upsample the original 1024 RGB with Lanczos and sparse height with nearest to 4096. "
            "Extract 4x6 overlapping 1024x768 landscape tiles and run each with the existing InfiniDepth elevation pipeline."
        ),
        "items": prepared,
    }
    write_json(inputs / "tile_manifest.json", manifest)
    return manifest


def run_infinidepth(manifest: dict, outdir: Path, cuda_visible_devices: str | None, force: bool) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "third_party/InfiniDepth")
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)

    run_root = outdir / "infinidepth_tiles"
    run_root.mkdir(parents=True, exist_ok=True)
    for idx, item in enumerate(manifest["items"], 1):
        tile = item["tile"]
        tile_dir = run_root / tile
        tile_dir.mkdir(parents=True, exist_ok=True)
        done = tile_dir / "18_completed_elevation.npy"
        if done.exists() and not force:
            print(f"SKIP {idx:02d}/{len(manifest['items']):02d} {tile}", flush=True)
            continue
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
            str(tile_dir),
        ]
        print(f"RUN {idx:02d}/{len(manifest['items']):02d} {tile}", flush=True)
        with (tile_dir / "run.log").open("w", encoding="utf-8") as log:
            subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"DONE {idx:02d}/{len(manifest['items']):02d} {tile}", flush=True)


def colorize(arr: np.ndarray, lo: float, hi: float, invalid_rgb=(255, 0, 255)) -> Image.Image:
    arr = np.asarray(arr, dtype=np.float32)
    m = valid(arr)
    norm = np.zeros(arr.shape, np.float32)
    norm[m] = np.clip((arr[m] - lo) / max(hi - lo, 1.0e-6), 0, 1)
    rgb = (matplotlib.colormaps["turbo"](norm)[..., :3] * 255).astype(np.uint8)
    rgb[~m] = np.array(invalid_rgb, dtype=np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def add_label(image: Image.Image, text: str) -> Image.Image:
    image = image.convert("RGB")
    header = 34
    canvas = Image.new("RGB", (image.width, image.height + header), "white")
    canvas.paste(image, (0, header))
    ImageDraw.Draw(canvas).text((8, 10), text, fill="black")
    return canvas


def overlay_invalid(rgb: Image.Image, height: np.ndarray) -> Image.Image:
    base = rgb.convert("RGBA")
    invalid = ~valid(height)
    overlay = np.zeros((height.shape[0], height.shape[1], 4), dtype=np.uint8)
    overlay[invalid] = np.array([255, 0, 255, 120], dtype=np.uint8)
    return Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA")).convert("RGB")


def raw_pred_elevation(tile_dir: Path, summary: dict) -> np.ndarray:
    pred_depth = np.load(tile_dir / "12_pred_depth_final.npy").astype(np.float32)
    camera_height = float(summary["camera_height_if_from_elevation"])
    pred_elev = np.zeros_like(pred_depth, dtype=np.float32)
    m = valid(pred_depth)
    pred_elev[m] = camera_height - pred_depth[m]
    return pred_elev


def build_review(manifest: dict, outdir: Path) -> dict:
    review = clean_files(outdir / "review_sixpacks")
    records = []
    contact_rows = []
    for item in manifest["items"]:
        tile = item["tile"]
        tile_dir = outdir / "infinidepth_tiles" / tile
        summary_path = tile_dir / "summary.json"
        if not summary_path.exists():
            records.append({"tile": tile, "status": "missing_inference", "box_xyxy_4k": item["box_xyxy_4k"]})
            continue

        inf_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        sparse = np.load(item["height_sparse"]).astype(np.float32)
        completed = np.load(tile_dir / "18_completed_elevation.npy").astype(np.float32)
        raw_elev = raw_pred_elevation(tile_dir, inf_summary)

        all_valid = np.concatenate([a[valid(a)] for a in (sparse, completed, raw_elev) if valid(a).any()])
        lo = float(np.percentile(all_valid, 1)) if all_valid.size else 0.0
        hi = float(np.percentile(all_valid, 99)) if all_valid.size else 1.0

        panels = [
            add_label(Image.open(item["original_rgb_up4k_crop"]).convert("RGB"), "original RGB upsample crop"),
            add_label(Image.open(item["rgb"]).convert("RGB"), "Nano Banana 2 4K crop"),
            add_label(overlay_invalid(Image.open(item["rgb"]).convert("RGB"), sparse), "4K crop + invalid overlay"),
            add_label(colorize(sparse, lo, hi), "defect sparse elevation"),
            add_label(colorize(completed, lo, hi), "completed elevation"),
            add_label(colorize(raw_elev, lo, hi), "InfiniDepth raw pred elevation"),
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
                "box_xyxy_4k": item["box_xyxy_4k"],
                "sixpack": str(six_path),
                "infini_dir": str(tile_dir),
                "rgb": item["rgb"],
                "original_rgb_up4k_crop": item["original_rgb_up4k_crop"],
                "height_sparse": item["height_sparse"],
                "completed_elevation": str(tile_dir / "18_completed_elevation.npy"),
                "raw_pred_depth": str(tile_dir / "12_pred_depth_final.npy"),
                "input_valid_ratio": item["valid_ratio"],
                "display_minmax_p01_p99": [lo, hi],
                "completed_depth_stats": inf_summary["completed_depth_stats"],
            }
        )

    if contact_rows:
        contact = Image.new("RGB", (max(r.width for r in contact_rows), sum(r.height for r in contact_rows)), "white")
        y = 0
        for row in contact_rows:
            contact.paste(row, (0, y))
            y += row.height
        contact_path = review / f"{STEM}_{TAG}_4k_tiles_sixpack_contact_sheet.png"
        contact.save(contact_path)
    else:
        contact_path = None

    final_summary = {
        "stem": STEM,
        "tag": TAG,
        "method": manifest["method"],
        "inputs": manifest,
        "contact_sheet": str(contact_path) if contact_path else None,
        "items": records,
    }
    write_json(outdir / "summary.json", final_summary)
    return final_summary


def main() -> int:
    args = parse_args()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = prepare_inputs(
        args.rgb_4k.resolve(),
        args.original_rgb.resolve(),
        args.height.resolve(),
        outdir,
        args.max_tiles,
    )
    if not args.skip_inference:
        run_infinidepth(manifest, outdir, args.cuda_visible_devices, args.force)
    summary = build_review(manifest, outdir)
    print(json.dumps({"outdir": str(outdir), "contact_sheet": summary["contact_sheet"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
