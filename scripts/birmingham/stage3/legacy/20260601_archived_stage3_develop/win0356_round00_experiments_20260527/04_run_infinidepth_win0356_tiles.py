#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path(__file__).resolve().parents[4]
STAGE3 = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527"
RUNNER = WORKSPACE / "scripts/stage3/run_infinidepth_pred_fill.sh"
DEFAULT_OUTDIR = STAGE3 / "04_infinidepth_win0356_tiles_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop Stage 3 win0356 4K tiles and run the pinned InfiniDepth pred-fill wrapper."
    )
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--tile-id", help="Explicit tile id to run, for example tile_r02_c01_x0768_y1331.")
    selector.add_argument("--all", action="store_true", help="Run all tiles in tile_plan_current.json.")
    selector.add_argument("--list-tiles", action="store_true", help="List tile ids and invalid-pixel counts; do not run.")
    parser.add_argument("--max-tiles", type=int, default=None, help="Limit selected tiles after sorting/selection.")
    parser.add_argument("--cuda-visible-devices", default="2")
    parser.add_argument("--camera-margin-m", type=float, default=5.0)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def valid_mask(arr: np.ndarray) -> np.ndarray:
    return np.isfinite(arr) & (arr > 1.0e-6)


def array_stats(arr: np.ndarray) -> dict:
    valid = valid_mask(arr)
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


def colorize_height(arr: np.ndarray, lo: float | None = None, hi: float | None = None) -> Image.Image:
    arr = np.asarray(arr, dtype=np.float32)
    valid = valid_mask(arr)
    vals = arr[valid]
    if lo is None:
        lo = float(np.percentile(vals, 1)) if vals.size else 0.0
    if hi is None:
        hi = float(np.percentile(vals, 99)) if vals.size else 1.0
    norm = np.zeros(arr.shape, dtype=np.float32)
    norm[valid] = np.clip((arr[valid] - lo) / max(hi - lo, 1.0e-6), 0.0, 1.0)
    rgb = (matplotlib.colormaps["turbo"](norm)[..., :3] * 255.0).astype(np.uint8)
    rgb[~valid] = np.array([255, 0, 255], dtype=np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def label(img: Image.Image, text: str) -> Image.Image:
    img = img.convert("RGB")
    header = 34
    canvas = Image.new("RGB", (img.width, img.height + header), "white")
    canvas.paste(img, (0, header))
    ImageDraw.Draw(canvas).text((8, 10), text, fill="black")
    return canvas


def overlay_invalid(rgb: Image.Image, height: np.ndarray) -> Image.Image:
    base = rgb.convert("RGBA")
    invalid = ~valid_mask(height)
    overlay = np.zeros((height.shape[0], height.shape[1], 4), dtype=np.uint8)
    overlay[invalid] = np.array([255, 0, 255, 128], dtype=np.uint8)
    return Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA")).convert("RGB")


def load_stage3_sources() -> tuple[dict, dict, dict]:
    superres = read_json(STAGE3 / "manifests/superres_current.json")
    tile_current = read_json(STAGE3 / "manifests/tile_plan_current.json")
    tile_plan = read_json(Path(tile_current["current_tile_plan"]))
    return superres, tile_current, tile_plan


def build_tile_records(tile_plan: dict, height_4096: np.ndarray) -> list[dict]:
    records = []
    for tile in tile_plan["tiles"]:
        x0, y0, x1, y1 = tile["box_xyxy_4k"]
        height_tile = height_4096[y0:y1, x0:x1]
        stats = array_stats(height_tile)
        records.append(
            {
                "tile_id": tile["tile_id"],
                "row": tile["row"],
                "col": tile["col"],
                "box_xyxy_4k": tile["box_xyxy_4k"],
                "size_wh": tile["size_wh"],
                "invalid_pixels": stats["invalid_pixels"],
                "valid_ratio": stats["valid_ratio"],
                "height_stats": stats,
            }
        )
    return records


def select_tiles(records: list[dict], args: argparse.Namespace) -> list[dict]:
    if args.all:
        selected = records
    elif args.tile_id:
        by_id = {item["tile_id"]: item for item in records}
        if args.tile_id not in by_id:
            raise KeyError(f"Unknown tile-id {args.tile_id}; available: {', '.join(by_id)}")
        selected = [by_id[args.tile_id]]
    else:
        selected = []
    if args.max_tiles is not None:
        selected = selected[: args.max_tiles]
    return selected


def prepare_tile_inputs(
    rgb_4096: Image.Image,
    height_4096: np.ndarray,
    selected: list[dict],
    outdir: Path,
) -> list[dict]:
    inputs_dir = outdir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    prepared = []
    for item in selected:
        tile_id = item["tile_id"]
        x0, y0, x1, y1 = item["box_xyxy_4k"]
        rgb_tile = rgb_4096.crop((x0, y0, x1, y1))
        height_tile = height_4096[y0:y1, x0:x1].astype(np.float32)
        rgb_path = inputs_dir / f"{tile_id}_rgb_nb2_4k.png"
        height_path = inputs_dir / f"{tile_id}_height_sparse.npy"
        invalid_path = inputs_dir / f"{tile_id}_invalid_mask.png"
        height_vis_path = inputs_dir / f"{tile_id}_height_sparse_vis.png"
        overlay_path = inputs_dir / f"{tile_id}_rgb_invalid_overlay.png"
        rgb_tile.save(rgb_path)
        np.save(height_path, height_tile)
        Image.fromarray((~valid_mask(height_tile)).astype(np.uint8) * 255).save(invalid_path)
        colorize_height(height_tile).save(height_vis_path)
        overlay_invalid(rgb_tile, height_tile).save(overlay_path)
        prepared.append(
            {
                **item,
                "rgb": str(rgb_path),
                "height_sparse": str(height_path),
                "invalid_mask": str(invalid_path),
                "height_sparse_vis": str(height_vis_path),
                "rgb_invalid_overlay": str(overlay_path),
            }
        )
    return prepared


def run_tile(item: dict, args: argparse.Namespace) -> dict:
    tile_id = item["tile_id"]
    tile_out = args.outdir / "tiles" / tile_id
    tile_out.mkdir(parents=True, exist_ok=True)
    done = tile_out / "18_completed_elevation.npy"
    if done.exists() and not args.force:
        return {"tile_id": tile_id, "status": "skipped", "outdir": str(tile_out)}

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)
    cmd = [
        str(RUNNER),
        "--rgb",
        item["rgb"],
        "--depth",
        item["height_sparse"],
        "--depth-semantics",
        "elevation",
        "--camera-margin-m",
        str(args.camera_margin_m),
        "--input-height",
        "768",
        "--input-width",
        "1024",
        "--outdir",
        str(tile_out),
    ]
    log_path = tile_out / "run.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=str(WORKSPACE), env=env, stdout=log, stderr=subprocess.STDOUT)
    status = "completed" if proc.returncode == 0 and done.exists() else "failed"
    result = {
        "tile_id": tile_id,
        "status": status,
        "returncode": proc.returncode,
        "outdir": str(tile_out),
        "log": str(log_path),
    }
    if status != "completed":
        raise RuntimeError(f"InfiniDepth failed for {tile_id}; see {log_path}")
    return result


def save_review(item: dict, result: dict) -> str | None:
    tile_out = Path(result["outdir"])
    completed_path = tile_out / "18_completed_elevation.npy"
    if not completed_path.exists():
        return None
    rgb = Image.open(item["rgb"]).convert("RGB")
    sparse = np.load(item["height_sparse"]).astype(np.float32)
    completed = np.load(completed_path).astype(np.float32)
    vals = []
    for arr in (sparse, completed):
        mask = valid_mask(arr)
        if mask.any():
            vals.append(arr[mask])
    all_vals = np.concatenate(vals) if vals else np.array([], dtype=np.float32)
    lo = float(np.percentile(all_vals, 1)) if all_vals.size else 0.0
    hi = float(np.percentile(all_vals, 99)) if all_vals.size else 1.0
    panels = [
        label(rgb, "NB2 4K RGB tile"),
        label(overlay_invalid(rgb, sparse), "invalid overlay"),
        label(colorize_height(sparse, lo, hi), "input sparse height"),
        label(colorize_height(completed, lo, hi), "completed height"),
    ]
    gap = 10
    canvas = Image.new("RGB", (2 * panels[0].width + gap, 2 * panels[0].height + gap), "white")
    for idx, panel in enumerate(panels):
        x = (idx % 2) * (panels[0].width + gap)
        y = (idx // 2) * (panels[0].height + gap)
        canvas.paste(panel, (x, y))
    review_dir = tile_out.parents[1] / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    review_path = review_dir / f"{item['tile_id']}_review.png"
    canvas.save(review_path)
    return str(review_path)


def main() -> int:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    superres, tile_current, tile_plan = load_stage3_sources()

    rgb_path = Path(superres["rgb_4096_nb2"])
    height_path = Path(superres["height_4096_npy"])
    rgb_4096 = Image.open(rgb_path).convert("RGB")
    height_4096 = np.load(height_path).astype(np.float32)
    if rgb_4096.size != (4096, 4096):
        raise ValueError(f"Expected 4096x4096 RGB, got {rgb_4096.size}: {rgb_path}")
    if height_4096.shape != (4096, 4096):
        raise ValueError(f"Expected 4096x4096 height, got {height_4096.shape}: {height_path}")

    records = build_tile_records(tile_plan, height_4096)
    inventory = {
        "role": "stage3_win0356_tile_inventory",
        "tile_plan_current": str(STAGE3 / "manifests/tile_plan_current.json"),
        "rgb_4096": str(rgb_path),
        "height_4096": str(height_path),
        "tiles": records,
    }
    write_json(args.outdir / "tile_inventory.json", inventory)
    if args.list_tiles:
        print(json.dumps(inventory, indent=2, ensure_ascii=False))
        return 0

    selected = select_tiles(records, args)
    prepared = prepare_tile_inputs(rgb_4096, height_4096, selected, args.outdir)

    results = []
    if not args.prepare_only:
        for item in prepared:
            result = run_tile(item, args)
            result["review"] = save_review(item, result)
            results.append(result)

    manifest = {
        "role": "stage3_infinidepth_win0356_tiles",
        "runner": str(RUNNER),
        "superres_current": str(STAGE3 / "manifests/superres_current.json"),
        "tile_plan_current": str(STAGE3 / "manifests/tile_plan_current.json"),
        "rgb_4096": str(rgb_path),
        "height_4096": str(height_path),
        "outdir": str(args.outdir),
        "cuda_visible_devices": str(args.cuda_visible_devices),
        "camera_margin_m": float(args.camera_margin_m),
        "tile_count_available": len(records),
        "selected_tiles": prepared,
        "results": results,
    }
    write_json(args.outdir / "summary.json", manifest)
    write_json(STAGE3 / "manifests/infinidepth_current.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
