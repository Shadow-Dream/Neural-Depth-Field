#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path(__file__).resolve().parents[4]
STAGE3 = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527"
RUNNER = WORKSPACE / "scripts/stage3/run_infinidepth_pred_fill.sh"
DEFAULT_OUTDIR = STAGE3 / "32_win0356_all_tiles_prompt1500_predict_v1"

RNG_SEED = 20260529
KNN_DIAMETER = 3
ERODE_DIAMETER = 9
KNN_K = 5
PROMPT_POINTS = 1500


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run original Stage3 InfiniDepth DepthSensor prompt1500 prediction for all win0356 1024x768 tiles."
    )
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    parser.add_argument("--cuda-devices", default="2,3,4,5")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--batch-forward-size", type=int, default=10000)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def valid_mask(arr: np.ndarray) -> np.ndarray:
    return np.isfinite(arr) & (arr > 1.0e-6)


def stats(arr: np.ndarray) -> dict:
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


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def local_knn_fill(height: np.ndarray, valid: np.ndarray, fill_mask: np.ndarray) -> np.ndarray:
    filled = height.copy()
    ys, xs = np.nonzero(fill_mask)
    if len(ys) == 0:
        return filled
    radius = KNN_DIAMETER // 2
    h, w = height.shape
    offsets = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            offsets.append((dy * dy + dx * dx, dy, dx))
    offsets.sort()
    count = np.zeros(len(ys), dtype=np.int16)
    weight_sum = np.zeros(len(ys), dtype=np.float32)
    value_sum = np.zeros(len(ys), dtype=np.float32)
    for dist2, dy, dx in offsets:
        if not np.any(count < KNN_K):
            break
        sy = ys + dy
        sx = xs + dx
        inside = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w) & (count < KNN_K)
        if not np.any(inside):
            continue
        supported = inside.copy()
        supported[inside] = valid[sy[inside], sx[inside]]
        if not np.any(supported):
            continue
        weight = 1.0 / max(float(dist2), 1.0)
        value_sum[supported] += height[sy[supported], sx[supported]].astype(np.float32) * weight
        weight_sum[supported] += weight
        count[supported] += 1
    ok = count > 0
    filled[ys[ok], xs[ok]] = value_sum[ok] / weight_sum[ok]
    return filled


def preprocess_height(height: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    valid = valid_mask(height)
    invalid = ~valid
    knn_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (KNN_DIAMETER, KNN_DIAMETER))
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ERODE_DIAMETER, ERODE_DIAMETER))
    knn_support = cv2.dilate(valid.astype(np.uint8), knn_kernel, iterations=1, borderType=cv2.BORDER_CONSTANT).astype(bool)
    knn_fill = knn_support & invalid
    knn_height = local_knn_fill(height, valid, knn_fill)
    remaining_after_knn = invalid & (~knn_fill)
    final_invalid = cv2.dilate(
        remaining_after_knn.astype(np.uint8),
        erode_kernel,
        iterations=1,
        borderType=cv2.BORDER_CONSTANT,
    ).astype(bool)
    sparse = knn_height.astype(np.float32)
    sparse[final_invalid] = np.nan
    masks = {
        "raw_invalid": invalid,
        "knn_fill": knn_fill,
        "remaining_after_knn": remaining_after_knn,
        "final_invalid": final_invalid,
        "valid_after_preprocess": valid_mask(sparse),
    }
    summary = {
        "knn_diameter": KNN_DIAMETER,
        "knn_k": KNN_K,
        "erode_diameter": ERODE_DIAMETER,
        "raw_invalid_pixels": int(invalid.sum()),
        "knn_fill_pixels": int(knn_fill.sum()),
        "remaining_after_knn_pixels": int(remaining_after_knn.sum()),
        "final_invalid_pixels": int(final_invalid.sum()),
        "height_sparse_stats": stats(sparse),
    }
    return sparse, masks, summary


def make_prompt_depth(camera_depth: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    valid = valid_mask(camera_depth)
    ys, xs = np.nonzero(valid)
    if len(xs) == 0:
        raise ValueError("No valid prompt candidates.")
    rng = np.random.default_rng(seed)
    count = min(PROMPT_POINTS, len(xs))
    idx = rng.choice(len(xs), size=count, replace=False)
    point_mask = np.zeros(valid.shape, dtype=bool)
    point_mask[ys[idx], xs[idx]] = True
    prompt_depth = np.zeros_like(camera_depth, dtype=np.float32)
    prompt_depth[point_mask] = camera_depth[point_mask]
    return prompt_depth, point_mask


def colorize_array(arr: np.ndarray, lo: float, hi: float, invalid_red: bool = True) -> Image.Image:
    valid = np.isfinite(arr)
    norm = np.zeros(arr.shape, dtype=np.float32)
    norm[valid] = np.clip((arr[valid] - lo) / max(hi - lo, 1.0e-6), 0.0, 1.0)
    rgb = (matplotlib.colormaps["turbo"](norm)[..., :3] * 255.0).astype(np.uint8)
    if invalid_red:
        rgb[~valid] = np.array([255, 0, 0], dtype=np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def label(img: Image.Image, text: str, width: int = 256) -> Image.Image:
    img = img.convert("RGB")
    if img.width != width:
        scale = width / img.width
        img = img.resize((width, int(round(img.height * scale))), Image.Resampling.LANCZOS)
    header = 30
    canvas = Image.new("RGB", (img.width, img.height + header), "white")
    canvas.paste(img, (0, header))
    ImageDraw.Draw(canvas).text((6, 9), text[:80], fill="black")
    return canvas


def prepare(args: argparse.Namespace) -> dict:
    if args.force and args.outdir.exists():
        shutil.rmtree(args.outdir)
    args.outdir.mkdir(parents=True, exist_ok=True)
    superres = read_json(STAGE3 / "manifests/superres_current.json")
    tile_current = read_json(STAGE3 / "manifests/tile_plan_current.json")
    tile_plan = read_json(Path(tile_current["current_tile_plan"]))
    rgb_4096 = Image.open(superres["rgb_4096_nb2"]).convert("RGB")
    height_4096 = np.load(superres["height_4096_npy"]).astype(np.float32)

    tasks = []
    tile_records = []
    for tile in tile_plan["tiles"]:
        tile_id = tile["tile_id"]
        x0, y0, x1, y1 = tile["box_xyxy_4k"]
        tile_root = args.outdir / "tiles" / tile_id
        input_dir = tile_root / "inputs"
        input_dir.mkdir(parents=True, exist_ok=True)
        rgb_tile = rgb_4096.crop((x0, y0, x1, y1))
        height_raw = height_4096[y0:y1, x0:x1].astype(np.float32)
        height_sparse, masks, prep_summary = preprocess_height(height_raw)
        valid = valid_mask(height_sparse)
        if not valid.any():
            continue
        camera_height = float(height_sparse[valid].max() + 5.0)
        camera_depth = np.zeros_like(height_sparse, dtype=np.float32)
        camera_depth[valid] = camera_height - height_sparse[valid]
        prompt_depth, prompt_mask = make_prompt_depth(
            camera_depth,
            seed=int(args.seed) + int(tile["row"]) * 1009 + int(tile["col"]) * 9176,
        )

        rgb_path = input_dir / f"{tile_id}_rgb_nb2_4k.png"
        height_raw_path = input_dir / f"{tile_id}_height_raw.npy"
        height_sparse_path = input_dir / f"{tile_id}_height_knn{KNN_DIAMETER:02d}_erode{ERODE_DIAMETER:02d}.npy"
        camera_depth_path = input_dir / f"{tile_id}_camera_depth_for_prompts.npy"
        prompt_depth_path = input_dir / f"{tile_id}_prompt_depth_random{PROMPT_POINTS}.npy"
        rgb_tile.save(rgb_path)
        np.save(height_raw_path, height_raw)
        np.save(height_sparse_path, height_sparse)
        np.save(camera_depth_path, camera_depth)
        np.save(prompt_depth_path, prompt_depth)
        for name, mask in masks.items():
            save_mask(mask, input_dir / f"{tile_id}_{name}.png")
        save_mask(prompt_mask, input_dir / f"{tile_id}_prompt_mask_random{PROMPT_POINTS}.png")

        outdir = tile_root / "infinidepth"
        log_path = tile_root / "run.log"
        task = {
            "tile_id": tile_id,
            "row": int(tile["row"]),
            "col": int(tile["col"]),
            "box_xyxy_4k": tile["box_xyxy_4k"],
            "rgb": str(rgb_path),
            "depth": str(height_sparse_path),
            "prompt_depth": str(prompt_depth_path),
            "outdir": str(outdir),
            "log": str(log_path),
            "camera_height_m": camera_height,
            "prompt_points": int(prompt_mask.sum()),
            "batch_forward_size": int(args.batch_forward_size),
        }
        tasks.append(task)
        tile_records.append(
            {
                **tile,
                "rgb": str(rgb_path),
                "height_raw": str(height_raw_path),
                "height_sparse": str(height_sparse_path),
                "camera_depth_for_prompts": str(camera_depth_path),
                "prompt_depth": str(prompt_depth_path),
                "camera_height_m": camera_height,
                "prompt_points": int(prompt_mask.sum()),
                "preprocess": prep_summary,
            }
        )

    manifest = {
        "role": "win0356_all_tiles_prompt1500_predict",
        "source_rgb_4096": superres["rgb_4096_nb2"],
        "source_height_4096": superres["height_4096_npy"],
        "tile_plan": str(Path(tile_current["current_tile_plan"])),
        "tile_size_wh": [1024, 768],
        "prompt_points_requested": PROMPT_POINTS,
        "preprocess_rule": f"KNN local fill diameter {KNN_DIAMETER}, then dilate remaining invalid with diameter {ERODE_DIAMETER}.",
        "tasks": tasks,
        "tiles": tile_records,
    }
    write_json(args.outdir / "manifest.json", manifest)
    return manifest


def run_task(task: dict, cuda_device: str, force: bool) -> dict:
    outdir = Path(task["outdir"])
    done = outdir / "13_pred_disparity_final.npy"
    if done.exists() and not force:
        return {**task, "status": "skipped", "cuda_device": cuda_device}
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(RUNNER),
        "--rgb",
        task["rgb"],
        "--depth",
        task["depth"],
        "--depth-semantics",
        "elevation",
        "--camera-height-m",
        str(task["camera_height_m"]),
        "--camera-margin-m",
        "5.0",
        "--input-height",
        "768",
        "--input-width",
        "1024",
        "--batch-forward-size",
        str(task["batch_forward_size"]),
        "--outdir",
        str(outdir),
        "--prompt-depth",
        task["prompt_depth"],
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with Path(task["log"]).open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=str(WORKSPACE), env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0 or not done.exists():
        return {**task, "status": "failed", "returncode": proc.returncode, "cuda_device": cuda_device}
    return {**task, "status": "completed", "returncode": proc.returncode, "cuda_device": cuda_device}


def build_disparity_review(manifest: dict, results: list[dict], outdir: Path) -> dict:
    ok = [item for item in results if item["status"] in {"completed", "skipped"}]
    arrays = []
    for item in ok:
        path = Path(item["outdir"]) / "13_pred_disparity_final.npy"
        if path.exists():
            arr = np.load(path).astype(np.float32)
            valid = np.isfinite(arr)
            if valid.any():
                arrays.append(arr[valid])
    vals = np.concatenate(arrays) if arrays else np.array([], dtype=np.float32)
    lo = float(np.percentile(vals, 1)) if vals.size else 0.0
    hi = float(np.percentile(vals, 99)) if vals.size else 1.0

    panels = []
    for item in sorted(ok, key=lambda r: (int(r["row"]), int(r["col"]))):
        arr = np.load(Path(item["outdir"]) / "13_pred_disparity_final.npy").astype(np.float32)
        img = colorize_array(arr, lo, hi, invalid_red=False)
        panels.append(label(img, f"{item['tile_id']} p={item['prompt_points']}"))
    cols = 5
    rows = int(np.ceil(len(panels) / cols)) if panels else 0
    gap = 8
    cell_w = max((p.width for p in panels), default=256)
    cell_h = max((p.height for p in panels), default=222)
    sheet = Image.new("RGB", (cols * cell_w + (cols - 1) * gap, rows * cell_h + max(rows - 1, 0) * gap), "white")
    for idx, panel in enumerate(panels):
        x = (idx % cols) * (cell_w + gap)
        y = (idx // cols) * (cell_h + gap)
        sheet.paste(panel, (x, y))
    review_dir = outdir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = review_dir / "all_30_tiles_pred_disparity_final_contact_sheet.jpg"
    sheet.save(sheet_path, quality=95)
    review = {
        "pred_disparity_final_contact_sheet": str(sheet_path),
        "global_color_percentiles": {"p01": lo, "p99": hi},
        "tile_count": len(panels),
    }
    write_json(review_dir / "review_summary.json", review)
    return review


def main() -> int:
    args = parse_args()
    manifest = prepare(args)
    if args.prepare_only:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 0

    cuda_devices = [item.strip() for item in args.cuda_devices.split(",") if item.strip()]
    workers = min(max(1, int(args.workers)), len(cuda_devices), len(manifest["tasks"]))
    results = []
    pending = []
    for task in manifest["tasks"]:
        done = Path(task["outdir"]) / "13_pred_disparity_final.npy"
        if done.exists() and not args.force:
            results.append({**task, "status": "skipped", "cuda_device": None})
        else:
            pending.append(task)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(run_task, task, cuda_devices[idx % len(cuda_devices)], args.force)
            for idx, task in enumerate(pending)
        ]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"{result['status'].upper()} {result['tile_id']} r{result['row']} c{result['col']} gpu={result['cuda_device']}",
                flush=True,
            )
            if result["status"] == "failed":
                raise RuntimeError(f"Failed task; see {result['log']}")

    results = sorted(results, key=lambda r: (int(r["row"]), int(r["col"])))
    review = build_disparity_review(manifest, results, args.outdir)
    manifest["run_results"] = results
    manifest["review"] = review
    write_json(args.outdir / "summary.json", manifest)
    print(json.dumps({"summary": str(args.outdir / "summary.json"), **review}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
