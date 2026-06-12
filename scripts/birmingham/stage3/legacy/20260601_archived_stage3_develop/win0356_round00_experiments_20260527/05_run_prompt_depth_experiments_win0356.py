#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path(__file__).resolve().parents[4]
STAGE3 = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527"
RUNNER = WORKSPACE / "scripts/stage3/run_infinidepth_pred_fill.sh"
OUTDIR_DEFAULT = STAGE3 / "05_prompt_depth_experiments_win0356_v1"

TOP_LEFT_TILE = "tile_r00_c00_x0000_y0000"
RNG_SEED = 20260527
KNN_DIAMETER = 3
ERODE_DIAMETER = 9
KNN_K = 5
PROMPT_POINTS = 1500
REPEATS = 4


@dataclass(frozen=True)
class Strategy:
    name: str
    kind: str
    random: bool
    band_px: int | None = None
    tau_px: float | None = None


STRATEGIES = [
    Strategy("original_random1500", "uniform", random=True),
    Strategy("focus_invalid_band32_random1500", "band", random=True, band_px=32),
    Strategy("focus_invalid_band64_random1500", "band", random=True, band_px=64),
    Strategy("focus_invalid_exp_tau64_random1500", "weighted_exp", random=True, tau_px=64.0),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage3 win0356 prompt-depth allocation experiments on four non-overlapping tiles."
    )
    parser.add_argument("--outdir", type=Path, default=OUTDIR_DEFAULT)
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


def boxes_overlap(a: dict, b: dict) -> bool:
    ax0, ay0, ax1, ay1 = a["box_xyxy_4k"]
    bx0, by0, bx1, by1 = b["box_xyxy_4k"]
    return max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0)) > 0


def mutually_nonoverlap(items: list[dict]) -> bool:
    for i, item in enumerate(items):
        for other in items[i + 1 :]:
            if boxes_overlap(item, other):
                return False
    return True


def select_tiles(records: list[dict], seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    by_id = {item["tile_id"]: item for item in records}
    top_left = by_id[TOP_LEFT_TILE]
    candidates = [item for item in records if item["tile_id"] != TOP_LEFT_TILE and not boxes_overlap(top_left, item)]

    medium = [item for item in candidates if 80_000 <= item["invalid_pixels"] <= 180_000]
    high = [item for item in candidates if item["invalid_pixels"] >= 300_000]
    medium = list(rng.permutation(medium))
    high = list(rng.permutation(high))

    for med in medium:
        high_ok = [item for item in high if not boxes_overlap(med, item)]
        high_ok = list(rng.permutation(high_ok))
        for i, h1 in enumerate(high_ok):
            for h2 in high_ok[i + 1 :]:
                selected = [top_left, med, h1, h2]
                if mutually_nonoverlap(selected):
                    return selected
    raise RuntimeError("Could not select one medium and two high non-overlapping tiles.")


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
        "knn_radius": KNN_DIAMETER // 2,
        "knn_k": KNN_K,
        "erode_diameter": ERODE_DIAMETER,
        "erode_radius": ERODE_DIAMETER // 2,
        "erode_radius_gt_knn_radius": (ERODE_DIAMETER // 2) > (KNN_DIAMETER // 2),
        "raw_invalid_pixels": int(invalid.sum()),
        "knn_fill_pixels": int(knn_fill.sum()),
        "remaining_after_knn_pixels": int(remaining_after_knn.sum()),
        "final_invalid_pixels": int(final_invalid.sum()),
        "height_sparse_stats": stats(sparse),
    }
    return sparse, masks, summary


def choose_points(rng: np.random.Generator, mask: np.ndarray, n: int, weights: np.ndarray | None = None) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("No eligible prompt points")
    count = min(n, len(xs))
    if weights is None:
        idx = rng.choice(len(xs), size=count, replace=False)
    else:
        p = weights[ys, xs].astype(np.float64)
        p[~np.isfinite(p)] = 0.0
        if p.sum() <= 0:
            idx = rng.choice(len(xs), size=count, replace=False)
        else:
            p /= p.sum()
            idx = rng.choice(len(xs), size=count, replace=False, p=p)
    out = np.zeros(mask.shape, dtype=bool)
    out[ys[idx], xs[idx]] = True
    return out


def make_prompt_depth(
    strategy: Strategy,
    camera_depth: np.ndarray,
    final_invalid: np.ndarray,
    repeat: int,
    seed: int,
) -> tuple[np.ndarray | None, np.ndarray, dict]:
    valid = valid_mask(camera_depth)
    rng = np.random.default_rng(seed + repeat * 1009 + sum(ord(c) for c in strategy.name))
    dist = cv2.distanceTransform((~final_invalid).astype(np.uint8), cv2.DIST_L2, 3)
    if strategy.kind == "uniform":
        point_mask = choose_points(rng, valid, PROMPT_POINTS)
    elif strategy.kind == "band":
        eligible = valid & (dist > 0) & (dist <= int(strategy.band_px))
        if int(eligible.sum()) < PROMPT_POINTS:
            eligible = valid
        point_mask = choose_points(rng, eligible, PROMPT_POINTS)
    elif strategy.kind == "weighted_exp":
        weights = np.exp(-np.maximum(dist, 0.0) / float(strategy.tau_px))
        weights[~valid] = 0.0
        point_mask = choose_points(rng, valid, PROMPT_POINTS, weights=weights)
    else:
        raise ValueError(strategy.kind)

    prompt_depth = np.zeros_like(camera_depth, dtype=np.float32)
    prompt_depth[point_mask] = camera_depth[point_mask]
    near32 = int((point_mask & (dist <= 32) & (dist > 0)).sum())
    near64 = int((point_mask & (dist <= 64) & (dist > 0)).sum())
    return prompt_depth, point_mask, {
        "strategy": strategy.name,
        "repeat": repeat,
        "random": True,
        "prompt_valid_points": int(point_mask.sum()),
        "points_within_32px_of_invalid": near32,
        "points_within_64px_of_invalid": near64,
    }


def overlay_prompt(base: Image.Image, invalid: np.ndarray, points: np.ndarray) -> Image.Image:
    arr = np.asarray(base.convert("RGB")).copy()
    arr[invalid] = (0.45 * arr[invalid] + 0.55 * np.array([255, 0, 255])).astype(np.uint8)
    ys, xs = np.nonzero(points)
    for dy in (-1, 0, 1):
        yy = np.clip(ys + dy, 0, arr.shape[0] - 1)
        for dx in (-1, 0, 1):
            xx = np.clip(xs + dx, 0, arr.shape[1] - 1)
            arr[yy, xx] = np.array([0, 255, 255], dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def label(img: Image.Image, text: str) -> Image.Image:
    header = 36
    canvas = Image.new("RGB", (img.width, img.height + header), "white")
    canvas.paste(img.convert("RGB"), (0, header))
    ImageDraw.Draw(canvas).text((8, 10), text[:150], fill="black")
    return canvas


def prepare(args: argparse.Namespace) -> dict:
    if args.force and args.outdir.exists():
        shutil.rmtree(args.outdir)
    args.outdir.mkdir(parents=True, exist_ok=True)

    superres = read_json(STAGE3 / "manifests/superres_current.json")
    inventory_path = STAGE3 / "04_infinidepth_win0356_tiles_v1/tile_inventory.json"
    if not inventory_path.exists():
        subprocess.run(
            [
                "python3",
                str(WORKSPACE / "scripts/stage3/develop/win0356_round00_experiments_20260527/04_run_infinidepth_win0356_tiles.py"),
                "--list-tiles",
                "--outdir",
                str(inventory_path.parent),
            ],
            cwd=str(WORKSPACE),
            check=True,
            stdout=subprocess.DEVNULL,
        )
    inventory = read_json(inventory_path)
    selected = select_tiles(inventory["tiles"], args.seed)

    rgb_4096 = Image.open(superres["rgb_4096_nb2"]).convert("RGB")
    height_4096 = np.load(superres["height_4096_npy"]).astype(np.float32)
    tile_records = []
    tasks = []
    for tile in selected:
        tile_id = tile["tile_id"]
        x0, y0, x1, y1 = tile["box_xyxy_4k"]
        tile_root = args.outdir / "tiles" / tile_id
        input_dir = tile_root / "inputs"
        input_dir.mkdir(parents=True, exist_ok=True)
        rgb_tile = rgb_4096.crop((x0, y0, x1, y1))
        height_raw = height_4096[y0:y1, x0:x1].astype(np.float32)
        height_sparse, masks, prep_summary = preprocess_height(height_raw)
        valid = valid_mask(height_sparse)
        zmax = float(height_sparse[valid].max())
        camera_height = zmax + 5.0
        camera_depth = np.zeros_like(height_sparse, dtype=np.float32)
        camera_depth[valid] = camera_height - height_sparse[valid]

        rgb_path = input_dir / f"{tile_id}_rgb_nb2_4k.png"
        raw_height_path = input_dir / f"{tile_id}_height_raw.npy"
        sparse_path = input_dir / f"{tile_id}_height_knn{KNN_DIAMETER:02d}_erode{ERODE_DIAMETER:02d}.npy"
        camera_depth_path = input_dir / f"{tile_id}_camera_depth_for_prompts.npy"
        rgb_tile.save(rgb_path)
        np.save(raw_height_path, height_raw)
        np.save(sparse_path, height_sparse)
        np.save(camera_depth_path, camera_depth)
        colorize_height(height_sparse).save(input_dir / f"{tile_id}_height_sparse_vis.png")
        for name, mask in masks.items():
            save_mask(mask, input_dir / f"{tile_id}_{name}.png")

        strategy_records = []
        for strategy in STRATEGIES:
            repeat_count = REPEATS if strategy.random else 1
            for repeat in range(repeat_count):
                strat_dir = tile_root / "strategies" / strategy.name / f"repeat_{repeat:02d}"
                strat_dir.mkdir(parents=True, exist_ok=True)
                prompt_depth, point_mask, prompt_summary = make_prompt_depth(
                    strategy,
                    camera_depth,
                    masks["final_invalid"],
                    repeat,
                    args.seed + int(tile["row"]) * 100 + int(tile["col"]) * 17,
                )
                prompt_path = None
                if prompt_depth is not None:
                    prompt_path = strat_dir / "prompt_depth.npy"
                    np.save(prompt_path, prompt_depth)
                save_mask(point_mask, strat_dir / "prompt_point_mask.png")
                overlay_prompt(colorize_height(height_sparse), masks["final_invalid"], point_mask).save(
                    strat_dir / "input_prompt_distribution.png"
                )
                write_json(strat_dir / "prompt_summary.json", prompt_summary)
                task = {
                    "tile_id": tile_id,
                    "strategy": strategy.name,
                    "repeat": repeat,
                    "random": strategy.random,
                    "rgb": str(rgb_path),
                    "depth": str(sparse_path),
                    "prompt_depth": str(prompt_path) if prompt_path else None,
                    "outdir": str(strat_dir / "infinidepth"),
                    "log": str(strat_dir / "run.log"),
                    "camera_height": camera_height,
                    "batch_forward_size": int(args.batch_forward_size),
                }
                tasks.append(task)
                strategy_records.append({**prompt_summary, "task": task})

        tile_records.append(
            {
                **tile,
                "selection_class": "fixed_top_left" if tile_id == TOP_LEFT_TILE else (
                    "medium_invalid" if tile["invalid_pixels"] < 200_000 else "high_invalid"
                ),
                "rgb": str(rgb_path),
                "height_raw": str(raw_height_path),
                "height_sparse": str(sparse_path),
                "camera_depth_for_prompts": str(camera_depth_path),
                "camera_height_m": camera_height,
                "preprocess": prep_summary,
                "strategies": strategy_records,
            }
        )

    manifest = {
        "role": "stage3_win0356_prompt_depth_experiments",
        "seed": int(args.seed),
        "outdir": str(args.outdir),
        "source_rgb_4096": superres["rgb_4096_nb2"],
        "source_height_4096": superres["height_4096_npy"],
        "selection_rule": (
            "Fixed top-left tile, plus deterministic-random one medium-invalid and two high-invalid "
            "tiles; all four boxes must be mutually non-overlapping."
        ),
        "preprocess_rule": (
            f"Stage2 legacy style: KNN local fill diameter {KNN_DIAMETER}, then dilate/erode "
            f"remaining invalid with diameter {ERODE_DIAMETER}; erode radius > KNN radius."
        ),
        "strategies": [strategy.__dict__ for strategy in STRATEGIES],
        "selected_tiles": tile_records,
        "tasks": tasks,
    }
    write_json(args.outdir / "manifest.json", manifest)
    return manifest


def run_task(task: dict, cuda_device: str, force: bool) -> dict:
    outdir = Path(task["outdir"])
    done = outdir / "18_completed_elevation.npy"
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
        str(task["camera_height"]),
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
    ]
    if task["prompt_depth"]:
        cmd.extend(["--prompt-depth", task["prompt_depth"]])
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with Path(task["log"]).open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=str(WORKSPACE), env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0 or not done.exists():
        return {**task, "status": "failed", "returncode": proc.returncode, "cuda_device": cuda_device}
    return {**task, "status": "completed", "returncode": proc.returncode, "cuda_device": cuda_device}


def raw_pred_elevation(run_dir: Path, camera_height: float) -> np.ndarray:
    pred_depth = np.load(run_dir / "12_pred_depth_final.npy").astype(np.float32)
    out = np.zeros_like(pred_depth, dtype=np.float32)
    valid = valid_mask(pred_depth)
    out[valid] = camera_height - pred_depth[valid]
    return out


def build_strategy_grid(tile_root: Path, tile_record: dict, strategy: Strategy) -> str:
    strategy_root = tile_root / "strategies" / strategy.name
    rows = []
    repeat_count = REPEATS if strategy.random else 1
    original_rgb = Image.open(tile_record["rgb"]).convert("RGB")
    for repeat in range(REPEATS):
        src_repeat = repeat if repeat < repeat_count else 0
        rep_dir = strategy_root / f"repeat_{src_repeat:02d}"
        run_dir = rep_dir / "infinidepth"
        input_img = Image.open(rep_dir / "input_prompt_distribution.png").convert("RGB")
        raw_elev = raw_pred_elevation(run_dir, float(tile_record["camera_height_m"]))
        completed = np.load(run_dir / "18_completed_elevation.npy").astype(np.float32)
        vals = np.concatenate([arr[valid_mask(arr)] for arr in (raw_elev, completed) if valid_mask(arr).any()])
        lo = float(np.percentile(vals, 1)) if vals.size else 0.0
        hi = float(np.percentile(vals, 99)) if vals.size else 1.0
        row = [
            label(original_rgb, f"repeat {repeat}: original RGB"),
            label(input_img, f"repeat {repeat}: input + prompt"),
            label(colorize_height(raw_elev, lo, hi), "raw InfiniDepth elevation"),
            label(colorize_height(completed, lo, hi), "pred-fill completed elevation"),
        ]
        rows.append(row)

    cell_w = max(panel.width for row in rows for panel in row)
    cell_h = max(panel.height for row in rows for panel in row)
    gap = 10
    canvas = Image.new("RGB", (4 * cell_w + 3 * gap, 4 * cell_h + 3 * gap), "white")
    for r, row in enumerate(rows):
        for c, panel in enumerate(row):
            canvas.paste(panel, (c * (cell_w + gap), r * (cell_h + gap)))
    out = strategy_root / f"{strategy.name}_4x3_review.png"
    canvas.save(out)
    return str(out)


def build_reviews(manifest: dict) -> dict:
    reviews = []
    by_tile = {tile["tile_id"]: tile for tile in manifest["selected_tiles"]}
    for tile_id, tile_record in by_tile.items():
        tile_root = Path(manifest["outdir"]) / "tiles" / tile_id
        for strategy in STRATEGIES:
            review = build_strategy_grid(tile_root, tile_record, strategy)
            reviews.append({"tile_id": tile_id, "strategy": strategy.name, "review_4x3": review})
    return {"reviews": reviews}


def main() -> int:
    args = parse_args()
    manifest = prepare(args)
    if args.prepare_only:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 0

    cuda_devices = [item.strip() for item in args.cuda_devices.split(",") if item.strip()]
    if not cuda_devices:
        raise ValueError("--cuda-devices is empty")
    workers = min(max(1, int(args.workers)), len(cuda_devices), len(manifest["tasks"]))
    results = []
    pending_tasks = []
    for task in manifest["tasks"]:
        done = Path(task["outdir"]) / "18_completed_elevation.npy"
        if done.exists() and not args.force:
            results.append({**task, "status": "skipped", "cuda_device": None})
        else:
            pending_tasks.append(task)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        for idx, task in enumerate(pending_tasks):
            futures.append(pool.submit(run_task, task, cuda_devices[idx % len(cuda_devices)], args.force))
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"{result['status'].upper()} {result['tile_id']} {result['strategy']} r{result['repeat']:02d} gpu={result['cuda_device']}", flush=True)
            if result["status"] == "failed":
                raise RuntimeError(f"Failed task; see {result['log']}")

    manifest["run_results"] = sorted(results, key=lambda r: (r["tile_id"], r["strategy"], r["repeat"]))
    review_summary = build_reviews(manifest)
    manifest.update(review_summary)
    write_json(Path(manifest["outdir"]) / "summary.json", manifest)
    write_json(STAGE3 / "manifests/prompt_depth_experiments_current.json", manifest)
    print(json.dumps({"summary": str(Path(manifest["outdir"]) / "summary.json"), **review_summary}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
