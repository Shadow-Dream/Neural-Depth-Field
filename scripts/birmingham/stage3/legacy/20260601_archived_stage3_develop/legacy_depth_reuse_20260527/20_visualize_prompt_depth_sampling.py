#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path("/file/share/data_jyz/uav")
DEFAULT_TILE_DIR = (
    ROOT
    / "generation_workspace/outputs/birmingham/stage2/21_infinidepth_manual_sequential_tiles_v1"
    / "triptych_b00_j000_win0003_r00660_01988_c06636_07964/knn03_erode03"
    / "step04_complete_right_and_down_after_top_left/tile_runs/tile_r01_c00_x0000_y0256"
)
DEFAULT_OUTDIR = (
    ROOT
    / "generation_workspace/outputs/birmingham/stage2/22_prompt_depth_sampling_review_v1"
    / "triptych_b00_j000_win0003_r00660_01988_c06636_07964/knn03_erode03"
    / "tile_r01_c00_x0000_y0256"
)


def valid_mask(depth: np.ndarray) -> np.ndarray:
    return np.isfinite(depth) & (depth > 1.0e-6)


def choose_uniform(rng: np.random.Generator, mask: np.ndarray, n: int, taken: np.ndarray | None = None) -> np.ndarray:
    eligible = mask.copy()
    if taken is not None:
        eligible &= ~taken
    ys, xs = np.nonzero(eligible)
    if len(xs) < n:
        raise ValueError(f"Not enough eligible pixels: requested {n}, have {len(xs)}")
    idx = rng.choice(len(xs), size=n, replace=False)
    out = np.zeros(mask.shape, dtype=bool)
    out[ys[idx], xs[idx]] = True
    return out


def choose_weighted(
    rng: np.random.Generator,
    mask: np.ndarray,
    n: int,
    weights: np.ndarray,
    taken: np.ndarray | None = None,
) -> np.ndarray:
    eligible = mask.copy()
    if taken is not None:
        eligible &= ~taken
    ys, xs = np.nonzero(eligible)
    if len(xs) < n:
        raise ValueError(f"Not enough eligible pixels: requested {n}, have {len(xs)}")
    p = weights[ys, xs].astype(np.float64)
    if not np.isfinite(p).all() or p.sum() <= 0:
        raise ValueError("Invalid sampling weights")
    p /= p.sum()
    idx = rng.choice(len(xs), size=n, replace=False, p=p)
    out = np.zeros(mask.shape, dtype=bool)
    out[ys[idx], xs[idx]] = True
    return out


def colorize_depth(depth: np.ndarray) -> Image.Image:
    valid = valid_mask(depth)
    vals = depth[valid]
    lo = float(np.percentile(vals, 1)) if vals.size else 0.0
    hi = float(np.percentile(vals, 99)) if vals.size else 1.0
    norm = np.zeros(depth.shape, dtype=np.float32)
    norm[valid] = np.clip((depth[valid] - lo) / max(hi - lo, 1.0e-6), 0.0, 1.0)
    rgb = (matplotlib.colormaps["turbo"](norm)[..., :3] * 255.0).astype(np.uint8)
    rgb[~valid] = np.array([255, 0, 255], dtype=np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def overlay_points(base: Image.Image, points: np.ndarray, boundary_y: int = 512) -> Image.Image:
    img = base.convert("RGB")
    arr = np.asarray(img).copy()
    ys, xs = np.nonzero(points)
    for dy in (-1, 0, 1):
        yy = np.clip(ys + dy, 0, arr.shape[0] - 1)
        for dx in (-1, 0, 1):
            xx = np.clip(xs + dx, 0, arr.shape[1] - 1)
            arr[yy, xx] = np.array([0, 255, 255], dtype=np.uint8)
    arr[max(0, boundary_y - 1) : min(arr.shape[0], boundary_y + 1), :, :] = (
        0.35 * arr[max(0, boundary_y - 1) : min(arr.shape[0], boundary_y + 1), :, :]
        + 0.65 * np.array([255, 0, 0], dtype=np.uint8)
    ).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def add_label(img: Image.Image, text: str) -> Image.Image:
    header = 48
    canvas = Image.new("RGB", (img.width, img.height + header), "white")
    canvas.paste(img, (0, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), text, fill="black")
    return canvas


def save_strategy(
    outdir: Path,
    name: str,
    camera_depth: np.ndarray,
    rgb: Image.Image,
    points: np.ndarray,
    boundary_y: int,
) -> dict:
    strat_dir = outdir / name
    strat_dir.mkdir(parents=True, exist_ok=True)
    prompt_depth = np.zeros_like(camera_depth, dtype=np.float32)
    prompt_depth[points] = camera_depth[points]
    np.save(strat_dir / "prompt_depth.npy", prompt_depth)
    np.save(strat_dir / "prompt_point_mask.npy", points.astype(np.uint8))
    Image.fromarray(points.astype(np.uint8) * 255, mode="L").save(strat_dir / "prompt_point_mask.png")

    depth_vis = colorize_depth(camera_depth)
    rgb_overlay = overlay_points(rgb, points, boundary_y)
    depth_overlay = overlay_points(depth_vis, points, boundary_y)
    rgb_overlay.save(strat_dir / "prompt_points_on_rgb.png")
    depth_overlay.save(strat_dir / "prompt_points_on_depth.png")

    ys, xs = np.nonzero(points)
    above = points[:boundary_y].sum()
    below = points[boundary_y:].sum()
    near32 = points[max(0, boundary_y - 32) : min(points.shape[0], boundary_y + 32)].sum()
    summary = {
        "strategy": name,
        "total_points": int(points.sum()),
        "all_points_on_valid_depth": bool(np.all(valid_mask(camera_depth)[points])),
        "boundary_y_local": int(boundary_y),
        "points_y_lt_boundary": int(above),
        "points_y_ge_boundary": int(below),
        "points_within_32px_of_boundary": int(near32),
        "y_min": int(ys.min()) if ys.size else None,
        "y_max": int(ys.max()) if ys.size else None,
        "x_min": int(xs.min()) if xs.size else None,
        "x_max": int(xs.max()) if xs.size else None,
    }
    (strat_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def make_contact_sheet(outdir: Path, summaries: list[dict]) -> None:
    panels = []
    for summary in summaries:
        name = summary["strategy"]
        img = Image.open(outdir / name / "prompt_points_on_depth.png").convert("RGB")
        text = (
            f"{name} | n={summary['total_points']} "
            f"above={summary['points_y_lt_boundary']} below={summary['points_y_ge_boundary']} "
            f"near32={summary['points_within_32px_of_boundary']}"
        )
        panels.append(add_label(img, text))

    cols = 2
    gap = 14
    rows = (len(panels) + cols - 1) // cols
    w = max(p.width for p in panels)
    h = max(p.height for p in panels)
    canvas = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap), "white")
    for i, panel in enumerate(panels):
        x = (i % cols) * (w + gap)
        y = (i // cols) * (h + gap)
        canvas.paste(panel, (x, y))
    canvas.save(outdir / "prompt_sampling_contact_sheet_depth.png")


def main() -> None:
    rng = np.random.default_rng(20260507)
    tile_dir = DEFAULT_TILE_DIR
    outdir = DEFAULT_OUTDIR
    outdir.mkdir(parents=True, exist_ok=True)

    camera_depth = np.load(tile_dir / "02_camera_depth_used.npy").astype(np.float32)
    rgb = Image.open(tile_dir / "tile_r01_c00_x0000_y0256_nano_completed_rgb.png").convert("RGB")
    if camera_depth.shape != (768, 1024):
        raise ValueError(f"Expected camera depth shape 768x1024, got {camera_depth.shape}")
    if rgb.size != (1024, 768):
        raise ValueError(f"Expected RGB size 1024x768, got {rgb.size}")

    valid = valid_mask(camera_depth)
    h, w = valid.shape
    yy = np.arange(h, dtype=np.float32)[:, None]
    boundary_y = 512

    upper = valid & (yy < boundary_y)
    lower = valid & (yy >= boundary_y)
    lower_far = valid & (yy >= boundary_y + 32)
    band64 = valid & (yy >= boundary_y - 32) & (yy < boundary_y + 32)
    exp_weights = np.broadcast_to(
        np.exp(-np.maximum(0.0, boundary_y - 1 - yy) / 64.0),
        valid.shape,
    )

    strategies: dict[str, np.ndarray] = {}

    strategies["baseline_random1500"] = choose_uniform(rng, valid, 1500)

    points = np.zeros_like(valid)
    part = choose_weighted(rng, upper, 750, exp_weights, points)
    points |= part
    points |= choose_uniform(rng, lower, 750, points)
    strategies["exp_overlap750_below750_tau64"] = points

    points = np.zeros_like(valid)
    xs = np.linspace(0, w - 1, 512, dtype=np.int32)
    y_line = boundary_y - 1
    line_mask = np.zeros_like(valid)
    line_mask[y_line, xs] = True
    line_mask &= valid
    if int(line_mask.sum()) != 512:
        raise ValueError(f"Boundary line strategy expected 512 valid points, got {int(line_mask.sum())}")
    points |= line_mask
    points |= choose_uniform(rng, lower, 1000, points)
    strategies["boundary_y511_512pts_below1000"] = points

    points = np.zeros_like(valid)
    points |= choose_uniform(rng, band64, 750, points)
    points |= choose_uniform(rng, lower_far, 750, points)
    strategies["boundary_band64_750_lowerfar750"] = points

    points = np.zeros_like(valid)
    bands = [
        (valid & (yy >= boundary_y - 16) & (yy < boundary_y), 450),
        (valid & (yy >= boundary_y - 64) & (yy < boundary_y - 16), 250),
        (valid & (yy >= boundary_y - 128) & (yy < boundary_y - 64), 150),
    ]
    for mask, n in bands:
        points |= choose_uniform(rng, mask, n, points)
    points |= choose_uniform(rng, lower, 650, points)
    strategies["multiband_upper850_below650"] = points

    summaries = []
    for name, points in strategies.items():
        if not np.all(valid[points]):
            raise AssertionError(f"{name} selected invalid pixels")
        summaries.append(save_strategy(outdir, name, camera_depth, rgb, points, boundary_y))

    make_contact_sheet(outdir, summaries)
    global_summary = {
        "tile_dir": str(tile_dir),
        "outdir": str(outdir),
        "source_camera_depth": str(tile_dir / "02_camera_depth_used.npy"),
        "source_rgb": str(tile_dir / "tile_r01_c00_x0000_y0256_nano_completed_rgb.png"),
        "valid_pixels_total": int(valid.sum()),
        "valid_pixels_y_lt_512": int(upper.sum()),
        "valid_pixels_y_ge_512": int(lower.sum()),
        "valid_pixels_y511": int(valid[boundary_y - 1].sum()),
        "valid_pixels_y512": int(valid[boundary_y].sum()),
        "strategies": summaries,
        "contact_sheet": str(outdir / "prompt_sampling_contact_sheet_depth.png"),
    }
    (outdir / "summary.json").write_text(json.dumps(global_summary, indent=2), encoding="utf-8")
    print(json.dumps(global_summary, indent=2))


if __name__ == "__main__":
    main()
