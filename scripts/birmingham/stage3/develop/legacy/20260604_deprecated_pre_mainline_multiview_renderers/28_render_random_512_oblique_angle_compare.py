#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path
from urllib import request

import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
HEIGHT_PATH = ROOT / "outputs/birmingham/stage3/develop/CURRENT_FULL_GENERATED_HEIGHT.npy"
WATER_MASK_PATH = ROOT / "outputs/birmingham/stage3/02_water_prefilled_depth_stage2_completed_v1/mask/water_prefill_mask.png"
STAGE1_SUMMARY = ROOT / "outputs/birmingham/stage1/02_native_boundary_pad1q_v1/summary.json"
DEFAULT_OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260603_random512_oblique_angle_compare_develop_only_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Develop-only comparison render set: sample 4 random 512x512 land tiles, keep the same tiles and azimuths, "
            "and render each one at 75/60/45 degrees down from horizontal for angle review."
        )
    )
    parser.add_argument("--height", type=Path, default=HEIGHT_PATH)
    parser.add_argument("--water-mask", type=Path, default=WATER_MASK_PATH)
    parser.add_argument("--stage1-summary", type=Path, default=STAGE1_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--render-service-url", default="http://127.0.0.1:18890/render")
    parser.add_argument("--tile-size-px", type=int, default=512)
    parser.add_argument("--sample-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260603)
    parser.add_argument("--min-land-fraction", type=float, default=0.70)
    parser.add_argument("--angles-deg", type=float, nargs="+", default=[75.0, 60.0, 45.0], help="Degrees down from horizontal.")
    parser.add_argument("--horizontal-scale", type=float, default=0.90)
    parser.add_argument("--image-width", type=int, default=1024)
    parser.add_argument("--image-height", type=int, default=768)
    parser.add_argument("--fov-deg", type=float, default=60.0)
    parser.add_argument("--znear", type=float, default=1.0)
    parser.add_argument("--zfar", type=float, default=10000.0)
    parser.add_argument("--point-size-px", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def post_json(url: str, payload: dict, timeout: float) -> dict:
    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def iter_tiles(height_shape: tuple[int, int], tile_size_px: int):
    height, width = height_shape
    tile_index = 0
    for y0 in range(0, height, tile_size_px):
        y1 = min(height, y0 + tile_size_px)
        for x0 in range(0, width, tile_size_px):
            x1 = min(width, x0 + tile_size_px)
            row = y0 // tile_size_px
            col = x0 // tile_size_px
            yield tile_index, row, col, x0, y0, x1, y1
            tile_index += 1


def pixel_bbox_to_world_bbox(
    *,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    pixel_size_m: float,
    global_left: float,
    global_top: float,
    off_x: float,
    off_y: float,
    z_min: float,
    z_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.array([x0, x1 - 1], dtype=np.float64)
    ys = np.array([y0, y1 - 1], dtype=np.float64)
    world_x = global_left + ((xs - off_x) + 0.5) * pixel_size_m
    world_y = global_top - ((ys - off_y) + 0.5) * pixel_size_m
    bbox_min = np.array([world_x.min(), world_y.min(), z_min], dtype=np.float64)
    bbox_max = np.array([world_x.max(), world_y.max(), z_max], dtype=np.float64)
    return bbox_min, bbox_max


def make_eye_target(
    *,
    target: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    azimuth_deg: float,
    pitch_deg: float,
    horizontal_scale: float,
) -> tuple[list[float], list[float], dict]:
    extents = np.maximum(bbox_max - bbox_min, 1.0e-6)
    footprint_extent = max(float(extents[0]), float(extents[1]))
    horizontal_offset = footprint_extent * float(horizontal_scale)
    pitch_rad = math.radians(float(pitch_deg))
    vertical_offset = horizontal_offset * math.tan(pitch_rad)
    azimuth_rad = math.radians(float(azimuth_deg))
    eye = np.array(
        [
            target[0] + horizontal_offset * math.cos(azimuth_rad),
            target[1] + horizontal_offset * math.sin(azimuth_rad),
            target[2] + vertical_offset,
        ],
        dtype=np.float64,
    )
    aux = {
        "tile_footprint_extent_m": footprint_extent,
        "horizontal_offset_m": float(horizontal_offset),
        "vertical_offset_m": float(vertical_offset),
        "camera_distance_m": float(np.linalg.norm(eye - target)),
    }
    return eye.tolist(), target.tolist(), aux


def choose_tiles(args: argparse.Namespace) -> list[dict]:
    height = np.load(args.height, mmap_mode="r")
    water_mask = np.asarray(Image.open(args.water_mask).convert("L"), dtype=np.uint8) > 0
    if water_mask.shape != height.shape:
        raise ValueError(f"Mask/height shape mismatch: {water_mask.shape} vs {height.shape}")
    stage1 = load_json(args.stage1_summary)
    settings = stage1["settings"]
    pixel_size_m = float(settings["pixel_size_m"])
    global_left, global_top = [float(v) for v in settings["global_top_left_xy"]]
    off_x, off_y = [float(v) for v in settings["original_canvas_offset_xy"]]

    valid = np.isfinite(height) & (height > 1.0e-6)
    land = valid & (~water_mask)
    candidates: list[dict] = []
    for tile_index, row, col, x0, y0, x1, y1 in iter_tiles(height.shape, int(args.tile_size_px)):
        tile_land = land[y0:y1, x0:x1]
        land_pixels = int(tile_land.sum())
        tile_pixels = int((y1 - y0) * (x1 - x0))
        if land_pixels <= 0:
            continue
        land_fraction = land_pixels / max(1, tile_pixels)
        if land_fraction < float(args.min_land_fraction):
            continue
        tile_height = np.asarray(height[y0:y1, x0:x1], dtype=np.float32)
        z_values = tile_height[tile_land]
        z_min = float(z_values.min())
        z_max = float(z_values.max())
        bbox_min, bbox_max = pixel_bbox_to_world_bbox(
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
            pixel_size_m=pixel_size_m,
            global_left=global_left,
            global_top=global_top,
            off_x=off_x,
            off_y=off_y,
            z_min=z_min,
            z_max=z_max,
        )
        target = (bbox_min + bbox_max) * 0.5
        candidates.append(
            {
                "tile_index": tile_index,
                "tile_tag": f"r{row:02d}_c{col:02d}",
                "row": row,
                "col": col,
                "pixel_xyxy": [x0, y0, x1, y1],
                "world_bbox_xyz_min": bbox_min.tolist(),
                "world_bbox_xyz_max": bbox_max.tolist(),
                "target_xyz": target.tolist(),
                "land_fraction": float(land_fraction),
                "land_pixels": land_pixels,
                "tile_pixels": tile_pixels,
                "land_z_min_m": z_min,
                "land_z_max_m": z_max,
            }
        )
    if len(candidates) < int(args.sample_count):
        raise RuntimeError(f"Only found {len(candidates)} candidates, need {args.sample_count}")
    rng = random.Random(int(args.seed))
    selected = rng.sample(candidates, int(args.sample_count))
    for item in selected:
        item["azimuth_deg"] = rng.uniform(0.0, 360.0)
    selected.sort(key=lambda item: item["tile_tag"])
    return selected


def add_label(image: Image.Image, text: str) -> Image.Image:
    out = image.convert("RGB")
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, out.width, 34), fill=(0, 0, 0))
    draw.text((10, 9), text, fill=(255, 255, 255))
    return out


def build_contact_sheet(image_paths: list[Path], labels: list[str], rows: int, cols: int, outpath: Path) -> None:
    if len(image_paths) != len(labels):
        raise ValueError("image_paths/labels length mismatch")
    tiles: list[Image.Image] = []
    for image_path, label in zip(image_paths, labels):
        image = Image.open(image_path).convert("RGB")
        tiles.append(add_label(image, label))
    if not tiles:
        raise RuntimeError("No tiles to compose")
    w, h = tiles[0].size
    sheet = Image.new("RGB", (cols * w, rows * h), (16, 16, 16))
    for idx, tile in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        sheet.paste(tile, (c * w, r * h))
    outpath.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(outpath)


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rgb_dir = args.outdir / "rgb"
    meta_dir = args.outdir / "render_meta"
    review_dir = args.outdir / "review"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(parents=True, exist_ok=True)

    selected_tiles = choose_tiles(args)
    rows: list[dict] = []
    started_all = time.perf_counter()

    for tile in selected_tiles:
        bbox_min = np.asarray(tile["world_bbox_xyz_min"], dtype=np.float64)
        bbox_max = np.asarray(tile["world_bbox_xyz_max"], dtype=np.float64)
        target = np.asarray(tile["target_xyz"], dtype=np.float64)
        for pitch_deg in args.angles_deg:
            eye_xyz, target_xyz, aux = make_eye_target(
                target=target,
                bbox_min=bbox_min,
                bbox_max=bbox_max,
                azimuth_deg=float(tile["azimuth_deg"]),
                pitch_deg=float(pitch_deg),
                horizontal_scale=float(args.horizontal_scale),
            )
            tag = f"{tile['tile_tag']}_az{int(round(tile['azimuth_deg']))%360:03d}_e{int(round(float(pitch_deg))):02d}_t512"
            payload = {
                "eye_xyz": eye_xyz,
                "target_xyz": target_xyz,
                "up_xyz": [0.0, 0.0, 1.0],
                "image_width": int(args.image_width),
                "image_height": int(args.image_height),
                "fov_deg": float(args.fov_deg),
                "znear": float(args.znear),
                "zfar": float(args.zfar),
                "point_size_px": float(args.point_size_px),
                "background_rgb": [0, 0, 0],
                "tag": tag,
            }
            t0 = time.perf_counter()
            response = post_json(args.render_service_url, payload, float(args.timeout))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if not response.get("ok"):
                raise RuntimeError(f"Render failed for {tag}: {response}")
            result = response["result"]
            src_rgb = Path(result["outputs"]["rgb_png"])
            dst_rgb = rgb_dir / f"{tag}.png"
            shutil.copy2(src_rgb, dst_rgb)
            row = {
                "tile_tag": tile["tile_tag"],
                "tile_index": tile["tile_index"],
                "pixel_xyxy": tile["pixel_xyxy"],
                "land_fraction": tile["land_fraction"],
                "azimuth_deg": float(tile["azimuth_deg"]),
                "pitch_deg_down_from_horizontal": float(pitch_deg),
                "camera_aux": aux,
                "render_result": result,
                "render_http_elapsed_ms_client": elapsed_ms,
                "rgb_path": str(dst_rgb),
            }
            (meta_dir / f"{tag}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
            rows.append(row)

    by_angle: dict[float, list[dict]] = {}
    for row in rows:
        by_angle.setdefault(float(row["pitch_deg_down_from_horizontal"]), []).append(row)
    for angle, angle_rows in by_angle.items():
        angle_rows.sort(key=lambda item: item["tile_tag"])
        build_contact_sheet(
            image_paths=[Path(item["rgb_path"]) for item in angle_rows],
            labels=[f"{item['tile_tag']} az{int(round(item['azimuth_deg']))%360:03d} e{int(angle):02d}" for item in angle_rows],
            rows=2,
            cols=2,
            outpath=review_dir / f"angle_{int(angle):02d}_contact_sheet.png",
        )

    combined_rows: list[dict] = []
    image_paths: list[Path] = []
    labels: list[str] = []
    for tile in sorted(selected_tiles, key=lambda item: item["tile_tag"]):
        tile_rows = sorted(
            [row for row in rows if row["tile_tag"] == tile["tile_tag"]],
            key=lambda item: -item["pitch_deg_down_from_horizontal"],
        )
        combined_rows.extend(tile_rows)
        image_paths.extend([Path(item["rgb_path"]) for item in tile_rows])
        labels.extend([f"{item['tile_tag']} e{int(item['pitch_deg_down_from_horizontal']):02d}" for item in tile_rows])
    build_contact_sheet(
        image_paths=image_paths,
        labels=labels,
        rows=len(selected_tiles),
        cols=len(args.angles_deg),
        outpath=review_dir / "combined_angle_comparison_contact_sheet.png",
    )

    render_totals = [row["render_result"]["timing_ms"]["render_total"] for row in rows]
    request_totals = [row["render_result"]["timing_ms"]["request_total"] for row in rows]
    summary = {
        "role": "random512_oblique_angle_compare",
        "develop_only": True,
        "do_not_use_as_default": True,
        "camera_semantics": "degrees_down_from_horizontal",
        "inputs": {
            "height": str(args.height),
            "water_mask": str(args.water_mask),
            "stage1_summary": str(args.stage1_summary),
            "render_service_url": args.render_service_url,
        },
        "settings": {
            "tile_size_px": int(args.tile_size_px),
            "sample_count": int(args.sample_count),
            "seed": int(args.seed),
            "min_land_fraction": float(args.min_land_fraction),
            "angles_deg_down_from_horizontal": [float(v) for v in args.angles_deg],
            "horizontal_scale": float(args.horizontal_scale),
            "image_width": int(args.image_width),
            "image_height": int(args.image_height),
            "fov_deg": float(args.fov_deg),
            "znear": float(args.znear),
            "zfar": float(args.zfar),
            "point_size_px": float(args.point_size_px),
        },
        "counts": {
            "selected_tile_count": len(selected_tiles),
            "render_count": len(rows),
        },
        "timing_ms": {
            "render_total_avg": float(sum(render_totals) / max(1, len(render_totals))),
            "request_total_avg": float(sum(request_totals) / max(1, len(request_totals))),
            "wall_time_total": (time.perf_counter() - started_all) * 1000.0,
        },
        "selected_tiles": selected_tiles,
        "outputs": {
            "rgb_dir": str(rgb_dir),
            "meta_dir": str(meta_dir),
            "review_dir": str(review_dir),
            "angle_contact_sheets": {
                f"angle_{int(angle):02d}": str(review_dir / f"angle_{int(angle):02d}_contact_sheet.png")
                for angle in by_angle
            },
            "combined_contact_sheet": str(review_dir / "combined_angle_comparison_contact_sheet.png"),
        },
        "rows": rows,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
