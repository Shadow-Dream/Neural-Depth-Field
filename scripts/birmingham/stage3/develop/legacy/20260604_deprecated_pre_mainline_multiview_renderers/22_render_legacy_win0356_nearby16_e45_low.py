#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from urllib import request

import numpy as np


ROOT = Path("/data/data_jyz/uav/generation_workspace")
PLAN_JSON = ROOT / "outputs/birmingham/stage3/develop/20260602_birmingham_land_tiles_1024_fourview_develop_only_v1/plan.json"
LEGACY_WIN0356_SUMMARY = ROOT / "outputs/birmingham/stage3/07_win0356_overlay_on_sensaturban_raw_v1/summary.json"
DEFAULT_OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260603_legacy_win0356_nearby16_e45_low_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render 16 RGB images around the legacy win0356 neighborhood: pick the 4 nearest current tiles, "
            "render 4 azimuths per tile at 45 degrees down from horizontal with a lower camera height."
        )
    )
    parser.add_argument("--plan-json", type=Path, default=PLAN_JSON)
    parser.add_argument("--legacy-summary", type=Path, default=LEGACY_WIN0356_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--render-service-url", default="http://127.0.0.1:18890/render")
    parser.add_argument("--image-width", type=int, default=1024)
    parser.add_argument("--image-height", type=int, default=768)
    parser.add_argument("--fov-deg", type=float, default=60.0)
    parser.add_argument("--pitch-deg", type=float, default=45.0, help="Degrees down from horizontal.")
    parser.add_argument("--horizontal-scale", type=float, default=0.90, help="Horizontal camera offset as a multiple of tile footprint max extent.")
    parser.add_argument("--znear", type=float, default=1.0)
    parser.add_argument("--zfar", type=float, default=10000.0)
    parser.add_argument("--point-size-px", type=float, default=1.0)
    parser.add_argument("--azimuths-deg", type=float, nargs="+", default=[0.0, 90.0, 180.0, 270.0])
    parser.add_argument("--tile-count", type=int, default=4)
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


def intersects(tile_xyxy: list[float], legacy_bbox: list[float]) -> bool:
    x0, y0, x1, y1 = tile_xyxy
    lx0, ly0, lx1, ly1 = legacy_bbox
    return not (x1 < lx0 or x0 > lx1 or y1 < ly0 or y0 > ly1)


def select_nearest_tiles(plan: dict, legacy_bbox: list[float], tile_count: int) -> list[dict]:
    legacy_center_x = 0.5 * (legacy_bbox[0] + legacy_bbox[1])
    legacy_center_y = 0.5 * (legacy_bbox[2] + legacy_bbox[3])
    rows = []
    for tile in plan["tiles"]:
        bbox_min = tile["world_bbox_xyz_min"]
        bbox_max = tile["world_bbox_xyz_max"]
        tile_xyxy = [float(bbox_min[0]), float(bbox_min[1]), float(bbox_max[0]), float(bbox_max[1])]
        if not intersects(tile_xyxy, legacy_bbox):
            continue
        tx, ty, _ = tile["target_xyz"]
        distance_xy = math.hypot(float(tx) - legacy_center_x, float(ty) - legacy_center_y)
        rows.append((distance_xy, tile))
    rows.sort(key=lambda item: (item[0], item[1]["tile_tag"]))
    if len(rows) < tile_count:
        raise RuntimeError(f"Only found {len(rows)} intersecting tiles, need {tile_count}")
    return [tile for _, tile in rows[:tile_count]]


def make_eye_target(tile: dict, azimuth_deg: float, pitch_deg: float, horizontal_scale: float) -> tuple[list[float], list[float], dict]:
    bbox_min = np.asarray(tile["world_bbox_xyz_min"], dtype=np.float64)
    bbox_max = np.asarray(tile["world_bbox_xyz_max"], dtype=np.float64)
    target = np.asarray(tile["target_xyz"], dtype=np.float64)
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


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rgb_dir = args.outdir / "rgb"
    meta_dir = args.outdir / "render_meta"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    plan = load_json(args.plan_json)
    legacy = load_json(args.legacy_summary)
    legacy_bbox = [float(v) for v in legacy["bbox_xy"]]
    selected_tiles = select_nearest_tiles(plan, legacy_bbox, int(args.tile_count))

    rows = []
    started_all = time.perf_counter()
    for tile in selected_tiles:
        for azimuth_deg in args.azimuths_deg:
            eye_xyz, target_xyz, aux = make_eye_target(
                tile=tile,
                azimuth_deg=float(azimuth_deg),
                pitch_deg=float(args.pitch_deg),
                horizontal_scale=float(args.horizontal_scale),
            )
            view_tag = f"az{int(round(float(azimuth_deg))) % 360:03d}"
            tag = f"{tile['tile_tag']}_{view_tag}_e{int(round(float(args.pitch_deg))):02d}_low"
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
            meta = {
                "tile_tag": tile["tile_tag"],
                "view_tag": view_tag,
                "pitch_deg_down_from_horizontal": float(args.pitch_deg),
                "horizontal_scale": float(args.horizontal_scale),
                "legacy_bbox_xyxy": legacy_bbox,
                "tile_target_xyz": tile["target_xyz"],
                "tile_bbox_xyz_min": tile["world_bbox_xyz_min"],
                "tile_bbox_xyz_max": tile["world_bbox_xyz_max"],
                "camera_aux": aux,
                "render_result": result,
                "render_http_elapsed_ms_client": elapsed_ms,
                "rgb_path": str(dst_rgb),
            }
            (meta_dir / f"{tag}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            rows.append(meta)

    render_totals = [row["render_result"]["timing_ms"]["render_total"] for row in rows]
    request_totals = [row["render_result"]["timing_ms"]["request_total"] for row in rows]
    summary = {
        "role": "legacy_win0356_nearby16_e45_low",
        "develop_only": True,
        "do_not_use_as_default": True,
        "camera_semantics": "45deg_down_from_horizontal_lower_height",
        "legacy_reference": {
            "summary": str(args.legacy_summary),
            "bbox_xyxy": legacy_bbox,
        },
        "inputs": {
            "plan_json": str(args.plan_json),
            "render_service_url": args.render_service_url,
        },
        "settings": {
            "tile_count": int(args.tile_count),
            "azimuths_deg": [float(v) for v in args.azimuths_deg],
            "pitch_deg_down_from_horizontal": float(args.pitch_deg),
            "horizontal_scale": float(args.horizontal_scale),
            "fov_deg": float(args.fov_deg),
            "image_width": int(args.image_width),
            "image_height": int(args.image_height),
            "znear": float(args.znear),
            "zfar": float(args.zfar),
            "point_size_px": float(args.point_size_px),
        },
        "counts": {
            "selected_tile_count": len(selected_tiles),
            "render_count": len(rows),
        },
        "selected_tile_tags": [tile["tile_tag"] for tile in selected_tiles],
        "timing_ms": {
            "render_total_avg": float(sum(render_totals) / max(1, len(render_totals))),
            "request_total_avg": float(sum(request_totals) / max(1, len(request_totals))),
            "wall_time_total": (time.perf_counter() - started_all) * 1000.0,
        },
        "outputs": {
            "rgb_dir": str(rgb_dir),
            "meta_dir": str(meta_dir),
        },
        "rows": rows,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
