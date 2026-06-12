#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage as ndi

import sys


sys.path.append(str(Path(__file__).resolve().parents[1]))
from water_material_v8 import WaterMaterialV8, material_metadata  # noqa: E402


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav")
WORKSPACE = ROOT / "generation_workspace"
DEFAULT_WATER_RGB = (0x7D, 0x8E, 0x88)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild native water prefill from the manually selected scaled river mask, "
            "without reusing stale connected-component IDs."
        )
    )
    parser.add_argument("--city", default="birmingham")
    parser.add_argument(
        "--manual-scaled-river-mask",
        help="Reviewed manual river keep mask on the scaled Stage 1 canvas.",
    )
    parser.add_argument(
        "--scaled-canvas-summary",
        help="Summary JSON for the scaled Stage 1 canvas that the manual mask was reviewed against.",
    )
    parser.add_argument(
        "--boundary-summary",
        help="Native integer boundary summary JSON. Defaults to outputs/<city>/stage1/02_native_boundary_pad1q_v1/summary.json.",
    )
    parser.add_argument(
        "--outdir",
        help="Output directory. Defaults to outputs/<city>/stage1/03_water_height_aligned_manual_river_v1.",
    )
    parser.add_argument("--water-rgb", nargs=3, type=int, default=list(DEFAULT_WATER_RGB))
    parser.add_argument("--manual-water-height-m", type=float, default=3.1)
    parser.add_argument(
        "--water-material",
        choices=["flat", "v8-midband-minimal"],
        default="v8-midband-minimal",
        help="Fixed water RGB/height material. Use flat to reproduce the older constant fill.",
    )
    parser.add_argument(
        "--water-material-asset-dir",
        default=None,
        help="Optional asset dir for v8-midband-minimal water_height.png and water_normal.png.",
    )
    parser.add_argument("--water-material-chunk-rows", type=int, default=256)
    parser.add_argument("--water-material-chunk-cols", type=int, default=2048)
    parser.add_argument("--water-material-halo-px", type=int, default=256)
    parser.add_argument("--sea-height-residual-amp-m", type=float, default=0.035)
    parser.add_argument("--river-height-residual-amp-m", type=float, default=0.065)
    parser.add_argument("--height-residual-edge-fade-px", type=float, default=16.0)
    parser.add_argument("--river-erosion-radius-px", type=int, default=16)
    parser.add_argument("--river-feather-width-px", type=float, default=24.0)
    parser.add_argument("--preview-max-side", type=int, default=2400)
    parser.add_argument("--skip-previews", action="store_true", help="Write core RGB/mask/alpha outputs and summary only.")
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=256,
        help="Rows per chunk for conservative scaled-mask-to-native rasterization.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def default_stage1(city: str) -> Path:
    return WORKSPACE / "outputs" / city / "stage1"


def default_outdir(city: str) -> Path:
    return default_stage1(city) / "03_water_height_aligned_manual_river_v1"


def default_manual_river_source(city: str) -> Path:
    return WORKSPACE / "inputs" / city / "manual_river_review_source"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).copy()


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def read_height(path: Path) -> np.ndarray:
    data = tifffile.imread(path)
    if data.ndim == 3:
        data = data[..., 0]
    return data.astype(np.float32, copy=False)


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(path)


def save_height(path: Path, height: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, height.astype(np.float32))


def save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def save_alpha(path: Path, alpha: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8), mode="L").save(path)


def save_preview_rgb(path: Path, rgb: np.ndarray, max_side: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    resize_to_max_side(Image.fromarray(rgb.astype(np.uint8), mode="RGB"), max_side).save(path)


def resize_to_max_side(image: Image.Image, max_side: int, resample: int = Image.Resampling.LANCZOS) -> Image.Image:
    scale = min(float(max_side) / max(image.width, image.height), 1.0)
    if scale >= 1.0:
        return image.copy()
    size = (max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale))))
    return image.resize(size, resample)


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.45) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    out[mask] = out[mask] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def disk_structure(radius: int) -> np.ndarray:
    radius = int(radius)
    if radius <= 0:
        return np.ones((1, 1), dtype=bool)
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (xx * xx + yy * yy) <= radius * radius


def overlay_alpha(rgb: np.ndarray, alpha_map: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    color_arr = np.array(color, dtype=np.float32)
    alpha = np.clip(alpha_map[..., None].astype(np.float32), 0.0, 1.0)
    out = out * (1.0 - alpha) + color_arr * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def blend_water(rgb: np.ndarray, alpha: np.ndarray, water_rgb: tuple[int, int, int]) -> np.ndarray:
    water = np.array(water_rgb, dtype=np.float32)
    a = np.clip(alpha[..., None].astype(np.float32), 0.0, 1.0)
    out = rgb.astype(np.float32) * (1.0 - a) + water * a
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_water_material(
    *,
    rgb: np.ndarray,
    height: np.ndarray,
    boundary_mask: np.ndarray,
    river_core: np.ndarray,
    water_rgb: tuple[int, int, int],
    manual_water_height_m: float,
    material_name: str,
    asset_dir: Path | None,
    chunk_rows: int,
    chunk_cols: int,
    halo_px: int,
    sea_height_residual_amp_m: float,
    river_height_residual_amp_m: float,
    height_residual_edge_fade_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    water_core = boundary_mask | river_core
    out_rgb = rgb.copy()
    out_height = height.copy()
    residual = np.zeros(height.shape, dtype=np.float32)

    if material_name == "flat":
        out_rgb[water_core] = np.array(water_rgb, dtype=np.uint8)
        out_height[water_core] = float(manual_water_height_m)
        metadata = {
            "name": "flat",
            "water_rgb": [int(v) for v in water_rgb],
            "manual_water_height_m": float(manual_water_height_m),
        }
        return out_rgb, out_height, residual, metadata

    material = WaterMaterialV8(
        *( () if asset_dir is None else (asset_dir,) ),
        water_base_height_m=float(manual_water_height_m),
        sea_height_residual_amp_m=float(sea_height_residual_amp_m),
        river_height_residual_amp_m=float(river_height_residual_amp_m),
        height_residual_edge_fade_px=float(height_residual_edge_fade_px),
    )
    h, w = boundary_mask.shape
    chunk_rows = max(1, int(chunk_rows))
    chunk_cols = max(1, int(chunk_cols))
    halo_px = max(0, int(halo_px))
    tile_count = 0
    for y0 in range(0, h, chunk_rows):
        y1 = min(h, y0 + chunk_rows)
        for x0 in range(0, w, chunk_cols):
            x1 = min(w, x0 + chunk_cols)
            core_water_tile = water_core[y0:y1, x0:x1]
            if not np.any(core_water_tile):
                continue
            ys, xs = np.nonzero(core_water_tile)
            cy0 = y0 + int(ys.min())
            cy1 = y0 + int(ys.max()) + 1
            cx0 = x0 + int(xs.min())
            cx1 = x0 + int(xs.max()) + 1

            core_boundary = boundary_mask[cy0:cy1, cx0:cx1]
            core_river = river_core[cy0:cy1, cx0:cx1]
            core_water = core_boundary | core_river

            hy0 = max(0, cy0 - halo_px)
            hy1 = min(h, cy1 + halo_px)
            hx0 = max(0, cx0 - halo_px)
            hx1 = min(w, cx1 + halo_px)
            boundary_tile = boundary_mask[hy0:hy1, hx0:hx1]
            river_tile = river_core[hy0:hy1, hx0:hx1]
            yy, xx = np.mgrid[hy0:hy1, hx0:hx1].astype(np.float32)
            water_tile_rgb, water_tile_height, water_tile_residual = material.make_tile(
                xx,
                yy,
                boundary_tile,
                river_tile,
            )
            sy0 = cy0 - hy0
            sy1 = sy0 + (cy1 - cy0)
            sx0 = cx0 - hx0
            sx1 = sx0 + (cx1 - cx0)

            out_rgb_core = out_rgb[cy0:cy1, cx0:cx1]
            out_height_core = out_height[cy0:cy1, cx0:cx1]
            residual_core = residual[cy0:cy1, cx0:cx1]
            tile_rgb_core = water_tile_rgb[sy0:sy1, sx0:sx1]
            tile_height_core = water_tile_height[sy0:sy1, sx0:sx1]
            tile_residual_core = water_tile_residual[sy0:sy1, sx0:sx1]
            out_rgb_core[core_water] = tile_rgb_core[core_water]
            out_height_core[core_water] = tile_height_core[core_water]
            residual_core[core_water] = tile_residual_core[core_water]
            out_rgb[cy0:cy1, cx0:cx1] = out_rgb_core
            out_height[cy0:cy1, cx0:cx1] = out_height_core
            residual[cy0:cy1, cx0:cx1] = residual_core
            tile_count += 1

    metadata = material_metadata()
    metadata["base_height_m"] = float(manual_water_height_m)
    metadata["runtime_asset_dir"] = str(material.asset_dir)
    metadata["chunk_rows"] = int(chunk_rows)
    metadata["chunk_cols"] = int(chunk_cols)
    metadata["halo_px"] = int(halo_px)
    metadata["generated_tile_count"] = int(tile_count)
    metadata["height_residual_stats_m"] = {
        "min": float(np.nanmin(residual[water_core])) if np.any(water_core) else 0.0,
        "max": float(np.nanmax(residual[water_core])) if np.any(water_core) else 0.0,
        "mean": float(np.nanmean(residual[water_core])) if np.any(water_core) else 0.0,
        "std": float(np.nanstd(residual[water_core])) if np.any(water_core) else 0.0,
    }
    return out_rgb, out_height, residual, metadata


def compose_padded_height(boundary_summary: dict, threshold: float) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    native_w, native_h = [int(v) for v in boundary_summary["settings"]["native_size_wh"]]
    padded_w, padded_h = [int(v) for v in boundary_summary["settings"]["padded_size_wh"]]
    pad_x, pad_y = [int(v) for v in boundary_summary["settings"]["original_canvas_offset_xy"]]
    native_height = np.full((native_h, native_w), np.nan, dtype=np.float32)
    native_valid = np.zeros((native_h, native_w), dtype=bool)
    records = []
    for block in boundary_summary["blocks"]:
        x0, y0, x1, y1 = [int(v) for v in block["box_xyxy"]]
        height_data = read_height(Path(block["height_tif"]))
        if height_data.shape != (y1 - y0, x1 - x0):
            raise ValueError(
                f"height shape mismatch for {block['map_name']}: {height_data.shape} vs {(y1 - y0, x1 - x0)}"
            )
        block_valid = np.isfinite(height_data) & (height_data >= float(threshold))
        region_valid = native_valid[y0:y1, x0:x1]
        write = block_valid & (~region_valid)
        height_region = native_height[y0:y1, x0:x1]
        height_region[write] = height_data[write]
        native_height[y0:y1, x0:x1] = height_region
        native_valid[y0:y1, x0:x1] = region_valid | block_valid
        records.append(
            {
                "block_id": int(block["block_id"]),
                "map_name": block["map_name"],
                "box_xyxy": [int(v) for v in block["box_xyxy"]],
                "height_tif": block["height_tif"],
                "height_valid_pixels": int(block_valid.sum()),
                "height_invalid_pixels": int(block_valid.size - block_valid.sum()),
                "height_write_pixels": int(write.sum()),
            }
        )

    padded_height = np.full((padded_h, padded_w), np.nan, dtype=np.float32)
    padded_valid = np.zeros((padded_h, padded_w), dtype=bool)
    padded_height[pad_y : pad_y + native_h, pad_x : pad_x + native_w] = native_height
    padded_valid[pad_y : pad_y + native_h, pad_x : pad_x + native_w] = native_valid
    return padded_height, padded_valid, records


def interval_indices(start: np.ndarray, end: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eps = 1.0e-9
    inside = (start >= -eps) & (end <= float(limit) + eps) & (end > start)
    first = np.floor(np.maximum(start, 0.0) + eps).astype(np.int32)
    last = np.ceil(np.minimum(end, float(limit)) - eps).astype(np.int32)
    first = np.clip(first, 0, limit)
    last = np.clip(last, 0, limit)
    inside &= last > first
    return first, last, inside


def conservative_project_scaled_mask_to_native(
    source_mask: np.ndarray,
    *,
    source_world_bounds_xy: tuple[float, float, float, float],
    target_global_top_left_xy: tuple[float, float],
    target_pixel_size_m: float,
    target_size_wh: tuple[int, int],
    chunk_rows: int,
) -> np.ndarray:
    src_h, src_w = source_mask.shape
    dst_w, dst_h = target_size_wh
    src_x0, src_y0, src_x1, src_y1 = source_world_bounds_xy
    src_world_w = float(src_x1 - src_x0)
    src_world_h = float(src_y1 - src_y0)
    if src_world_w <= 0 or src_world_h <= 0:
        raise ValueError(f"invalid source world bounds: {source_world_bounds_xy}")

    dst_left, dst_top = target_global_top_left_xy
    pixel = float(target_pixel_size_m)

    dst_cols = np.arange(dst_w, dtype=np.float64)
    x0 = float(dst_left) + dst_cols * pixel
    x1 = x0 + pixel
    src_c0 = (x0 - src_x0) / src_world_w * float(src_w)
    src_c1 = (x1 - src_x0) / src_world_w * float(src_w)
    col0, col1, col_inside = interval_indices(src_c0, src_c1, src_w)

    integral = np.zeros((src_h + 1, src_w + 1), dtype=np.int32)
    integral[1:, 1:] = source_mask.astype(np.int32).cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32)

    out = np.zeros((dst_h, dst_w), dtype=bool)
    chunk_rows = max(1, int(chunk_rows))
    for chunk_y0 in range(0, dst_h, chunk_rows):
        chunk_y1 = min(dst_h, chunk_y0 + chunk_rows)
        rows = np.arange(chunk_y0, chunk_y1, dtype=np.float64)
        y_top = float(dst_top) - rows * pixel
        y_bottom = y_top - pixel
        src_r0 = (src_y1 - y_top) / src_world_h * float(src_h)
        src_r1 = (src_y1 - y_bottom) / src_world_h * float(src_h)
        row0, row1, row_inside = interval_indices(src_r0, src_r1, src_h)

        for local_row, valid_row in enumerate(row_inside):
            if not valid_row:
                continue
            r0 = int(row0[local_row])
            r1 = int(row1[local_row])
            sums = integral[r1, col1] - integral[r0, col1] - integral[r1, col0] + integral[r0, col0]
            areas = (r1 - r0) * (col1 - col0)
            out[chunk_y0 + local_row] = col_inside & (sums == areas)
    return out


def build_river_alpha(
    alpha_core: np.ndarray,
    river_mask: np.ndarray,
    feather_width_px: float,
) -> np.ndarray:
    alpha = np.zeros(river_mask.shape, dtype=np.float32)
    alpha[alpha_core] = 1.0
    if feather_width_px <= 0 or not np.any(alpha_core):
        alpha[~river_mask] = 0.0
        return alpha

    valid_feather_region = river_mask & ~alpha_core
    if np.any(valid_feather_region):
        distance_to_core = ndi.distance_transform_edt(~alpha_core)
        feather = valid_feather_region & (distance_to_core <= float(feather_width_px))
        alpha[feather] = np.maximum(
            alpha[feather],
            np.clip(1.0 - distance_to_core[feather] / float(feather_width_px), 0.0, 1.0),
        )
    alpha[alpha_core] = 1.0
    alpha[~river_mask] = 0.0
    return alpha


def main() -> int:
    args = parse_args()
    city = str(args.city).strip()
    stage1 = default_stage1(city)
    manual_source = default_manual_river_source(city)
    if args.manual_scaled_river_mask:
        scaled_mask_path = Path(args.manual_scaled_river_mask).resolve()
    else:
        scaled_mask_path = (manual_source / "river_step_4_manual_gt" / "river_mask" / "component_selection_keep.png").resolve()
    if args.scaled_canvas_summary:
        scaled_summary_path = Path(args.scaled_canvas_summary).resolve()
    else:
        scaled_summary_path = (manual_source / "river_step_1_global_canvas_max3072" / "summary.json").resolve()
    if args.boundary_summary:
        boundary_summary_path = Path(args.boundary_summary).resolve()
    else:
        boundary_summary_path = (stage1 / "02_native_boundary_pad1q_v1" / "summary.json").resolve()
    if args.outdir:
        outdir = ensure_dir(Path(args.outdir).resolve())
    else:
        outdir = ensure_dir(default_outdir(city).resolve())
    water_rgb = tuple(int(np.clip(v, 0, 255)) for v in args.water_rgb)
    manual_water_height_m = float(args.manual_water_height_m)
    scaled_summary = load_json(scaled_summary_path)
    boundary_summary = load_json(boundary_summary_path)

    boundary_outputs = boundary_summary["outputs"]
    boundary_settings = boundary_summary["settings"]
    padded_rgb_path = Path(boundary_outputs["padded_input_rgb"]).resolve()
    invalid_mask_path = Path(boundary_outputs["invalid_mask"]).resolve()
    boundary_mask_path = Path(boundary_outputs["outside_invalid_mask"]).resolve()
    inside_keep_path = Path(boundary_outputs["inside_keep_mask"]).resolve()

    scaled_mask = load_mask(scaled_mask_path)
    scaled_size = tuple(int(v) for v in scaled_summary["settings"]["output_size_wh"])
    if scaled_mask.shape[::-1] != scaled_size:
        raise ValueError(f"scaled mask size {scaled_mask.shape[::-1]} does not match summary output_size_wh {scaled_size}")

    native_size = tuple(int(v) for v in boundary_settings["native_size_wh"])
    padded_size = tuple(int(v) for v in boundary_settings["padded_size_wh"])
    pad_x, pad_y = [int(v) for v in boundary_settings["original_canvas_offset_xy"]]

    river_native = conservative_project_scaled_mask_to_native(
        scaled_mask,
        source_world_bounds_xy=tuple(float(v) for v in scaled_summary["settings"]["world_bounds_xy"]),
        target_global_top_left_xy=tuple(float(v) for v in boundary_settings["global_top_left_xy"]),
        target_pixel_size_m=float(boundary_settings["pixel_size_m"]),
        target_size_wh=native_size,
        chunk_rows=int(args.chunk_rows),
    )
    river_native_hole_filled = ndi.binary_fill_holes(river_native, structure=np.ones((3, 3), dtype=bool)).astype(bool)
    river_internal_holes_native = river_native_hole_filled & ~river_native

    padded_rgb = load_rgb(padded_rgb_path)
    original_invalid = load_mask(invalid_mask_path)
    boundary_mask = load_mask(boundary_mask_path)
    inside_keep = load_mask(inside_keep_path)
    expected_hw = (int(padded_size[1]), int(padded_size[0]))
    if padded_rgb.shape[:2] != expected_hw or original_invalid.shape != expected_hw or boundary_mask.shape != expected_hw:
        raise ValueError(
            "padded input shapes do not match boundary summary: "
            f"rgb={padded_rgb.shape[:2]} invalid={original_invalid.shape} boundary={boundary_mask.shape} expected={expected_hw}"
        )

    river_padded = np.zeros(expected_hw, dtype=bool)
    river_hole_filled_padded = np.zeros(expected_hw, dtype=bool)
    river_internal_holes_padded = np.zeros(expected_hw, dtype=bool)
    native_h, native_w = river_native.shape
    river_padded[pad_y : pad_y + native_h, pad_x : pad_x + native_w] = river_native
    river_hole_filled_padded[pad_y : pad_y + native_h, pad_x : pad_x + native_w] = river_native_hole_filled
    river_internal_holes_padded[pad_y : pad_y + native_h, pad_x : pad_x + native_w] = river_internal_holes_native
    river_hole_filled_padded &= inside_keep
    river_internal_holes_padded &= inside_keep

    height_padded, height_valid_raw, height_block_records = compose_padded_height(
        boundary_summary,
        float(boundary_settings.get("invalid_height_threshold", 0.0)),
    )
    if height_padded.shape != expected_hw:
        raise ValueError(f"height shape mismatch: {height_padded.shape} vs {expected_hw}")

    invalid_after_boundary = original_invalid & ~boundary_mask
    river_core = ndi.binary_erosion(
        river_hole_filled_padded,
        structure=disk_structure(int(args.river_erosion_radius_px)),
        border_value=0,
    ).astype(bool)
    river_core &= river_hole_filled_padded & inside_keep
    river_edge_band = (river_hole_filled_padded & ~river_core) & inside_keep

    water_core = boundary_mask | river_core
    filled_pixel_mask = water_core
    updated_invalid = (invalid_after_boundary & ~river_core) | river_edge_band
    updated_invalid &= inside_keep
    updated_valid = ~updated_invalid

    water_material_asset_dir = Path(args.water_material_asset_dir).resolve() if args.water_material_asset_dir else None
    water_prefilled, stage1_height, water_height_residual, water_material_summary = apply_water_material(
        rgb=padded_rgb,
        height=height_padded,
        boundary_mask=boundary_mask,
        river_core=river_core,
        water_rgb=water_rgb,
        manual_water_height_m=manual_water_height_m,
        material_name=str(args.water_material),
        asset_dir=water_material_asset_dir,
        chunk_rows=int(args.water_material_chunk_rows),
        chunk_cols=int(args.water_material_chunk_cols),
        halo_px=int(args.water_material_halo_px),
        sea_height_residual_amp_m=float(args.sea_height_residual_amp_m),
        river_height_residual_amp_m=float(args.river_height_residual_amp_m),
        height_residual_edge_fade_px=float(args.height_residual_edge_fade_px),
    )
    stage1_height[updated_invalid] = np.nan

    rgb_invalid_mask = updated_invalid
    height_invalid_mask = ~np.isfinite(stage1_height)

    rgb_dir = ensure_dir(outdir / "rgb")
    height_dir = ensure_dir(outdir / "height")
    mask_dir = ensure_dir(outdir / "mask")
    alpha_dir = ensure_dir(outdir / "alpha")
    overlay_dir = ensure_dir(outdir / "overlay")

    save_rgb(rgb_dir / "original_canvas.png", padded_rgb)
    save_rgb(rgb_dir / "original_canvas_unpadded.png", padded_rgb[pad_y : pad_y + native_h, pad_x : pad_x + native_w])
    save_rgb(rgb_dir / "stage1_rgb_canvas.png", water_prefilled)
    save_rgb(rgb_dir / "water_prefilled_canvas.png", water_prefilled)
    save_rgb(
        rgb_dir / "water_prefilled_canvas_unpadded.png",
        water_prefilled[pad_y : pad_y + native_h, pad_x : pad_x + native_w],
    )
    save_height(height_dir / "height_padded_raw.npy", height_padded)
    save_height(height_dir / "stage1_height_canvas.npy", stage1_height)
    save_height(height_dir / "stage1_water_height_residual_m.npy", water_height_residual)

    save_mask(mask_dir / "manual_scaled_river_mask_projected_conservative_unpadded.png", river_native)
    save_mask(mask_dir / "river_mask_projected_conservative.png", river_padded)
    save_mask(mask_dir / "river_mask_hole_filled.png", river_hole_filled_padded)
    save_mask(mask_dir / "river_mask_eroded_core.png", river_core)
    save_mask(mask_dir / "river_edge_band_invalid.png", river_edge_band)
    save_mask(mask_dir / "river_internal_holes_added.png", river_internal_holes_padded)
    save_mask(mask_dir / "invalid_river_core.png", river_core & invalid_after_boundary)
    save_mask(mask_dir / "alpha_core_invalid_river_or_internal_holes.png", river_core & invalid_after_boundary)
    save_mask(mask_dir / "boundary_mask.png", boundary_mask)
    save_mask(mask_dir / "boundary_outside_mask.png", boundary_mask)
    save_mask(mask_dir / "filled_pixel_mask.png", filled_pixel_mask)
    save_mask(mask_dir / "stage1_invalid_mask.png", updated_invalid)
    save_mask(mask_dir / "updated_invalid_mask.png", updated_invalid)
    save_mask(mask_dir / "updated_valid_mask.png", updated_valid)
    save_alpha(alpha_dir / "river_alpha.png", river_core.astype(np.float32))
    save_alpha(alpha_dir / "combined_fill_alpha.png", water_core.astype(np.float32))

    preview_side = int(args.preview_max_side)
    summary = {
        "script": str(Path(__file__).resolve()),
        "method": (
            "Project the previously reviewed scaled manual river keep mask into the native integer grid by world bounds, "
            "using a conservative full-source-cell coverage test. Fill internal holes after projection, erode the "
            "hole-filled river mask, then write boundary outside and eroded river core as manual water in both RGB "
            "and height. The river edge band is left invalid for later inpaint/depth completion."
        ),
        "inputs": {
            "manual_scaled_river_mask": str(scaled_mask_path),
            "scaled_canvas_summary": str(scaled_summary_path),
            "boundary_summary": str(boundary_summary_path),
            "padded_input_rgb": str(padded_rgb_path),
            "original_invalid_mask": str(invalid_mask_path),
            "boundary_mask": str(boundary_mask_path),
            "inside_keep_mask": str(inside_keep_path),
        },
        "settings": {
            "water_rgb": [int(v) for v in water_rgb],
            "water_hex": "#{:02x}{:02x}{:02x}".format(*water_rgb),
            "manual_water_height_m": manual_water_height_m,
            "water_material": water_material_summary,
            "river_erosion_radius_px": int(args.river_erosion_radius_px),
            "source_mask_size_wh": [int(scaled_mask.shape[1]), int(scaled_mask.shape[0])],
            "source_world_bounds_xy": [float(v) for v in scaled_summary["settings"]["world_bounds_xy"]],
            "native_size_wh": [int(v) for v in native_size],
            "padded_size_wh": [int(v) for v in padded_size],
            "original_canvas_offset_xy": [int(pad_x), int(pad_y)],
            "native_global_top_left_xy": [float(v) for v in boundary_settings["global_top_left_xy"]],
            "native_pixel_size_m": float(boundary_settings["pixel_size_m"]),
            "projection_policy": "conservative: native pixel is river only if its full mapped source-pixel footprint is inside the reviewed river mask",
            "internal_hole_fill": "scipy.ndimage.binary_fill_holes after conservative native projection",
            "river_core": "binary erosion of river_mask_hole_filled after hole fill",
            "river_edge_band": "river_mask_hole_filled minus river_core; kept invalid for RGB and height",
            "river_feather_width_px": float(args.river_feather_width_px),
        },
        "counts": {
            "pixels": int(np.prod(expected_hw)),
            "scaled_manual_river_pixels": int(scaled_mask.sum()),
            "projected_conservative_river_pixels_unpadded": int(river_native.sum()),
            "projected_conservative_river_pixels_padded": int(river_padded.sum()),
            "river_hole_filled_pixels": int(river_hole_filled_padded.sum()),
            "river_eroded_core_pixels": int(river_core.sum()),
            "river_edge_band_pixels": int(river_edge_band.sum()),
            "river_internal_holes_added_pixels": int(river_internal_holes_padded.sum()),
            "invalid_pixels_before_boundary": int(original_invalid.sum()),
            "boundary_pixels_marked_valid": int(boundary_mask.sum()),
            "invalid_pixels_after_boundary": int(invalid_after_boundary.sum()),
            "invalid_river_core_pixels": int((river_core & invalid_after_boundary).sum()),
            "manual_water_height_pixels": int(water_core.sum()),
            "raw_height_valid_pixels": int(height_valid_raw.sum()),
            "combined_filled_pixels": int(filled_pixel_mask.sum()),
            "invalid_pixels_after_river": int(updated_invalid.sum()),
            "valid_pixels_after_river": int(updated_valid.sum()),
        },
        "checks": {
            "river_subset_inside_keep": bool(np.all(~river_hole_filled_padded | inside_keep)),
            "river_core_subset_river_hole_filled": bool(np.all(~river_core | river_hole_filled_padded)),
            "river_edge_band_equals_hole_filled_minus_core": bool(np.array_equal(river_edge_band, river_hole_filled_padded & ~river_core & inside_keep)),
            "boundary_subset_original_invalid": bool(np.all(~boundary_mask | original_invalid)),
            "updated_invalid_equals_not_updated_valid": bool(np.array_equal(updated_invalid, ~updated_valid)),
            "rgb_invalid_equals_height_invalid": bool(np.array_equal(rgb_invalid_mask, height_invalid_mask)),
            "stage1_invalid_subset_inside_keep": bool(np.all(~updated_invalid | inside_keep)),
            "boundary_height_is_valid_water": bool(np.all(np.isfinite(stage1_height[boundary_mask]))),
            "river_core_height_is_valid_water": bool(np.all(np.isfinite(stage1_height[river_core]))),
            "water_height_mean_close_to_manual_base": bool(
                np.isclose(float(np.nanmean(stage1_height[water_core])), manual_water_height_m, atol=0.01)
            ),
            "river_edge_band_is_invalid": bool(np.all(updated_invalid[river_edge_band]) and np.all(~np.isfinite(stage1_height[river_edge_band]))),
        },
        "outputs": {
            "stage1_rgb_canvas": str((rgb_dir / "stage1_rgb_canvas.png").resolve()),
            "stage1_height_canvas": str((height_dir / "stage1_height_canvas.npy").resolve()),
            "stage1_water_height_residual_m": str((height_dir / "stage1_water_height_residual_m.npy").resolve()),
            "stage1_invalid_mask": str((mask_dir / "stage1_invalid_mask.png").resolve()),
            "water_prefilled_canvas": str((rgb_dir / "water_prefilled_canvas.png").resolve()),
            "updated_invalid_mask": str((mask_dir / "updated_invalid_mask.png").resolve()),
            "updated_valid_mask": str((mask_dir / "updated_valid_mask.png").resolve()),
            "river_mask_projected_conservative": str((mask_dir / "river_mask_projected_conservative.png").resolve()),
            "river_mask_hole_filled": str((mask_dir / "river_mask_hole_filled.png").resolve()),
            "river_mask_eroded_core": str((mask_dir / "river_mask_eroded_core.png").resolve()),
            "river_edge_band_invalid": str((mask_dir / "river_edge_band_invalid.png").resolve()),
            "boundary_outside_mask": str((mask_dir / "boundary_outside_mask.png").resolve()),
            "river_internal_holes_added": str((mask_dir / "river_internal_holes_added.png").resolve()),
            "invalid_river_core": str((mask_dir / "invalid_river_core.png").resolve()),
            "river_alpha": str((alpha_dir / "river_alpha.png").resolve()),
            "combined_fill_alpha": str((alpha_dir / "combined_fill_alpha.png").resolve()),
            "preview_water_prefilled": str((overlay_dir / f"water_prefilled_canvas_max{preview_side}.png").resolve()),
            "preview_river_projected_conservative_overlay": str(
                (overlay_dir / f"river_projected_conservative_overlay_max{preview_side}.png").resolve()
            ),
            "preview_river_hole_filled_overlay": str((overlay_dir / f"river_hole_filled_overlay_max{preview_side}.png").resolve()),
            "preview_river_internal_holes_overlay": str((overlay_dir / f"river_internal_holes_overlay_max{preview_side}.png").resolve()),
            "preview_invalid_river_core_overlay": str((overlay_dir / f"invalid_river_core_overlay_max{preview_side}.png").resolve()),
            "preview_combined_fill_alpha_overlay": str((overlay_dir / f"combined_fill_alpha_overlay_max{preview_side}.png").resolve()),
            "preview_updated_invalid_red_overlay": str((overlay_dir / f"updated_invalid_red_overlay_max{preview_side}.png").resolve()),
        },
        "height_blocks": height_block_records,
    }
    write_json(outdir / "summary.json", summary)
    if not args.skip_previews:
        save_preview_rgb(
            overlay_dir / f"river_projected_conservative_overlay_max{preview_side}.png",
            overlay_mask(padded_rgb, river_padded, (0, 220, 90), 0.50),
            preview_side,
        )
        save_preview_rgb(
            overlay_dir / f"river_hole_filled_overlay_max{preview_side}.png",
            overlay_mask(padded_rgb, river_hole_filled_padded, (0, 220, 90), 0.50),
            preview_side,
        )
        save_preview_rgb(
            overlay_dir / f"river_eroded_core_overlay_max{preview_side}.png",
            overlay_mask(padded_rgb, river_core, (0, 220, 255), 0.60),
            preview_side,
        )
        save_preview_rgb(
            overlay_dir / f"river_edge_band_invalid_overlay_max{preview_side}.png",
            overlay_mask(water_prefilled, river_edge_band, (255, 0, 255), 0.75),
            preview_side,
        )
        save_preview_rgb(
            overlay_dir / f"river_internal_holes_overlay_max{preview_side}.png",
            overlay_mask(padded_rgb, river_internal_holes_padded, (255, 120, 0), 0.75),
            preview_side,
        )
        save_preview_rgb(
            overlay_dir / f"invalid_river_core_overlay_max{preview_side}.png",
            overlay_mask(padded_rgb, river_core & invalid_after_boundary, (255, 0, 0), 0.70),
            preview_side,
        )
        save_preview_rgb(
            overlay_dir / f"combined_fill_alpha_overlay_max{preview_side}.png",
            overlay_mask(padded_rgb, water_core, water_rgb, 0.70),
            preview_side,
        )
        save_preview_rgb(
            overlay_dir / f"updated_invalid_red_overlay_max{preview_side}.png",
            overlay_mask(water_prefilled, updated_invalid, (255, 0, 0), 0.75),
            preview_side,
        )
        save_preview_rgb(
            overlay_dir / f"water_prefilled_canvas_max{preview_side}.png",
            water_prefilled,
            preview_side,
        )
    print(json.dumps({"counts": summary["counts"], "checks": summary["checks"], "output_dir": str(outdir)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
