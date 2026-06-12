#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageChops, ImageDraw, ImageFilter


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav")
WORKSPACE = ROOT / "generation_workspace"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build native integer-offset RGB/invalid/boundary products from GeoTIFF tiepoints without resizing blocks."
    )
    parser.add_argument("--city", required=True)
    parser.add_argument("--inventory", help="Block inventory JSON. Defaults to generation_workspace inputs for --city.")
    parser.add_argument("--outdir", help="Boundary output directory. Defaults to outputs/<city>/stage1/02_native_boundary_pad1q_v1.")
    parser.add_argument("--invalid-height-threshold", type=float, default=0.0)
    parser.add_argument("--boundary-erosion-px", type=int, default=102)
    parser.add_argument("--boundary-padding-px", type=int, default=136)
    parser.add_argument("--tile-size", type=int, default=1328)
    parser.add_argument("--extra-window-padding-frac", type=float, default=0.25)
    return parser.parse_args()


def default_inventory(city: str) -> Path:
    return WORKSPACE / "inputs" / city / "stage1" / "river_step_1_block_inventory" / f"{city}_block_inventory.json"


def default_outdir(city: str) -> Path:
    return WORKSPACE / "outputs" / city / "stage1" / "02_native_boundary_pad1q_v1"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(path)


def read_tiff_metadata(path: Path) -> dict:
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        height, width = page.shape
        scale = tuple(float(v) for v in page.tags["ModelPixelScaleTag"].value[:2])
        tie = tuple(float(v) for v in page.tags["ModelTiepointTag"].value)
        nodata_tag = page.tags.get("GDAL_NODATA")
        nodata = float(nodata_tag.value) if nodata_tag is not None else None
    return {
        "size_wh": [int(width), int(height)],
        "pixel_scale_xy": [float(scale[0]), float(scale[1])],
        "top_left_xy": [float(tie[3]), float(tie[4])],
        "nodata": nodata,
    }


def read_height(path: Path) -> np.ndarray:
    data = tifffile.imread(path)
    if data.ndim == 3:
        data = data[..., 0]
    return data


def selected_blocks(inventory_path: Path) -> tuple[list[dict], dict]:
    inventory = load_json(inventory_path)
    default_ids = set(int(item) for item in inventory.get("default_stage1_block_ids", []))
    blocks = []
    for block in inventory["blocks"]:
        block_id = int(block["block_id"])
        if block_id not in default_ids:
            continue
        if not block.get("rgbd") or not block.get("has_rgbd_png") or not block.get("has_rgbd_tif"):
            continue
        block = dict(block)
        block["tiff_metadata"] = read_tiff_metadata(Path(block["rgbd"]["tif"]))
        blocks.append(block)
    return sorted(blocks, key=lambda item: int(item["block_id"])), inventory


def block_offsets(blocks: list[dict]) -> tuple[dict[int, dict], dict]:
    pixel_sizes = []
    for block in blocks:
        sx, sy = block["tiff_metadata"]["pixel_scale_xy"]
        pixel_sizes.extend([sx, sy])
    resolution = float(np.median(np.array(pixel_sizes, dtype=np.float64)))
    if not np.isclose(resolution, 0.1, atol=1.0e-6):
        raise ValueError(f"expected 0.1 m/px rasters, got median resolution {resolution}")

    global_left = min(float(block["tiff_metadata"]["top_left_xy"][0]) for block in blocks)
    global_top = max(float(block["tiff_metadata"]["top_left_xy"][1]) for block in blocks)
    records = {}
    width = 0
    height = 0
    for block in blocks:
        block_id = int(block["block_id"])
        left, top = block["tiff_metadata"]["top_left_xy"]
        block_w, block_h = block["tiff_metadata"]["size_wh"]
        x0 = int(round((float(left) - global_left) / resolution))
        y0 = int(round((global_top - float(top)) / resolution))
        x1 = x0 + int(block_w)
        y1 = y0 + int(block_h)
        records[block_id] = {
            "block_id": block_id,
            "map_name": block["map_name"],
            "top_left_xy": [float(left), float(top)],
            "offset_xy": [int(x0), int(y0)],
            "box_xyxy": [int(x0), int(y0), int(x1), int(y1)],
            "source_size_wh": [int(block_w), int(block_h)],
            "pixel_size_m": float(resolution),
        }
        width = max(width, x1)
        height = max(height, y1)
    return records, {
        "pixel_size_m": float(resolution),
        "global_top_left_xy": [float(global_left), float(global_top)],
        "native_size_wh": [int(width), int(height)],
    }


def compose_blocks(
    blocks: list[dict],
    records: dict[int, dict],
    size_wh: tuple[int, int],
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    width, height = size_wh
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    valid = np.zeros((height, width), dtype=bool)
    block_coverage = np.zeros((height, width), dtype=bool)
    out_records = []
    for block in blocks:
        block_id = int(block["block_id"])
        rec = records[block_id]
        x0, y0, x1, y1 = rec["box_xyxy"]
        block_rgb = np.asarray(Image.open(block["rgbd"]["png"]).convert("RGB"))
        height_data = read_height(Path(block["rgbd"]["tif"]))
        if block_rgb.shape[:2] != height_data.shape[:2]:
            raise ValueError(f"RGB/height shape mismatch for block {block_id}: {block_rgb.shape[:2]} vs {height_data.shape[:2]}")
        block_valid = np.isfinite(height_data) & (height_data >= float(threshold))
        if (y1 - y0, x1 - x0) != block_valid.shape:
            raise ValueError(f"offset box size mismatch for block {block_id}")

        region_valid = valid[y0:y1, x0:x1]
        write = block_valid & (~region_valid)
        rgb_region = rgb[y0:y1, x0:x1]
        rgb_region[write] = block_rgb[write]
        rgb[y0:y1, x0:x1] = rgb_region
        valid[y0:y1, x0:x1] = region_valid | block_valid
        block_coverage[y0:y1, x0:x1] = True
        out_records.append(
            {
                **rec,
                "valid_pixels": int(block_valid.sum()),
                "invalid_pixels": int(block_valid.size - block_valid.sum()),
                "write_pixels": int(write.sum()),
                "rgb_png": block["rgbd"]["png"],
                "height_tif": block["rgbd"]["tif"],
            }
        )
    return rgb, valid, block_coverage, out_records


def border_connected_invalid(invalid: np.ndarray) -> np.ndarray:
    count, labels = cv2.connectedComponents(invalid.astype(np.uint8), connectivity=4)
    if count <= 1:
        return np.zeros_like(invalid, dtype=bool)
    border_labels = np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))
    border_labels = border_labels[border_labels != 0]
    if len(border_labels) == 0:
        return np.zeros_like(invalid, dtype=bool)
    return np.isin(labels, border_labels) & invalid


def largest_component(mask: np.ndarray) -> tuple[np.ndarray, dict]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    if count <= 1:
        return np.zeros_like(mask, dtype=bool), {
            "components_total": 0,
            "kept_label": None,
            "kept_pixels": 0,
            "removed_pixels": int(mask.sum()),
        }
    kept_label = max(range(1, count), key=lambda label: int(stats[label, cv2.CC_STAT_AREA]))
    kept = labels == kept_label
    return kept, {
        "components_total": int(count - 1),
        "kept_label": int(kept_label),
        "kept_pixels": int(kept.sum()),
        "removed_pixels": int(mask.sum() - kept.sum()),
    }


def erode_boundary_with_retained_padding(
    outside: np.ndarray,
    erosion_px: int,
    base_padding_px: int,
    extra_padding_px: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    total_padding_px = int(base_padding_px + extra_padding_px)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(erosion_px) * 2 + 1, int(erosion_px) * 2 + 1))
    outside_padded_raw = np.pad(outside, total_padding_px, mode="constant", constant_values=True)
    eroded_padded = cv2.erode(outside_padded_raw.astype(np.uint8), kernel, iterations=1, borderValue=1).astype(bool)
    kept_padded, component_stats = largest_component(eroded_padded)
    kept_padded &= outside_padded_raw
    release_padded = outside_padded_raw & ~kept_padded
    original_slice = (
        slice(total_padding_px, total_padding_px + outside.shape[0]),
        slice(total_padding_px, total_padding_px + outside.shape[1]),
    )
    stats = {
        "erosion_px": int(erosion_px),
        "base_boundary_padding_px": int(base_padding_px),
        "extra_retained_padding_px": int(extra_padding_px),
        "total_boundary_padding_px": int(total_padding_px),
        "retained_padding_px": int(total_padding_px),
        "crop_boundary_padding": False,
        "raw_outside_pixels_original_canvas": int(outside.sum()),
        "raw_outside_pixels": int(outside_padded_raw.sum()),
        "eroded_pixels_before_component_filter_original_canvas": int(eroded_padded[original_slice].sum()),
        "eroded_pixels_before_component_filter": int(eroded_padded.sum()),
        **component_stats,
        "release_band_pixels": int(release_padded.sum()),
    }
    return kept_padded, release_padded, outside_padded_raw, stats


def mask_edge(mask: Image.Image) -> Image.Image:
    return ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(5)), mask.filter(ImageFilter.MinFilter(5)))


def make_overlay(rgb: Image.Image, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.45) -> Image.Image:
    base = rgb.convert("RGB")
    mask_img = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    color_img = Image.new("RGB", base.size, color)
    tinted = Image.composite(color_img, base, mask_img)
    overlay = Image.blend(base, tinted, alpha)
    edge = mask_edge(mask_img)
    return Image.composite(Image.new("RGB", base.size, (255, 235, 0)), overlay, edge)


def save_overlay_preview(path: Path, rgb: np.ndarray, mask: np.ndarray, max_side: int = 2400) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = make_overlay(Image.fromarray(rgb, mode="RGB"), mask, (0, 170, 255), 0.45)
    scale = min(float(max_side) / max(image.width, image.height), 1.0)
    if scale < 1.0:
        size = (max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale))))
        image = image.resize(size, Image.Resampling.LANCZOS)
    image.save(path)


def main() -> int:
    args = parse_args()
    city = str(args.city).strip()
    inventory_path = Path(args.inventory).resolve() if args.inventory else default_inventory(city).resolve()
    outdir = ensure_dir(Path(args.outdir).resolve() if args.outdir else default_outdir(city).resolve())

    blocks, _ = selected_blocks(inventory_path)
    offset_records, native_metadata = block_offsets(blocks)
    native_size = tuple(int(v) for v in native_metadata["native_size_wh"])
    rgb_unpadded, valid_unpadded, coverage_unpadded, block_records = compose_blocks(
        blocks,
        offset_records,
        native_size,
        float(args.invalid_height_threshold),
    )
    invalid_unpadded = ~valid_unpadded
    outside_unpadded = border_connected_invalid(invalid_unpadded)
    extra_padding = int(round(int(args.tile_size) * float(args.extra_window_padding_frac)))
    outside_boundary, boundary_release, outside_raw_padded, boundary_stats = erode_boundary_with_retained_padding(
        outside_unpadded,
        erosion_px=int(args.boundary_erosion_px),
        base_padding_px=int(args.boundary_padding_px),
        extra_padding_px=extra_padding,
    )
    pad = int(boundary_stats["retained_padding_px"])
    padded_shape = outside_boundary.shape
    padded_h, padded_w = padded_shape

    rgb_padded = np.zeros((padded_h, padded_w, 3), dtype=np.uint8)
    rgb_padded[pad : pad + rgb_unpadded.shape[0], pad : pad + rgb_unpadded.shape[1]] = rgb_unpadded
    invalid_padded = np.ones(padded_shape, dtype=bool)
    invalid_padded[pad : pad + invalid_unpadded.shape[0], pad : pad + invalid_unpadded.shape[1]] = invalid_unpadded
    invalid_after_boundary = invalid_padded & ~outside_boundary
    inside_keep = ~outside_boundary

    boundary_mask_name = f"outside_mask_max{max(native_size)}.png"
    save_rgb(outdir / "input" / boundary_mask_name, rgb_padded)
    save_rgb(outdir / "input" / "original_canvas_unpadded.png", rgb_unpadded)
    save_mask(outdir / "invalid_mask" / boundary_mask_name, invalid_padded)
    save_mask(outdir / "invalid_mask" / "original_invalid_mask_unpadded.png", invalid_unpadded)
    save_mask(outdir / "block_coverage_mask" / "block_coverage_mask_unpadded.png", coverage_unpadded)
    save_mask(outdir / "outside_invalid_mask_raw" / boundary_mask_name, outside_raw_padded)
    save_mask(outdir / "outside_invalid_mask" / boundary_mask_name, outside_boundary)
    save_mask(outdir / "boundary_release_band" / boundary_mask_name, boundary_release)
    save_mask(outdir / "internal_invalid_mask" / boundary_mask_name, invalid_after_boundary)
    save_mask(outdir / "inside_keep_mask" / boundary_mask_name, inside_keep)
    save_overlay_preview(outdir / "overlay" / boundary_mask_name, rgb_padded, outside_boundary)

    summary = {
        "script": str(Path(__file__).resolve()),
        "method": "native integer-offset compose from TIFF tiepoints; no block resize for RGB or height invalid; retained padded outside-boundary mask",
        "inputs": {"inventory": str(inventory_path)},
        "settings": {
            **native_metadata,
            "padded_size_wh": [int(padded_w), int(padded_h)],
            "original_canvas_offset_xy": [int(pad), int(pad)],
            "invalid_height_threshold": float(args.invalid_height_threshold),
            "boundary_erosion_px": int(args.boundary_erosion_px),
            "boundary_padding_px": int(args.boundary_padding_px),
            "extra_window_padding_px": int(extra_padding),
            "tile_size": int(args.tile_size),
            "extra_window_padding_frac": float(args.extra_window_padding_frac),
        },
        "counts": {
            "block_count": int(len(blocks)),
            "native_valid_pixels": int(valid_unpadded.sum()),
            "native_invalid_pixels": int(invalid_unpadded.sum()),
            "outside_boundary_pixels": int(outside_boundary.sum()),
            "inside_keep_pixels": int(inside_keep.sum()),
            "internal_invalid_pixels_after_boundary": int(invalid_after_boundary.sum()),
        },
        "blocks": block_records,
        "boundary_stats": boundary_stats,
        "outputs": {
            "padded_input_rgb": str((outdir / "input" / boundary_mask_name).resolve()),
            "unpadded_input_rgb": str((outdir / "input" / "original_canvas_unpadded.png").resolve()),
            "invalid_mask": str((outdir / "invalid_mask" / boundary_mask_name).resolve()),
            "unpadded_invalid_mask": str((outdir / "invalid_mask" / "original_invalid_mask_unpadded.png").resolve()),
            "block_coverage_mask_unpadded": str((outdir / "block_coverage_mask" / "block_coverage_mask_unpadded.png").resolve()),
            "outside_invalid_mask": str((outdir / "outside_invalid_mask" / boundary_mask_name).resolve()),
            "inside_keep_mask": str((outdir / "inside_keep_mask" / boundary_mask_name).resolve()),
            "internal_invalid_mask": str((outdir / "internal_invalid_mask" / boundary_mask_name).resolve()),
        },
    }
    write_json(outdir / "summary.json", summary)
    print(json.dumps({"counts": summary["counts"], "settings": summary["settings"], "output_dir": str(outdir)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
