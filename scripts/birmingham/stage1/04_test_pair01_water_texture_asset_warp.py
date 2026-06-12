#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav")
WORKSPACE = ROOT / "generation_workspace"
STAGE1_WATER_MATERIAL_DIR = (
    WORKSPACE / "outputs/birmingham/stage1/water_material_pair01_2k_experiments_v1"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate pair01 2K water texture test variants with warped river detail."
    )
    parser.add_argument("--city", default="birmingham")
    parser.add_argument(
        "--base-dir",
        default=str(
            WORKSPACE
            / "outputs/birmingham/stage2/test_nb2_rgb_1k2k_window_samples_v1"
        ),
        help="Stage 2 pair/window sample directory containing crops/ and tables/selected_pairs.json.",
    )
    parser.add_argument("--pair-index", type=int, default=1)
    parser.add_argument(
        "--stage1-water-dir",
        default=str(WORKSPACE / "outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1"),
    )
    parser.add_argument(
        "--asset-dir",
        default=None,
        help="Directory containing assets/water_height.png and assets/water_normal.png. Defaults to the v3 run.",
    )
    parser.add_argument(
        "--v4-dir",
        default=None,
        help="Optional v4 output directory used for review comparison.",
    )
    parser.add_argument(
        "--outdir",
        default=None,
        help="Output directory. Defaults to procedural_water_prefill_pair01_2k_texture_asset_v8_midband_river.",
    )
    parser.add_argument("--version-label", default="v8_midband_river")
    parser.add_argument(
        "--river-fine-warp-weight",
        type=float,
        default=0.025,
        help="Fine-scale river warp weight. v5 used 0.16.",
    )
    parser.add_argument(
        "--river-cross-detail-weight",
        type=float,
        default=0.0,
        help="Weight for the smallest crossed river texture pass. v5 used 0.16.",
    )
    parser.add_argument(
        "--river-pre-normalize-smooth-sigma",
        type=float,
        default=0.90,
        help="Gaussian smoothing inside each warped detail pass. v5 used 0.42.",
    )
    parser.add_argument(
        "--river-post-smooth-sigma",
        type=float,
        default=0.72,
        help="Mask-aware smoothing after river detail blend and normalization. v5 used 0.",
    )
    parser.add_argument(
        "--river-detail-contrast",
        type=float,
        default=0.68,
        help="Final river detail contrast multiplier. v5 used 1.0.",
    )
    parser.add_argument(
        "--river-texture-downsample",
        type=int,
        default=128,
        help="Downsample size used to remove random high-frequency asset detail for rivers.",
    )
    parser.add_argument(
        "--river-asset-smooth-sigma",
        type=float,
        default=2.0,
        help="Tile-space smoothing applied to the river-only band-limited detail source.",
    )
    parser.add_argument(
        "--river-asset-remove-sigma",
        type=float,
        default=36.0,
        help="Tile-space broad trend removal for the river-only band-limited detail source.",
    )
    parser.add_argument(
        "--selected-variant",
        default="minimal_silt_midband",
        help="Variant to publish in selected/ with synchronized height residual.",
    )
    parser.add_argument("--water-base-height-m", type=float, default=3.1)
    parser.add_argument(
        "--sea-height-residual-amp-m",
        type=float,
        default=0.035,
        help="Signed sea residual amplitude in meters, driven by the generated sea texture detail.",
    )
    parser.add_argument(
        "--river-height-residual-amp-m",
        type=float,
        default=0.065,
        help="Signed river residual amplitude in meters, driven by the selected river material detail.",
    )
    parser.add_argument(
        "--height-residual-edge-fade-px",
        type=float,
        default=16.0,
        help="Fade residuals toward water mask edges to avoid hard height seams.",
    )
    parser.add_argument("--preview-panel", type=int, default=390)
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_mask(path: Path, box: tuple[int, int, int, int]) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L").crop(box)) > 127


def fract(values: np.ndarray) -> np.ndarray:
    return values - np.floor(values)


def hash2(ix: np.ndarray, iy: np.ndarray, seed: float) -> np.ndarray:
    return fract(np.sin(ix * 127.1 + iy * 311.7 + seed * 74.7) * 43758.5453123)


def value_noise(x: np.ndarray, y: np.ndarray, scale: float, seed: float) -> np.ndarray:
    sx = x / float(scale)
    sy = y / float(scale)
    ix = np.floor(sx)
    iy = np.floor(sy)
    fx = sx - ix
    fy = sy - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    v00 = hash2(ix, iy, seed)
    v10 = hash2(ix + 1.0, iy, seed)
    v01 = hash2(ix, iy + 1.0, seed)
    v11 = hash2(ix + 1.0, iy + 1.0, seed)
    return (v00 * (1.0 - ux) + v10 * ux) * (1.0 - uy) + (
        v01 * (1.0 - ux) + v11 * ux
    ) * uy


def fbm(
    x: np.ndarray,
    y: np.ndarray,
    base_scale: float,
    seed: float,
    octaves: int = 4,
    lacunarity: float = 2.03,
    gain: float = 0.52,
) -> np.ndarray:
    total = np.zeros_like(x, dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    scale = float(base_scale)
    for i in range(octaves):
        total += amp * value_noise(x, y, scale, seed + i * 13.37).astype(np.float32)
        amp_sum += amp
        amp *= gain
        scale /= lacunarity
    return total / max(amp_sum, 1e-6)


def sample_texture(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    tex_h, tex_w = tex.shape
    x = np.mod(u, tex_w).astype(np.float32)
    y = np.mod(v, tex_h).astype(np.float32)
    x = np.clip(x, 0.0, np.nextafter(float(tex_w - 1), 0.0))
    y = np.clip(y, 0.0, np.nextafter(float(tex_h - 1), 0.0))
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = (x0 + 1) % tex_w
    y1 = (y0 + 1) % tex_h
    fx = x - x0
    fy = y - y0
    top = tex[y0, x0] * (1.0 - fx) + tex[y0, x1] * fx
    bottom = tex[y1, x0] * (1.0 - fx) + tex[y1, x1] * fx
    return top * (1.0 - fy) + bottom * fy


def normalize_detail(detail: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = detail[mask]
    if not values.size:
        return np.zeros_like(detail, dtype=np.float32)
    lo, hi = np.percentile(values, [1.0, 99.0])
    return (np.clip((detail - lo) / (hi - lo + 1e-6), 0.0, 1.0) * 2.0 - 1.0).astype(np.float32)


def masked_gaussian(values: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return values.astype(np.float32)
    weights = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
    blurred = cv2.GaussianBlur((values * mask).astype(np.float32), (0, 0), sigma)
    out = values.astype(np.float32).copy()
    valid = weights > 1e-5
    out[valid] = blurred[valid] / weights[valid]
    return out


def bandlimited_detail_texture(
    detail: np.ndarray,
    *,
    downsample_size: int,
    smooth_sigma: float,
    remove_sigma: float,
) -> np.ndarray:
    """Make a lower-frequency tile for rivers before any world-space sampling."""
    h, w = detail.shape
    size = max(8, int(downsample_size))
    small = cv2.resize(detail.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    broad = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if smooth_sigma > 0:
        broad = cv2.GaussianBlur(broad.astype(np.float32), (0, 0), smooth_sigma)
    band = broad - cv2.GaussianBlur(broad.astype(np.float32), (0, 0), remove_sigma)
    if smooth_sigma > 0:
        band = cv2.GaussianBlur(band.astype(np.float32), (0, 0), smooth_sigma * 0.5)
    return ((band - band.mean()) / (band.std() + 1e-6)).astype(np.float32)


def coord_basis(gx: np.ndarray, gy: np.ndarray, theta_deg: float, stretch: float) -> tuple[np.ndarray, np.ndarray]:
    theta = np.deg2rad(theta_deg)
    ct = np.cos(theta)
    st = np.sin(theta)
    return gx * ct + gy * st, (-gx * st + gy * ct) * stretch


def coord_basis_field(
    gx: np.ndarray,
    gy: np.ndarray,
    theta_deg: np.ndarray,
    stretch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    theta = np.deg2rad(theta_deg)
    ct = np.cos(theta)
    st = np.sin(theta)
    return gx * ct + gy * st, (-gx * st + gy * ct) * stretch


def legacy_texture_detail(
    asset_detail: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    mask: np.ndarray,
    *,
    theta: float,
    base_scale: float,
    stretch: float,
    warp_amp: float,
    seed: float,
) -> np.ndarray:
    wx = (value_noise(gx, gy, 520.0, seed) - 0.5) * warp_amp
    wx += (value_noise(gx, gy, 190.0, seed + 1.0) - 0.5) * warp_amp * 0.28
    wy = (value_noise(gx, gy, 560.0, seed + 2.0) - 0.5) * warp_amp
    wy += (value_noise(gx, gy, 210.0, seed + 3.0) - 0.5) * warp_amp * 0.24
    u, v = coord_basis(gx, gy, theta, stretch)
    d1 = sample_texture(asset_detail, (u + wx) / base_scale * 1024.0, (v + wy) / base_scale * 1024.0)
    u2, v2 = coord_basis(gx, gy, theta + 57.0, stretch * 0.73)
    d2 = sample_texture(
        asset_detail,
        (u2 - wy * 0.45) / (base_scale * 1.73) * 1024.0,
        (v2 + wx * 0.35) / (base_scale * 1.73) * 1024.0,
    )
    detail = 0.62 * d1 + 0.38 * d2
    detail = detail - cv2.GaussianBlur(detail.astype(np.float32), (0, 0), 26)
    return normalize_detail(detail, mask)


def warped_texture_detail(
    asset_detail: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    mask: np.ndarray,
    *,
    theta: float,
    base_scale: float,
    stretch: float,
    warp_amp: float,
    angle_jitter: float,
    stretch_jitter: float,
    seed: float,
    fine_warp_weight: float,
    cross_detail_weight: float,
    pre_normalize_smooth_sigma: float,
) -> np.ndarray:
    # Multi-scale domain warp and local angle jitter break the rigid, parallel
    # directionality that made v4 river ripples read as hard horizontal bands.
    coarse_x = (fbm(gx, gy, 340.0, seed + 1.0, octaves=4) - 0.5) * warp_amp
    coarse_y = (fbm(gx, gy, 380.0, seed + 2.0, octaves=4) - 0.5) * warp_amp
    mid_x = (fbm(gx + coarse_x * 0.7, gy + coarse_y * 0.7, 150.0, seed + 3.0, octaves=4) - 0.5)
    mid_y = (fbm(gx - coarse_y * 0.5, gy + coarse_x * 0.5, 135.0, seed + 4.0, octaves=4) - 0.5)
    fine_x = (value_noise(gx + coarse_x, gy + coarse_y, 54.0, seed + 5.0) - 0.5)
    fine_y = (value_noise(gx - coarse_y, gy + coarse_x, 61.0, seed + 6.0) - 0.5)
    wx = coarse_x + mid_x * warp_amp * 0.55 + fine_x * warp_amp * fine_warp_weight
    wy = coarse_y + mid_y * warp_amp * 0.55 + fine_y * warp_amp * fine_warp_weight

    angle_field = theta
    angle_field += (fbm(gx + wx * 0.35, gy + wy * 0.35, 260.0, seed + 10.0, octaves=4) - 0.5) * angle_jitter
    angle_field += (fbm(gx - wy * 0.20, gy + wx * 0.20, 92.0, seed + 11.0, octaves=3) - 0.5) * angle_jitter * 0.45
    stretch_field = stretch * (
        1.0
        + (fbm(gx + 31.0, gy - 17.0, 220.0, seed + 12.0, octaves=4) - 0.5)
        * stretch_jitter
    )
    stretch_field = np.clip(stretch_field, stretch * 0.55, stretch * 1.55)

    u, v = coord_basis_field(gx + wx, gy + wy, angle_field, stretch_field)

    phase = fbm(gx, gy, 310.0, seed + 20.0, octaves=4) * np.pi * 2.0
    u = u + np.sin(v / (base_scale * 0.82) + phase) * base_scale * 0.13
    v = v + np.sin(u / (base_scale * 1.18) - phase * 0.71) * base_scale * 0.09

    d1 = sample_texture(asset_detail, u / base_scale * 1024.0, v / base_scale * 1024.0)

    angle_field2 = angle_field + 72.0 + (fbm(gx, gy, 180.0, seed + 30.0) - 0.5) * angle_jitter * 0.70
    stretch_field2 = np.clip(stretch_field * 0.74, 0.45, 2.4)
    u2, v2 = coord_basis_field(gx - wy * 0.62, gy + wx * 0.50, angle_field2, stretch_field2)
    d2 = sample_texture(
        asset_detail,
        u2 / (base_scale * 1.58) * 1024.0,
        v2 / (base_scale * 1.58) * 1024.0,
    )

    angle_field3 = angle_field - 38.0 + (fbm(gx, gy, 115.0, seed + 40.0) - 0.5) * angle_jitter * 0.55
    u3, v3 = coord_basis_field(gx + wy * 0.28, gy - wx * 0.24, angle_field3, np.clip(stretch_field * 1.08, 0.55, 2.8))
    d3 = sample_texture(
        asset_detail,
        u3 / (base_scale * 0.68) * 1024.0,
        v3 / (base_scale * 0.68) * 1024.0,
    )

    mix = 0.55 + (fbm(gx, gy, 260.0, seed + 50.0) - 0.5) * 0.22
    detail = mix * d1 + (0.34 - (mix - 0.55) * 0.35) * d2 + cross_detail_weight * d3
    detail = detail - cv2.GaussianBlur(detail.astype(np.float32), (0, 0), 24)
    detail = cv2.GaussianBlur(detail.astype(np.float32), (0, 0), pre_normalize_smooth_sigma)
    return normalize_detail(detail, mask)


def broad_wave_detail(
    gx: np.ndarray,
    gy: np.ndarray,
    mask: np.ndarray,
    *,
    theta: float,
    stretch: float,
    warp_amp: float,
    angle_jitter: float,
    seed: float,
) -> np.ndarray:
    wx = (fbm(gx, gy, 680.0, seed + 1.0, octaves=3) - 0.5) * warp_amp
    wy = (fbm(gx, gy, 740.0, seed + 2.0, octaves=3) - 0.5) * warp_amp
    angle_field = theta
    angle_field += (fbm(gx + wx * 0.25, gy + wy * 0.25, 520.0, seed + 3.0, octaves=3) - 0.5) * angle_jitter
    angle_field += (fbm(gx - wy * 0.15, gy + wx * 0.15, 310.0, seed + 4.0, octaves=3) - 0.5) * angle_jitter * 0.45
    stretch_field = stretch * (
        1.0 + (fbm(gx + 19.0, gy - 23.0, 460.0, seed + 5.0, octaves=3) - 0.5) * 0.18
    )
    u, v = coord_basis_field(gx + wx, gy + wy, angle_field, stretch_field)
    phase = (fbm(gx, gy, 560.0, seed + 10.0, octaves=3) - 0.5) * np.pi * 2.0
    bend = np.sin(u / 180.0 + phase * 0.35) * 0.45
    waves = 0.54 * np.sin(v / 20.0 + phase + bend)
    waves += 0.26 * np.sin((v + u * 0.10) / 36.0 - phase * 0.55)
    waves += 0.20 * (fbm(u, v, 260.0, seed + 20.0, octaves=3) - 0.5) * 2.0
    waves = cv2.GaussianBlur(waves.astype(np.float32), (0, 0), 1.4)
    return normalize_detail(waves, mask)


def sea_base(gx: np.ndarray, gy: np.ndarray, mask: np.ndarray) -> np.ndarray:
    dist = cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5).astype(np.float32)
    t = np.clip(dist / 220.0, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    shore = np.array([116, 133, 126], np.float32)
    mid = np.array([78, 108, 119], np.float32)
    deep = np.array([56, 83, 99], np.float32)
    silt = np.array([126, 121, 99], np.float32)
    low = fbm(gx, gy, 560.0, 21.0, 4)
    col = shore[None, None, :] * (1.0 - t[..., None]) + mid[None, None, :] * t[..., None]
    deepmix = np.clip((low - 0.42) / 0.42, 0.0, 1.0) * 0.32
    col = col * (1.0 - deepmix[..., None]) + deep[None, None, :] * deepmix[..., None]
    siltmix = np.clip(1.0 - t, 0.0, 1.0) * np.clip(
        (value_noise(gx, gy, 420.0, 71.0) - 0.30) / 0.70, 0.0, 1.0
    ) * 0.16
    col = col * (1.0 - siltmix[..., None]) + silt[None, None, :] * siltmix[..., None]
    tonal = (fbm(gx + 73.0, gy - 41.0, 190.0, 31.0, 4) - 0.5) * 12.0 + (low - 0.5) * 14.0
    col = col + tonal[..., None]
    gray = (col[..., 0] * 0.299 + col[..., 1] * 0.587 + col[..., 2] * 0.114)[..., None]
    return np.clip(col * 0.80 + gray * 0.20, 0.0, 255.0).astype(np.float32)


def river_base(
    gx: np.ndarray,
    gy: np.ndarray,
    mask: np.ndarray,
    shore_rgb: list[int],
    shore_width: float,
    tonal_amp: float,
) -> np.ndarray:
    dist = cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5).astype(np.float32)
    t = np.clip(dist / float(shore_width), 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    shore = np.array(shore_rgb, np.float32)
    mid = np.array([70, 101, 112], np.float32)
    deep = np.array([54, 83, 98], np.float32)
    low = fbm(gx, gy, 360.0, 201.0, 4)
    col = shore[None, None, :] * (1.0 - t[..., None]) + mid[None, None, :] * t[..., None]
    deepmix = np.clip((low - 0.50) / 0.50, 0.0, 1.0) * 0.18
    col = col * (1.0 - deepmix[..., None]) + deep[None, None, :] * deepmix[..., None]
    tonal = (fbm(gx + 77.0, gy - 42.0, 190.0, 211.0, 4) - 0.5) * tonal_amp
    tonal += (low - 0.5) * tonal_amp
    col = col + tonal[..., None]
    gray = (col[..., 0] * 0.299 + col[..., 1] * 0.587 + col[..., 2] * 0.114)[..., None]
    return np.clip(col * 0.82 + gray * 0.18, 0.0, 255.0).astype(np.float32)


def overlay_mask(rgb: np.ndarray, overlays: list[tuple[np.ndarray, tuple[int, int, int], float]]) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    for mask, color, alpha in overlays:
        out[mask] = out[mask] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def detail_to_uint8(detail: np.ndarray, mask: np.ndarray) -> np.ndarray:
    arr = np.zeros(detail.shape, dtype=np.float32) + 127.0
    arr[mask] = (detail[mask] * 0.5 + 0.5) * 255.0
    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def height_to_uint16(height: np.ndarray, valid: np.ndarray, lo: float, hi: float) -> np.ndarray:
    out = np.zeros(height.shape, dtype=np.uint16)
    scale = np.clip((height - float(lo)) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    out[valid] = np.round(scale[valid] * 65535.0).astype(np.uint16)
    return out


def build_water_height_residual(
    sea_detail: np.ndarray,
    river_detail: np.ndarray,
    boundary: np.ndarray,
    river_core: np.ndarray,
    *,
    base_height_m: float,
    sea_amp_m: float,
    river_amp_m: float,
    edge_fade_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    water = boundary | river_core
    height = np.full(sea_detail.shape, np.nan, dtype=np.float32)
    residual = np.zeros(sea_detail.shape, dtype=np.float32)
    if edge_fade_px > 0:
        fade = cv2.distanceTransform(water.astype("uint8"), cv2.DIST_L2, 5).astype(np.float32)
        fade = np.clip(fade / float(edge_fade_px), 0.0, 1.0)
        fade = fade * fade * (3.0 - 2.0 * fade)
    else:
        fade = water.astype(np.float32)

    sea_residual = masked_gaussian(sea_detail, boundary, 1.4) * float(sea_amp_m)
    river_residual = masked_gaussian(river_detail, river_core, 1.0) * float(river_amp_m)
    residual[boundary] = sea_residual[boundary]
    residual[river_core] = river_residual[river_core]
    residual *= fade
    residual[water] -= float(np.nanmean(residual[water]))
    height[water] = float(base_height_m) + residual[water]
    return height, residual, water


def label(canvas: Image.Image, xy: tuple[int, int], text: str, font: ImageFont.ImageFont) -> None:
    draw = ImageDraw.Draw(canvas)
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    draw.rectangle((bbox[0] - 4, bbox[1] - 3, bbox[2] + 4, bbox[3] + 3), fill=(255, 255, 255))
    draw.text((x, y), text, fill=(20, 20, 20), font=font)


def resize_panel(image: Image.Image, size: int) -> Image.Image:
    return image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def main() -> None:
    args = parse_args()
    base = Path(args.base_dir)
    pair_name = f"pair{args.pair_index:02d}_2k"
    asset_root = (
        Path(args.asset_dir)
        if args.asset_dir
        else STAGE1_WATER_MATERIAL_DIR / "procedural_water_prefill_pair01_2k_texture_asset_v3"
    )
    asset_dir = asset_root / "assets"
    v4_dir = (
        Path(args.v4_dir)
        if args.v4_dir
        else STAGE1_WATER_MATERIAL_DIR / "procedural_water_prefill_pair01_2k_texture_asset_v4_lighter_river_silt"
    )
    outdir = (
        Path(args.outdir)
        if args.outdir
        else STAGE1_WATER_MATERIAL_DIR / "procedural_water_prefill_pair01_2k_texture_asset_v8_midband_river"
    )
    review_dir = ensure_dir(outdir / "review")
    stage1 = Path(args.stage1_water_dir)

    pairs = json.loads((base / "tables/selected_pairs.json").read_text(encoding="utf-8"))["pairs"]
    win = pairs[args.pair_index]["window_2k"]
    x0, y0, x1, y1 = [int(win[key]) for key in ("x0", "y0", "x1", "y1")]
    box = (x0, y0, x1, y1)
    width = x1 - x0
    height = y1 - y0

    rgb = np.asarray(Image.open(base / "crops" / f"{pair_name}_rgb.png").convert("RGB")).astype(np.float32)
    boundary = load_mask(stage1 / "mask/boundary_outside_mask.png", box)
    river_core = load_mask(stage1 / "mask/river_mask_eroded_core.png", box)
    river_edge = load_mask(stage1 / "mask/river_edge_band_invalid.png", box)
    stage1_invalid = load_mask(stage1 / "mask/stage1_invalid_mask.png", box)
    water_target = boundary | river_core
    red_target = stage1_invalid & ~water_target

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    gx = xx + x0
    gy = yy + y0

    height_tex = np.asarray(Image.open(asset_dir / "water_height.png").convert("L"), dtype=np.float32) / 255.0
    normal_tex = np.asarray(Image.open(asset_dir / "water_normal.png").convert("RGB"), dtype=np.float32) / 255.0
    normal_xy = (normal_tex[..., :2] - 0.5) * 2.0
    normal_scalar = 0.55 * normal_xy[..., 0] + 0.45 * normal_xy[..., 1]
    height_hp = height_tex - cv2.GaussianBlur(height_tex, (0, 0), 10)
    asset_detail = 0.55 * height_hp + 0.45 * normal_scalar
    asset_detail = (asset_detail - asset_detail.mean()) / (asset_detail.std() + 1e-6)
    river_asset_detail = bandlimited_detail_texture(
        asset_detail,
        downsample_size=args.river_texture_downsample,
        smooth_sigma=args.river_asset_smooth_sigma,
        remove_sigma=args.river_asset_remove_sigma,
    )

    sea = sea_base(gx, gy, boundary)
    sea_detail = legacy_texture_detail(
        asset_detail,
        gx,
        gy,
        boundary,
        theta=17.0,
        base_scale=360.0,
        stretch=1.15,
        warp_amp=115.0,
        seed=300.0,
    )
    sea_img = np.clip(sea + sea_detail[..., None] * 4.2, 0.0, 255.0).astype(np.uint8)

    river_detail_legacy = 0.72 * legacy_texture_detail(
        asset_detail,
        gx,
        gy,
        river_core,
        theta=18.0,
        base_scale=92.0,
        stretch=2.15,
        warp_amp=34.0,
        seed=400.0,
    ) + 0.28 * legacy_texture_detail(
        asset_detail,
        gx,
        gy,
        river_core,
        theta=-34.0,
        base_scale=138.0,
        stretch=1.05,
        warp_amp=28.0,
        seed=430.0,
    )
    river_texture_detail = 0.70 * warped_texture_detail(
        river_asset_detail,
        gx,
        gy,
        river_core,
        theta=17.0,
        base_scale=520.0,
        stretch=1.34,
        warp_amp=145.0,
        angle_jitter=26.0,
        stretch_jitter=0.34,
        seed=500.0,
        fine_warp_weight=args.river_fine_warp_weight,
        cross_detail_weight=args.river_cross_detail_weight,
        pre_normalize_smooth_sigma=args.river_pre_normalize_smooth_sigma,
    ) + 0.30 * warped_texture_detail(
        river_asset_detail,
        gx,
        gy,
        river_core,
        theta=-43.0,
        base_scale=820.0,
        stretch=0.92,
        warp_amp=165.0,
        angle_jitter=32.0,
        stretch_jitter=0.28,
        seed=620.0,
        fine_warp_weight=args.river_fine_warp_weight,
        cross_detail_weight=args.river_cross_detail_weight,
        pre_normalize_smooth_sigma=args.river_pre_normalize_smooth_sigma,
    )
    river_wave_detail = 0.58 * broad_wave_detail(
        gx,
        gy,
        river_core,
        theta=16.0,
        stretch=1.22,
        warp_amp=150.0,
        angle_jitter=24.0,
        seed=730.0,
    ) + 0.42 * broad_wave_detail(
        gx,
        gy,
        river_core,
        theta=-37.0,
        stretch=0.86,
        warp_amp=170.0,
        angle_jitter=28.0,
        seed=820.0,
    )
    river_detail_warped = 0.74 * river_texture_detail + 0.26 * river_wave_detail
    river_detail_warped = normalize_detail(river_detail_warped, river_core)
    river_detail_warped = masked_gaussian(river_detail_warped, river_core, args.river_post_smooth_sigma)
    river_detail_warped = normalize_detail(river_detail_warped, river_core) * args.river_detail_contrast

    detail_legacy_path = outdir / f"{pair_name}_river_detail_v4_legacy_field.png"
    detail_texture_path = outdir / f"{pair_name}_river_detail_v8_midband_texture_field.png"
    detail_wave_path = outdir / f"{pair_name}_river_detail_v8_broad_wave_field.png"
    detail_warped_path = outdir / f"{pair_name}_river_detail_v8_midband_field.png"
    Image.fromarray(detail_to_uint8(river_detail_legacy, river_core), mode="L").save(detail_legacy_path)
    Image.fromarray(detail_to_uint8(normalize_detail(river_texture_detail, river_core), river_core), mode="L").save(detail_texture_path)
    Image.fromarray(detail_to_uint8(normalize_detail(river_wave_detail, river_core), river_core), mode="L").save(detail_wave_path)
    Image.fromarray(detail_to_uint8(river_detail_warped, river_core), mode="L").save(detail_warped_path)

    variants = {
        "lighter_silt_midband": {
            "shore_rgb": [99, 116, 112],
            "shore_width": 22.0,
            "tonal_amp": 3.6,
            "river_amp": 3.8,
            "chroma": [0.11, 0.24, 0.32],
        },
        "cooler_lighter_midband": {
            "shore_rgb": [92, 113, 114],
            "shore_width": 20.0,
            "tonal_amp": 3.1,
            "river_amp": 3.8,
            "chroma": [0.11, 0.24, 0.32],
        },
        "minimal_silt_midband": {
            "shore_rgb": [86, 108, 113],
            "shore_width": 18.0,
            "tonal_amp": 2.8,
            "river_amp": 3.3,
            "chroma": [0.09, 0.20, 0.28],
        },
    }

    outputs: dict[str, dict[str, str]] = {}
    variant_images: dict[str, dict[str, np.ndarray]] = {}
    for name, cfg in variants.items():
        filled = rgb.astype(np.uint8).copy()
        rb = river_base(
            gx,
            gy,
            river_core,
            cfg["shore_rgb"],
            cfg["shore_width"],
            cfg["tonal_amp"],
        )
        rd = river_detail_warped
        chroma_scale = np.array(cfg["chroma"], dtype=np.float32)
        chroma = rd[..., None] * chroma_scale[None, None, :]
        river = np.clip(rb + rd[..., None] * cfg["river_amp"] + chroma, 0.0, 255.0).astype(np.uint8)
        filled[boundary] = sea_img[boundary]
        filled[river_core] = river[river_core]
        red = filled.copy()
        red[red_target] = [255, 0, 0]
        water_only = np.full_like(filled, 235, dtype=np.uint8)
        water_only[boundary] = sea_img[boundary]
        water_only[river_core] = river[river_core]

        prefill = outdir / f"{pair_name}_water_asset_texture_{name}.png"
        prefill_red = outdir / f"{pair_name}_water_asset_texture_{name}_other_invalid_red.png"
        only = outdir / f"{pair_name}_water_asset_texture_only_{name}.png"
        Image.fromarray(filled).save(prefill)
        Image.fromarray(red).save(prefill_red)
        Image.fromarray(water_only).save(only)
        variant_images[name] = {
            "prefill": filled,
            "prefill_other_invalid_red": red,
            "water_only": water_only,
        }
        outputs[name] = {
            "prefill": str(prefill),
            "prefill_other_invalid_red": str(prefill_red),
            "water_only": str(only),
        }

    selected_variant = str(args.selected_variant)
    if selected_variant not in outputs:
        raise ValueError(f"selected variant {selected_variant!r} not in variants: {sorted(outputs)}")
    selected_dir = ensure_dir(outdir / "selected")
    selected_prefill = selected_dir / f"{pair_name}_water_asset_texture_selected_{selected_variant}.png"
    selected_prefill_red = selected_dir / f"{pair_name}_water_asset_texture_selected_{selected_variant}_other_invalid_red.png"
    selected_water_only = selected_dir / f"{pair_name}_water_asset_texture_only_selected_{selected_variant}.png"
    Image.fromarray(variant_images[selected_variant]["prefill"]).save(selected_prefill)
    Image.fromarray(variant_images[selected_variant]["prefill_other_invalid_red"]).save(selected_prefill_red)
    Image.fromarray(variant_images[selected_variant]["water_only"]).save(selected_water_only)

    water_height, water_residual, water_height_valid = build_water_height_residual(
        sea_detail,
        river_detail_warped,
        boundary,
        river_core,
        base_height_m=args.water_base_height_m,
        sea_amp_m=args.sea_height_residual_amp_m,
        river_amp_m=args.river_height_residual_amp_m,
        edge_fade_px=args.height_residual_edge_fade_px,
    )
    selected_height_npy = selected_dir / f"{pair_name}_selected_{selected_variant}_water_height_residual_m.npy"
    selected_residual_npy = selected_dir / f"{pair_name}_selected_{selected_variant}_water_height_residual_only_m.npy"
    selected_height_png = selected_dir / f"{pair_name}_selected_{selected_variant}_water_height_residual_vis_u16.png"
    selected_residual_png = selected_dir / f"{pair_name}_selected_{selected_variant}_water_height_residual_only_vis_u16.png"
    np.save(selected_height_npy, water_height.astype(np.float32))
    np.save(selected_residual_npy, water_residual.astype(np.float32))
    height_lo = float(args.water_base_height_m - max(args.sea_height_residual_amp_m, args.river_height_residual_amp_m) * 1.35)
    height_hi = float(args.water_base_height_m + max(args.sea_height_residual_amp_m, args.river_height_residual_amp_m) * 1.35)
    Image.fromarray(height_to_uint16(water_height, water_height_valid, height_lo, height_hi)).save(selected_height_png)
    residual_lo = -max(args.sea_height_residual_amp_m, args.river_height_residual_amp_m) * 1.35
    residual_hi = max(args.sea_height_residual_amp_m, args.river_height_residual_amp_m) * 1.35
    Image.fromarray(height_to_uint16(water_residual, water_height_valid, residual_lo, residual_hi)).save(selected_residual_png)

    mask_overlay = overlay_mask(
        rgb.astype(np.uint8),
        [
            (boundary, (0, 120, 255), 0.52),
            (river_core, (0, 255, 120), 0.62),
            (river_edge, (255, 0, 255), 0.72),
            (red_target & ~river_edge, (255, 0, 0), 0.52),
        ],
    )

    river_y, river_x = np.nonzero(river_core | river_edge)
    cx = int(np.median(river_x))
    cy = int(np.median(river_y))
    half = 330
    zoom_box = (max(0, cx - half), max(0, cy - half), min(width, cx + half), min(height, cy + half))

    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        label_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        title_font = label_font = ImageFont.load_default()

    def open_rgb(path: Path | str) -> Image.Image:
        return Image.open(path).convert("RGB")

    def crop(image: Image.Image) -> Image.Image:
        return image.crop(zoom_box)

    panel = int(args.preview_panel)
    pad = 18
    cols = 4
    rows = 3
    canvas = Image.new("RGB", (pad + cols * (panel + pad), 64 + rows * (panel + 50) + pad), (245, 245, 245))
    ImageDraw.Draw(canvas).text(
        (pad, 18),
        "pair01_2k water v8: mid-band river texture, stronger than v7",
        fill=(20, 20, 20),
        font=title_font,
    )

    v4_ref = v4_dir / f"{pair_name}_water_asset_texture_lighter_silt_other_invalid_red.png"
    v4_ref_only = v4_dir / f"{pair_name}_water_asset_texture_only_lighter_silt.png"
    items: list[tuple[Image.Image, str]] = [
        (Image.fromarray(mask_overlay), "masks"),
        (open_rgb(v4_ref), "v4 lighter_silt ref"),
        (open_rgb(outputs["lighter_silt_midband"]["prefill_other_invalid_red"]), "v8 lighter midband"),
        (open_rgb(outputs["minimal_silt_midband"]["prefill_other_invalid_red"]), "v8 minimal midband"),
        (crop(open_rgb(v4_ref)), "river zoom v4 ref"),
        (crop(open_rgb(outputs["lighter_silt_midband"]["prefill_other_invalid_red"])), "river zoom v8 lighter"),
        (crop(open_rgb(outputs["cooler_lighter_midband"]["prefill_other_invalid_red"])), "river zoom v8 cooler"),
        (crop(open_rgb(outputs["minimal_silt_midband"]["prefill_other_invalid_red"])), "river zoom v8 minimal"),
        (crop(open_rgb(v4_ref_only)), "water-only zoom v4"),
        (crop(open_rgb(outputs["lighter_silt_midband"]["water_only"])), "water-only zoom v8 lighter"),
        (crop(Image.fromarray(detail_to_uint8(river_detail_legacy, river_core)).convert("RGB")), "detail field v4"),
        (crop(Image.fromarray(detail_to_uint8(river_detail_warped, river_core)).convert("RGB")), "detail field v8 midband"),
    ]
    for index, (image, text) in enumerate(items):
        px = pad + (index % cols) * (panel + pad)
        py = 64 + (index // cols) * (panel + 50)
        canvas.paste(resize_panel(image, panel), (px, py))
        label(canvas, (px + 8, py + 8), text, label_font)

    review_path = review_dir / f"{pair_name}_water_asset_texture_v8_midband_river_review.png"
    canvas.save(review_path, quality=95)

    summary = {
        "version_label": args.version_label,
        "target_definition": "water fills boundary_outside OR river_eroded_core; river_edge remains invalid/red",
        "change_from_v4": (
            "v4 sea and river color palettes are preserved; river detail replaces the dense legacy field with "
            "band-limited, mid-frequency warped texture and broad wave structure"
        ),
        "change_from_v7": (
            "restores mid-frequency texture and stronger river visibility while keeping the high-frequency random "
            "source filtered; texture sampling scale is lower than v7 but still much larger than v5/v6"
        ),
        "river_smoothing_params": {
            "fine_warp_weight": args.river_fine_warp_weight,
            "cross_detail_weight": args.river_cross_detail_weight,
            "pre_normalize_smooth_sigma": args.river_pre_normalize_smooth_sigma,
            "post_smooth_sigma": args.river_post_smooth_sigma,
            "detail_contrast": args.river_detail_contrast,
            "texture_downsample": args.river_texture_downsample,
            "asset_smooth_sigma": args.river_asset_smooth_sigma,
            "asset_remove_sigma": args.river_asset_remove_sigma,
        },
        "selected_variant": {
            "name": selected_variant,
            "prefill": str(selected_prefill),
            "prefill_other_invalid_red": str(selected_prefill_red),
            "water_only": str(selected_water_only),
        },
        "height_residual": {
            "policy": (
                "pair-local water height remains centered at the original fixed water height, with a small signed "
                "residual derived from the selected v8 material detail; boundary outside and eroded river core are "
                "valid water, river edge remains invalid/NaN"
            ),
            "base_height_m": args.water_base_height_m,
            "sea_residual_amp_m": args.sea_height_residual_amp_m,
            "river_residual_amp_m": args.river_height_residual_amp_m,
            "edge_fade_px": args.height_residual_edge_fade_px,
            "valid_mask": "boundary_outside OR river_eroded_core",
            "height_npy": str(selected_height_npy),
            "residual_npy": str(selected_residual_npy),
            "height_vis_u16_png": str(selected_height_png),
            "residual_vis_u16_png": str(selected_residual_png),
            "valid_pixels": int(water_height_valid.sum()),
            "height_stats_m": {
                "min": float(np.nanmin(water_height)),
                "max": float(np.nanmax(water_height)),
                "mean": float(np.nanmean(water_height)),
                "std": float(np.nanstd(water_height)),
            },
            "residual_stats_m": {
                "min": float(np.nanmin(water_residual[water_height_valid])),
                "max": float(np.nanmax(water_residual[water_height_valid])),
                "mean": float(np.nanmean(water_residual[water_height_valid])),
                "std": float(np.nanstd(water_residual[water_height_valid])),
            },
        },
        "inputs": {
            "base_dir": str(base),
            "stage1_water_dir": str(stage1),
            "asset_dir": str(asset_dir),
            "v4_reference_dir": str(v4_dir),
            "pair_index": args.pair_index,
            "global_xyxy": [x0, y0, x1, y1],
        },
        "outputs": outputs,
        "debug": {
            "river_detail_v4_legacy_field": str(detail_legacy_path),
            "river_detail_v8_midband_texture_field": str(detail_texture_path),
            "river_detail_v8_broad_wave_field": str(detail_wave_path),
            "river_detail_v8_midband_field": str(detail_warped_path),
        },
        "review": str(review_path),
        "river_zoom_box_xyxy_local": list(map(int, zoom_box)),
    }
    save_json(outdir / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
