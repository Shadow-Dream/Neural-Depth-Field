from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path("/file/share/data_jyz/uav")
WORKSPACE = ROOT / "generation_workspace"
DEFAULT_ASSET_DIR = WORKSPACE / "assets/water/v8_midband_minimal"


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


def bandlimited_detail_texture(
    detail: np.ndarray,
    *,
    downsample_size: int = 128,
    smooth_sigma: float = 2.0,
    remove_sigma: float = 36.0,
) -> np.ndarray:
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
    fine_warp_weight: float = 0.025,
    cross_detail_weight: float = 0.0,
    pre_normalize_smooth_sigma: float = 0.90,
) -> np.ndarray:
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


def river_base_minimal(
    gx: np.ndarray,
    gy: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    dist = cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5).astype(np.float32)
    t = np.clip(dist / 18.0, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    shore = np.array([86, 108, 113], np.float32)
    mid = np.array([70, 101, 112], np.float32)
    deep = np.array([54, 83, 98], np.float32)
    low = fbm(gx, gy, 360.0, 201.0, 4)
    col = shore[None, None, :] * (1.0 - t[..., None]) + mid[None, None, :] * t[..., None]
    deepmix = np.clip((low - 0.50) / 0.50, 0.0, 1.0) * 0.18
    col = col * (1.0 - deepmix[..., None]) + deep[None, None, :] * deepmix[..., None]
    tonal = (fbm(gx + 77.0, gy - 42.0, 190.0, 211.0, 4) - 0.5) * 2.8
    tonal += (low - 0.5) * 2.8
    col = col + tonal[..., None]
    gray = (col[..., 0] * 0.299 + col[..., 1] * 0.587 + col[..., 2] * 0.114)[..., None]
    return np.clip(col * 0.82 + gray * 0.18, 0.0, 255.0).astype(np.float32)


class WaterMaterialV8:
    def __init__(
        self,
        asset_dir: Path | str = DEFAULT_ASSET_DIR,
        *,
        water_base_height_m: float = 3.1,
        sea_height_residual_amp_m: float = 0.035,
        river_height_residual_amp_m: float = 0.065,
        height_residual_edge_fade_px: float = 16.0,
    ) -> None:
        self.asset_dir = Path(asset_dir)
        self.water_base_height_m = float(water_base_height_m)
        self.sea_height_residual_amp_m = float(sea_height_residual_amp_m)
        self.river_height_residual_amp_m = float(river_height_residual_amp_m)
        self.height_residual_edge_fade_px = float(height_residual_edge_fade_px)
        self.asset_detail = self._load_asset_detail()
        self.river_asset_detail = bandlimited_detail_texture(self.asset_detail)

    def _load_asset_detail(self) -> np.ndarray:
        height_tex = np.asarray(Image.open(self.asset_dir / "water_height.png").convert("L"), dtype=np.float32) / 255.0
        normal_tex = np.asarray(Image.open(self.asset_dir / "water_normal.png").convert("RGB"), dtype=np.float32) / 255.0
        normal_xy = (normal_tex[..., :2] - 0.5) * 2.0
        normal_scalar = 0.55 * normal_xy[..., 0] + 0.45 * normal_xy[..., 1]
        height_hp = height_tex - cv2.GaussianBlur(height_tex, (0, 0), 10)
        asset_detail = 0.55 * height_hp + 0.45 * normal_scalar
        return ((asset_detail - asset_detail.mean()) / (asset_detail.std() + 1e-6)).astype(np.float32)

    def make_tile(
        self,
        gx: np.ndarray,
        gy: np.ndarray,
        boundary: np.ndarray,
        river_core: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        water_rgb = np.zeros((*boundary.shape, 3), dtype=np.uint8)
        sea_detail = np.zeros(boundary.shape, dtype=np.float32)
        river_detail = np.zeros(boundary.shape, dtype=np.float32)

        if np.any(boundary):
            sea = sea_base(gx, gy, boundary)
            sea_detail = legacy_texture_detail(
                self.asset_detail,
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
            water_rgb[boundary] = sea_img[boundary]

        if np.any(river_core):
            river_texture_detail = 0.70 * warped_texture_detail(
                self.river_asset_detail,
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
            ) + 0.30 * warped_texture_detail(
                self.river_asset_detail,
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
            river_detail = 0.74 * river_texture_detail + 0.26 * river_wave_detail
            river_detail = normalize_detail(river_detail, river_core)
            river_detail = masked_gaussian(river_detail, river_core, 0.72)
            river_detail = normalize_detail(river_detail, river_core) * 0.68

            river = river_base_minimal(gx, gy, river_core)
            river = river + river_detail[..., None] * 3.3
            river = river + river_detail[..., None] * np.array([0.09, 0.20, 0.28], dtype=np.float32)
            river_img = np.clip(river, 0.0, 255.0).astype(np.uint8)
            water_rgb[river_core] = river_img[river_core]

        water = boundary | river_core
        height = np.full(boundary.shape, np.nan, dtype=np.float32)
        residual = np.zeros(boundary.shape, dtype=np.float32)
        if self.height_residual_edge_fade_px > 0:
            fade = cv2.distanceTransform(water.astype("uint8"), cv2.DIST_L2, 5).astype(np.float32)
            fade = np.clip(fade / self.height_residual_edge_fade_px, 0.0, 1.0)
            fade = fade * fade * (3.0 - 2.0 * fade)
        else:
            fade = water.astype(np.float32)

        sea_residual = masked_gaussian(sea_detail, boundary, 1.4) * self.sea_height_residual_amp_m
        river_residual = masked_gaussian(river_detail, river_core, 1.0) * self.river_height_residual_amp_m
        residual[boundary] = sea_residual[boundary]
        residual[river_core] = river_residual[river_core]
        residual *= fade
        if np.any(water):
            residual[water] -= float(np.nanmean(residual[water]))
        height[water] = self.water_base_height_m + residual[water]
        return water_rgb, height, residual


def material_metadata() -> dict:
    return {
        "name": "v8_midband_minimal_silt",
        "asset_dir": str(DEFAULT_ASSET_DIR),
        "source_experiment": (
            "outputs/birmingham/stage1/water_material_pair01_2k_experiments_v1/"
            "procedural_water_prefill_pair01_2k_texture_asset_v8_midband_river"
        ),
        "rgb_policy": "v8 minimal_silt_midband: band-limited mid-frequency river material and v4 sea palette",
        "height_policy": "base 3.1m water height plus low-amplitude material-synchronized residual; river edge remains NaN",
        "params": {
            "river_texture_downsample": 128,
            "river_asset_smooth_sigma": 2.0,
            "river_asset_remove_sigma": 36.0,
            "river_detail_contrast": 0.68,
            "sea_height_residual_amp_m": 0.035,
            "river_height_residual_amp_m": 0.065,
            "height_residual_edge_fade_px": 16.0,
        },
    }
