#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("/data/data_jyz/uav/generation_workspace")
OUT = ROOT / "outputs/birmingham/stage3/79_win0356_teaser_clean_v1"
REPORT_OUT = ROOT / "report/figures/teaser"

# Truly raw global canvas before later river/sea/land completion writeback.
RAW_GLOBAL_RGB = ROOT / "outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/rgb/stage1_rgb_canvas.png"
RAW_GLOBAL_DEPTH = ROOT / "outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/height/stage1_height_canvas.npy"

DONE_GLOBAL_RGB = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
DONE_GLOBAL_DEPTH = ROOT / "outputs/birmingham/stage3/68_d2_fixed_window_true_invalid_completion_clean_v1/height/stage3_d2_fixed_window_completed_height_m.npy"

WIN0356_RGB_INPUT = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/01_initial_input_win0356_v1/win0356_rgb_initial_input.png"
WIN0356_DEPTH_INPUT = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/01_initial_input_win0356_v1/win0356_height_initial_input.npy"
WIN0356_INVALID_MASK = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/01_initial_input_win0356_v1/win0356_height_invalid_mask_initial_input.png"

WIN0356_RGB_DONE = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/02_nb2_superres_win0356_v1/outputs/4k_jpg_p01_reference_locked/win0356_nb2_4k_jpg_p01_reference_locked_00.png"
WIN0356_DEPTH_DONE = ROOT / "outputs/birmingham/stage3/70_win0356_blank_canvas_center_writeback_v1/height/win0356_blank_canvas_center_writeback_height_4096.npy"

POINTCLOUD_VIEWS = ROOT / "outputs/birmingham/stage3/74_win0356_render_e60_direct_8views_v1"

WIN_BOX = (6400, 512, 7424, 1536)
CROP_1024 = (128, 512, 512, 896)
CROP_4K = tuple(v * 4 for v in CROP_1024)

BG = (248, 250, 252)
CARD = (255, 255, 255)
TEXT = (15, 23, 42)
MUTED = (71, 85, 105)
BORDER = (218, 223, 232)
GOLD = (242, 176, 53)
MAGENTA = (216, 27, 96)

Image.MAX_IMAGE_PIXELS = None


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        p = Path(path)
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def colorize_height(height: np.ndarray, valid: np.ndarray, *, invalid_rgb=(244, 114, 182)) -> np.ndarray:
    vals = height[valid & np.isfinite(height)]
    if vals.size == 0:
        lo, hi = 0.0, 1.0
    else:
        lo, hi = np.percentile(vals, [1, 99])
        if hi <= lo:
            hi = lo + 1.0
    norm = np.zeros(height.shape, dtype=np.float32)
    ok = valid & np.isfinite(height)
    norm[ok] = np.clip((height[ok] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8)
    vis = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    vis = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    vis[~ok] = np.array(invalid_rgb, dtype=np.uint8)
    return vis


def draw_rect(img: np.ndarray, box: tuple[int, int, int, int], color: tuple[int, int, int], width: int) -> np.ndarray:
    out = img.copy()
    x0, y0, x1, y1 = box
    cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), color, width, lineType=cv2.LINE_AA)
    return out


def overlay_mask(img: np.ndarray, mask: np.ndarray, color=(244, 114, 182), alpha: float = 0.48) -> np.ndarray:
    out = img.astype(np.float32).copy()
    out[mask] = out[mask] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def rounded_mask(size: tuple[int, int], radius: int) -> Image.Image:
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    d.rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius=radius, fill=255)
    return m


def paste_rounded(canvas: Image.Image, img: Image.Image, xy: tuple[int, int], radius: int = 16) -> None:
    mask = rounded_mask(img.size, radius)
    canvas.paste(img, xy, mask)


def fit_image(arr: np.ndarray, width: int) -> Image.Image:
    im = Image.fromarray(arr).convert("RGB")
    scale = width / float(im.width)
    im = im.resize((width, int(round(im.height * scale))), Image.Resampling.LANCZOS)
    return im


def make_tile(arr: np.ndarray, label: str, width: int, *, header: int = 32) -> Image.Image:
    im = fit_image(arr, width)
    tile = Image.new("RGB", (im.width, im.height + header), CARD)
    draw = ImageDraw.Draw(tile)
    draw.rounded_rectangle((0, 0, tile.width - 1, tile.height - 1), radius=18, fill=CARD, outline=BORDER, width=2)
    draw.text((12, 8), label, font=font(18, bold=True), fill=TEXT)
    paste_rounded(tile, im, (10, header), radius=12)
    return tile


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.mkdir(parents=True, exist_ok=True)

    raw_global_rgb = np.asarray(Image.open(RAW_GLOBAL_RGB).convert("RGB"), dtype=np.uint8)
    raw_global_depth = np.load(RAW_GLOBAL_DEPTH).astype(np.float32)
    done_global_rgb = np.asarray(Image.open(DONE_GLOBAL_RGB).convert("RGB"), dtype=np.uint8)
    done_global_depth = np.load(DONE_GLOBAL_DEPTH).astype(np.float32)

    rgb_in = np.asarray(Image.open(WIN0356_RGB_INPUT).convert("RGB"), dtype=np.uint8)
    depth_in = np.load(WIN0356_DEPTH_INPUT).astype(np.float32)
    invalid_in = np.asarray(Image.open(WIN0356_INVALID_MASK).convert("L")) > 127
    rgb_done = np.asarray(Image.open(WIN0356_RGB_DONE).convert("RGB"), dtype=np.uint8)
    depth_done = np.load(WIN0356_DEPTH_DONE).astype(np.float32)

    gx0, gy0, gx1, gy1 = WIN_BOX
    cx0, cy0, cx1, cy1 = CROP_1024
    crop_global = (gx0 + cx0, gy0 + cy0, gx0 + cx1, gy0 + cy1)

    raw_global_rgb_vis = draw_rect(draw_rect(raw_global_rgb, WIN_BOX, GOLD, 6), crop_global, MAGENTA, 4)
    raw_global_depth_vis = draw_rect(
        draw_rect(colorize_height(raw_global_depth, np.isfinite(raw_global_depth) & (raw_global_depth > 1.0e-6)), WIN_BOX, GOLD, 6),
        crop_global,
        MAGENTA,
        4,
    )
    done_global_rgb_vis = draw_rect(draw_rect(done_global_rgb, WIN_BOX, GOLD, 6), crop_global, MAGENTA, 4)
    done_global_depth_vis = draw_rect(
        draw_rect(colorize_height(done_global_depth, np.isfinite(done_global_depth) & (done_global_depth > 1.0e-6)), WIN_BOX, GOLD, 6),
        crop_global,
        MAGENTA,
        4,
    )

    rgb_in_window = draw_rect(overlay_mask(rgb_in, invalid_in), CROP_1024, GOLD, 6)
    depth_in_window = draw_rect(colorize_height(depth_in, ~invalid_in), CROP_1024, GOLD, 6)
    rgb_done_window = draw_rect(rgb_done, CROP_4K, GOLD, 10)
    depth_done_vis = colorize_height(depth_done, np.isfinite(depth_done) & (depth_done > 1.0e-6))
    depth_done_window = draw_rect(depth_done_vis, CROP_4K, GOLD, 10)

    rgb_in_crop = np.repeat(np.repeat(rgb_in[cy0:cy1, cx0:cx1], 4, axis=0), 4, axis=1)
    rgb_in_crop = overlay_mask(rgb_in_crop, np.repeat(np.repeat(invalid_in[cy0:cy1, cx0:cx1], 4, axis=0), 4, axis=1))
    depth_in_crop = np.repeat(np.repeat(colorize_height(depth_in, ~invalid_in)[cy0:cy1, cx0:cx1], 4, axis=0), 4, axis=1)
    rgb_done_crop = rgb_done[CROP_4K[1]:CROP_4K[3], CROP_4K[0]:CROP_4K[2]]
    depth_done_crop = depth_done_vis[CROP_4K[1]:CROP_4K[3], CROP_4K[0]:CROP_4K[2]]

    col_w = 380
    left_tiles = [
        make_tile(raw_global_rgb_vis, "Global", col_w),
        make_tile(rgb_in_window, "Window", col_w),
        make_tile(rgb_in_crop, "Detail", col_w),
        make_tile(done_global_rgb_vis, "Global", col_w),
        make_tile(rgb_done_window, "Window", col_w),
        make_tile(rgb_done_crop, "Detail", col_w),
        make_tile(raw_global_depth_vis, "Global", col_w),
        make_tile(depth_in_window, "Window", col_w),
        make_tile(depth_in_crop, "Detail", col_w),
        make_tile(done_global_depth_vis, "Global", col_w),
        make_tile(depth_done_window, "Window", col_w),
        make_tile(depth_done_crop, "Detail", col_w),
    ]

    view_w = 430
    right_tiles = []
    for az in (0, 45, 90, 135):
        img = np.asarray(Image.open(POINTCLOUD_VIEWS / f"view_az{az:03d}_e60_direct_rgb.png").convert("RGB"), dtype=np.uint8)
        right_tiles.append(make_tile(img, f"az={az}", view_w))

    gap = 16
    left_cols = 3
    left_rows = 4
    left_w = left_cols * col_w + (left_cols - 1) * gap
    left_h = left_rows * left_tiles[0].height + (left_rows - 1) * gap
    right_cols = 2
    right_rows = 2
    right_w = right_cols * view_w + (right_cols - 1) * gap
    right_h = right_rows * right_tiles[0].height + (right_rows - 1) * gap

    # Force equal visual height by centering the shorter block; right images are larger.
    block_h = max(left_h, right_h)
    header_h = 88
    margin = 36
    gutter = 28
    canvas_w = margin + left_w + gutter + right_w + margin
    canvas_h = margin + header_h + block_h + margin

    canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
    draw = ImageDraw.Draw(canvas)

    left_title = "Observed and completed RGB-D at three scales"
    right_title = "Rendered views of the reconstructed 3D scene"
    draw.text((margin, margin), left_title, font=font(24, bold=True), fill=TEXT)
    draw.text((margin + left_w + gutter, margin), right_title, font=font(24, bold=True), fill=TEXT)

    # Left block
    left_y0 = margin + header_h + (block_h - left_h) // 2
    for idx, tile in enumerate(left_tiles):
        row = idx // left_cols
        col = idx % left_cols
        x = margin + col * (col_w + gap)
        y = left_y0 + row * (tile.height + gap)
        paste_rounded(canvas, tile, (x, y), radius=18)

    # Right block
    right_x0 = margin + left_w + gutter
    right_y0 = margin + header_h + (block_h - right_h) // 2
    for idx, tile in enumerate(right_tiles):
        row = idx // right_cols
        col = idx % right_cols
        x = right_x0 + col * (view_w + gap)
        y = right_y0 + row * (tile.height + gap)
        paste_rounded(canvas, tile, (x, y), radius=18)

    out_path = OUT / "teaser_clean.png"
    report_path = REPORT_OUT / "teaser_clean.png"
    canvas.save(out_path)
    canvas.save(report_path)

    summary = {
        "role": "win0356_teaser_clean",
        "output": str(out_path),
        "report_output": str(report_path),
        "raw_global_rgb": str(RAW_GLOBAL_RGB),
        "raw_global_depth": str(RAW_GLOBAL_DEPTH),
        "window_box_global_xyxy": list(WIN_BOX),
        "crop_box_local_1024_xyxy": list(CROP_1024),
        "crop_box_local_4096_xyxy": list(CROP_4K),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
