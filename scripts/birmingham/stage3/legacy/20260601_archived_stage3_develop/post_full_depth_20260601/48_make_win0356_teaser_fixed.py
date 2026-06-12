#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("/data/data_jyz/uav/generation_workspace")
OUT = ROOT / "outputs/birmingham/stage3/80_win0356_teaser_fixed_v1"
REPORT_OUT = ROOT / "report/figures/teaser"

RAW_RGB = ROOT / "outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/rgb/original_canvas.png"
RAW_HEIGHT = ROOT / "outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/height/height_padded_raw.npy"

DONE_RGB = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/02_nb2_superres_win0356_v1/outputs/4k_jpg_p01_reference_locked/win0356_nb2_4k_jpg_p01_reference_locked_00.png"
DONE_DEPTH = ROOT / "outputs/birmingham/stage3/70_win0356_blank_canvas_center_writeback_v1/height/win0356_blank_canvas_center_writeback_height_4096.npy"

POINTCLOUD_VIEWS = ROOT / "outputs/birmingham/stage3/74_win0356_render_e60_direct_8views_v1"

WIN_BOX = (6400, 512, 7424, 1536)
CROP_1024 = (128, 512, 512, 896)
CROP_GLOBAL = (WIN_BOX[0] + CROP_1024[0], WIN_BOX[1] + CROP_1024[1], WIN_BOX[0] + CROP_1024[2], WIN_BOX[1] + CROP_1024[3])
CROP_4K = tuple(v * 4 for v in CROP_1024)

BG = (248, 250, 252)
CARD = (255, 255, 255)
TEXT = (15, 23, 42)
MUTED = (71, 85, 105)
BORDER = (220, 226, 232)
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


def fit(arr: np.ndarray, width: int) -> Image.Image:
    im = Image.fromarray(arr).convert("RGB")
    scale = width / float(im.width)
    im = im.resize((width, int(round(im.height * scale))), Image.Resampling.LANCZOS)
    return im


def make_tile(arr: np.ndarray, title: str, width: int) -> Image.Image:
    im = fit(arr, width)
    header = 30
    tile = Image.new("RGB", (im.width, im.height + header), CARD)
    d = ImageDraw.Draw(tile)
    d.rounded_rectangle((0, 0, tile.width - 1, tile.height - 1), radius=16, fill=CARD, outline=BORDER, width=2)
    d.text((10, 7), title, font=font(16, bold=True), fill=TEXT)
    tile.paste(im, (8, header))
    return tile


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.mkdir(parents=True, exist_ok=True)

    raw_rgb = np.asarray(Image.open(RAW_RGB).convert("RGB"), dtype=np.uint8)
    raw_h = np.load(RAW_HEIGHT).astype(np.float32)
    raw_valid = np.isfinite(raw_h) & (raw_h > 1e-6)
    raw_depth_vis = colorize_height(raw_h, raw_valid)

    # Global
    raw_global_rgb = draw_rect(draw_rect(raw_rgb, WIN_BOX, GOLD, 6), CROP_GLOBAL, MAGENTA, 4)
    raw_global_depth = draw_rect(draw_rect(raw_depth_vis, WIN_BOX, GOLD, 6), CROP_GLOBAL, MAGENTA, 4)

    # Window from truly raw global
    gx0, gy0, gx1, gy1 = WIN_BOX
    wx0, wy0, wx1, wy1 = CROP_1024
    raw_window_rgb = raw_rgb[gy0:gy1, gx0:gx1]
    raw_window_h = raw_h[gy0:gy1, gx0:gx1]
    raw_window_valid = np.isfinite(raw_window_h) & (raw_window_h > 1e-6)
    raw_window_depth = colorize_height(raw_window_h, raw_window_valid)
    raw_window_rgb = draw_rect(raw_window_rgb, CROP_1024, GOLD, 6)
    raw_window_depth = draw_rect(raw_window_depth, CROP_1024, GOLD, 6)

    # Detail from truly raw global/window
    raw_detail_rgb = np.repeat(np.repeat(raw_rgb[CROP_GLOBAL[1]:CROP_GLOBAL[3], CROP_GLOBAL[0]:CROP_GLOBAL[2]], 4, axis=0), 4, axis=1)
    raw_detail_h = raw_h[CROP_GLOBAL[1]:CROP_GLOBAL[3], CROP_GLOBAL[0]:CROP_GLOBAL[2]]
    raw_detail_depth = np.repeat(np.repeat(colorize_height(raw_detail_h, np.isfinite(raw_detail_h) & (raw_detail_h > 1e-6)), 4, axis=0), 4, axis=1)

    # Completed window / detail / global
    done_rgb_4k = np.asarray(Image.open(DONE_RGB).convert("RGB"), dtype=np.uint8)
    done_h_4k = np.load(DONE_DEPTH).astype(np.float32)
    done_depth_vis = colorize_height(done_h_4k, np.isfinite(done_h_4k) & (done_h_4k > 1e-6))

    done_global_rgb = draw_rect(draw_rect(np.asarray(Image.open(ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png").convert("RGB"), dtype=np.uint8), WIN_BOX, GOLD, 6), CROP_GLOBAL, MAGENTA, 4)
    done_global_depth = draw_rect(draw_rect(colorize_height(np.load(ROOT / "outputs/birmingham/stage3/68_d2_fixed_window_true_invalid_completion_clean_v1/height/stage3_d2_fixed_window_completed_height_m.npy").astype(np.float32), np.isfinite(np.load(ROOT / "outputs/birmingham/stage3/68_d2_fixed_window_true_invalid_completion_clean_v1/height/stage3_d2_fixed_window_completed_height_m.npy").astype(np.float32)) & (np.load(ROOT / "outputs/birmingham/stage3/68_d2_fixed_window_true_invalid_completion_clean_v1/height/stage3_d2_fixed_window_completed_height_m.npy").astype(np.float32) > 1e-6)), WIN_BOX, GOLD, 6), CROP_GLOBAL, MAGENTA, 4)

    done_window_rgb = draw_rect(done_rgb_4k, CROP_4K, GOLD, 10)
    done_window_depth = draw_rect(done_depth_vis, CROP_4K, GOLD, 10)
    done_detail_rgb = done_rgb_4k[CROP_4K[1]:CROP_4K[3], CROP_4K[0]:CROP_4K[2]]
    done_detail_depth = done_depth_vis[CROP_4K[1]:CROP_4K[3], CROP_4K[0]:CROP_4K[2]]

    # Layout
    left_label_w = 110
    tile_w = 290
    left_gap_x = 14
    left_gap_y = 14
    left_rows = []
    left_rows.append([
        make_tile(raw_global_rgb, "Observed RGB", tile_w),
        make_tile(raw_global_depth, "Observed Depth", tile_w),
        make_tile(done_global_rgb, "Completed RGB", tile_w),
        make_tile(done_global_depth, "Completed Depth", tile_w),
    ])
    left_rows.append([
        make_tile(raw_window_rgb, "Observed RGB", tile_w),
        make_tile(raw_window_depth, "Observed Depth", tile_w),
        make_tile(done_window_rgb, "Completed RGB", tile_w),
        make_tile(done_window_depth, "Completed Depth", tile_w),
    ])
    left_rows.append([
        make_tile(raw_detail_rgb, "Observed RGB", tile_w),
        make_tile(raw_detail_depth, "Observed Depth", tile_w),
        make_tile(done_detail_rgb, "Completed RGB", tile_w),
        make_tile(done_detail_depth, "Completed Depth", tile_w),
    ])

    row_hs = [max(tile.height for tile in row) for row in left_rows]
    left_content_h = sum(row_hs) + left_gap_y * (len(left_rows) - 1)
    left_content_w = left_label_w + 4 * tile_w + 3 * left_gap_x

    view_w = 500
    right_tiles = []
    for az in (0, 45, 90, 135):
        img = np.asarray(Image.open(POINTCLOUD_VIEWS / f"view_az{az:03d}_e60_direct_rgb.png").convert("RGB"), dtype=np.uint8)
        right_tiles.append(make_tile(img, f"az={az}", view_w))
    right_gap_x = 16
    right_gap_y = 16
    right_row_h = max(tile.height for tile in right_tiles[:2])
    right_content_h = right_row_h * 2 + right_gap_y
    right_content_w = view_w * 2 + right_gap_x

    block_h = max(left_content_h, right_content_h)
    margin = 36
    header_h = 74
    gutter = 28
    canvas_w = margin + left_content_w + gutter + right_content_w + margin
    canvas_h = margin + header_h + block_h + margin
    canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, margin), "Observed and completed RGB-D at three scales", font=font(22, bold=True), fill=TEXT)
    draw.text((margin + left_content_w + gutter, margin), "Rendered views of the reconstructed 3D scene", font=font(22, bold=True), fill=TEXT)

    left_y0 = margin + header_h + (block_h - left_content_h) // 2
    labels = ["Global", "Window", "Detail"]
    y = left_y0
    for row_idx, row in enumerate(left_rows):
        row_h = row_hs[row_idx]
        d = ImageDraw.Draw(canvas)
        label_bbox = d.textbbox((0, 0), labels[row_idx], font=font(20, bold=True))
        th = label_bbox[3] - label_bbox[1]
        d.text((margin, y + (row_h - th) // 2), labels[row_idx], font=font(20, bold=True), fill=MUTED)
        x = margin + left_label_w
        for tile in row:
            canvas.paste(tile, (x, y))
            x += tile_w + left_gap_x
        y += row_h + left_gap_y

    right_x0 = margin + left_content_w + gutter
    right_y0 = margin + header_h + (block_h - right_content_h) // 2
    for idx, tile in enumerate(right_tiles):
        row = idx // 2
        col = idx % 2
        x = right_x0 + col * (view_w + right_gap_x)
        y = right_y0 + row * (right_row_h + right_gap_y)
        canvas.paste(tile, (x, y))

    out_path = OUT / "teaser_fixed.png"
    report_path = REPORT_OUT / "teaser_fixed.png"
    canvas.save(out_path)
    canvas.save(report_path)

    summary = {
        "role": "win0356_teaser_fixed",
        "output": str(out_path),
        "report_output": str(report_path),
        "raw_global_rgb": str(RAW_RGB),
        "raw_global_height": str(RAW_HEIGHT),
        "window_box_global_xyxy": list(WIN_BOX),
        "crop_box_local_1024_xyxy": list(CROP_1024),
        "crop_box_local_4096_xyxy": list(CROP_4K),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
