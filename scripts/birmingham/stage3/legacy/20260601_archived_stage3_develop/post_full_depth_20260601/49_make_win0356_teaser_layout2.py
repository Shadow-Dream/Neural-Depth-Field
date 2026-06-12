#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("/data/data_jyz/uav/generation_workspace")
OUT = ROOT / "outputs/birmingham/stage3/81_win0356_teaser_layout2_v1"
REPORT_OUT = ROOT / "report/figures/teaser"

RAW_GLOBAL_RGB = ROOT / "outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/rgb/original_canvas.png"
RAW_GLOBAL_HEIGHT = ROOT / "outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/height/height_padded_raw.npy"

DONE_GLOBAL_RGB = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
DONE_GLOBAL_DEPTH = ROOT / "outputs/birmingham/stage3/68_d2_fixed_window_true_invalid_completion_clean_v1/height/stage3_d2_fixed_window_completed_height_m.npy"

DONE_WIN_RGB_4K = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/02_nb2_superres_win0356_v1/outputs/4k_jpg_p01_reference_locked/win0356_nb2_4k_jpg_p01_reference_locked_00.png"
DONE_WIN_DEPTH_4K = ROOT / "outputs/birmingham/stage3/70_win0356_blank_canvas_center_writeback_v1/height/win0356_blank_canvas_center_writeback_height_4096.npy"

POINTCLOUD_VIEWS = ROOT / "outputs/birmingham/stage3/74_win0356_render_e60_direct_8views_v1"

WIN_BOX = (6400, 512, 7424, 1536)
CROP_1024 = (128, 512, 512, 896)
CROP_GLOBAL = (WIN_BOX[0] + CROP_1024[0], WIN_BOX[1] + CROP_1024[1], WIN_BOX[0] + CROP_1024[2], WIN_BOX[1] + CROP_1024[3])
CROP_4K = tuple(v * 4 for v in CROP_1024)

Image.MAX_IMAGE_PIXELS = None

WHITE = (255, 255, 255)
TEXT = (20, 24, 31)
MUTED = (90, 98, 108)
BORDER = (208, 213, 221)
GOLD = (234, 179, 8)
MAGENTA = (219, 39, 119)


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


def colorize_height(height: np.ndarray, valid: np.ndarray, invalid_rgb=(244, 114, 182)) -> np.ndarray:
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


def annotate_boxes(img: np.ndarray, win_box: tuple[int, int, int, int], crop_box: tuple[int, int, int, int]) -> np.ndarray:
    out = draw_rect(draw_rect(img, win_box, GOLD, 6), crop_box, MAGENTA, 4)
    cv2.putText(out, "window", (win_box[0] + 10, win_box[1] + 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, GOLD, 3, cv2.LINE_AA)
    cv2.putText(out, "detail", (crop_box[0] + 10, crop_box[1] + 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, MAGENTA, 3, cv2.LINE_AA)
    return out


def fit(arr: np.ndarray, width: int) -> Image.Image:
    im = Image.fromarray(arr).convert("RGB")
    scale = width / float(im.width)
    im = im.resize((width, int(round(im.height * scale))), Image.Resampling.LANCZOS)
    return im


def make_plain_tile(arr: np.ndarray, width: int) -> Image.Image:
    im = fit(arr, width)
    tile = Image.new("RGB", (im.width + 2, im.height + 2), WHITE)
    d = ImageDraw.Draw(tile)
    d.rectangle((0, 0, tile.width - 1, tile.height - 1), outline=BORDER, width=2)
    tile.paste(im, (1, 1))
    return tile


def paste(canvas: Image.Image, img: Image.Image, xy: tuple[int, int]) -> None:
    canvas.paste(img, xy)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.mkdir(parents=True, exist_ok=True)

    raw_global_rgb = np.asarray(Image.open(RAW_GLOBAL_RGB).convert("RGB"), dtype=np.uint8)
    raw_global_h = np.load(RAW_GLOBAL_HEIGHT).astype(np.float32)
    raw_global_d = colorize_height(raw_global_h, np.isfinite(raw_global_h) & (raw_global_h > 1e-6))

    done_global_rgb = np.asarray(Image.open(DONE_GLOBAL_RGB).convert("RGB"), dtype=np.uint8)
    done_global_h = np.load(DONE_GLOBAL_DEPTH).astype(np.float32)
    done_global_d = colorize_height(done_global_h, np.isfinite(done_global_h) & (done_global_h > 1e-6))

    raw_global_rgb = annotate_boxes(raw_global_rgb, WIN_BOX, CROP_GLOBAL)
    raw_global_d = annotate_boxes(raw_global_d, WIN_BOX, CROP_GLOBAL)
    done_global_rgb = annotate_boxes(done_global_rgb, WIN_BOX, CROP_GLOBAL)
    done_global_d = annotate_boxes(done_global_d, WIN_BOX, CROP_GLOBAL)

    gx0, gy0, gx1, gy1 = WIN_BOX
    cx0, cy0, cx1, cy1 = CROP_1024

    raw_window_rgb = raw_global_rgb[gy0:gy1, gx0:gx1]
    raw_window_h = raw_global_h[gy0:gy1, gx0:gx1]
    raw_window_d = colorize_height(raw_window_h, np.isfinite(raw_window_h) & (raw_window_h > 1e-6))
    raw_window_rgb = annotate_boxes(raw_window_rgb, CROP_1024, CROP_1024)
    raw_window_d = annotate_boxes(raw_window_d, CROP_1024, CROP_1024)

    raw_detail_rgb = np.repeat(np.repeat(raw_global_rgb[CROP_GLOBAL[1]:CROP_GLOBAL[3], CROP_GLOBAL[0]:CROP_GLOBAL[2]], 4, axis=0), 4, axis=1)
    raw_detail_h = raw_global_h[CROP_GLOBAL[1]:CROP_GLOBAL[3], CROP_GLOBAL[0]:CROP_GLOBAL[2]]
    raw_detail_d = np.repeat(np.repeat(colorize_height(raw_detail_h, np.isfinite(raw_detail_h) & (raw_detail_h > 1e-6)), 4, axis=0), 4, axis=1)

    done_win_rgb = np.asarray(Image.open(DONE_WIN_RGB_4K).convert("RGB"), dtype=np.uint8)
    done_win_h = np.load(DONE_WIN_DEPTH_4K).astype(np.float32)
    done_win_d = colorize_height(done_win_h, np.isfinite(done_win_h) & (done_win_h > 1e-6))
    done_window_rgb = annotate_boxes(done_win_rgb, CROP_4K, CROP_4K)
    done_window_d = annotate_boxes(done_win_d, CROP_4K, CROP_4K)
    done_detail_rgb = done_win_rgb[CROP_4K[1]:CROP_4K[3], CROP_4K[0]:CROP_4K[2]]
    done_detail_d = done_win_d[CROP_4K[1]:CROP_4K[3], CROP_4K[0]:CROP_4K[2]]

    tile_w = 255
    rows_left = [
        [make_plain_tile(raw_global_rgb, tile_w), make_plain_tile(raw_global_d, tile_w)],
        [make_plain_tile(raw_window_rgb, tile_w), make_plain_tile(raw_window_d, tile_w)],
        [make_plain_tile(raw_detail_rgb, tile_w), make_plain_tile(raw_detail_d, tile_w)],
    ]
    rows_right = [
        [make_plain_tile(done_global_rgb, tile_w), make_plain_tile(done_global_d, tile_w)],
        [make_plain_tile(done_window_rgb, tile_w), make_plain_tile(done_window_d, tile_w)],
        [make_plain_tile(done_detail_rgb, tile_w), make_plain_tile(done_detail_d, tile_w)],
    ]
    row_labels = ["Global", "Window", "Detail"]

    left_row_heights = [max(t.height for t in row) for row in rows_left]
    right_row_heights = [max(t.height for t in row) for row in rows_right]
    row_heights = [max(a, b) for a, b in zip(left_row_heights, right_row_heights)]

    row_gap = 14
    col_gap = 14
    label_w = 88
    section_w = tile_w * 2 + col_gap
    section_h = sum(row_heights) + row_gap * 2

    # 3D views at bottom
    view_w = 300
    view_tiles = []
    for az in (0, 45, 90, 135):
        img = np.asarray(Image.open(POINTCLOUD_VIEWS / f"view_az{az:03d}_e60_direct_rgb.png").convert("RGB"), dtype=np.uint8)
        view_tiles.append(make_plain_tile(img, view_w))
    view_h = max(v.height for v in view_tiles)

    margin = 28
    top_h = 54
    mid_gap = 28
    bottom_title_h = 42
    canvas_w = margin + label_w + section_w + 24 + section_w + margin
    canvas_h = margin + top_h + section_h + mid_gap + bottom_title_h + view_h + margin
    canvas = Image.new("RGB", (canvas_w, canvas_h), WHITE)
    draw = ImageDraw.Draw(canvas)

    left_x0 = margin + label_w
    right_x0 = left_x0 + section_w + 24
    top_y0 = margin + top_h

    draw.text((left_x0, margin), "Incomplete RGB-D", font=font(24, bold=True), fill=TEXT)
    draw.text((right_x0, margin), "Completed RGB-D", font=font(24, bold=True), fill=TEXT)

    y = top_y0
    for i, label in enumerate(row_labels):
        bbox = draw.textbbox((0, 0), label, font=font(20, bold=True))
        th = bbox[3] - bbox[1]
        draw.text((margin, y + (row_heights[i] - th) // 2), label, font=font(20, bold=True), fill=MUTED)

        x = left_x0
        for tile in rows_left[i]:
            paste(canvas, tile, (x, y))
            x += tile.width + col_gap

        x = right_x0
        for tile in rows_right[i]:
            paste(canvas, tile, (x, y))
            x += tile.width + col_gap

        y += row_heights[i] + row_gap

    views_title_y = top_y0 + section_h + mid_gap
    draw.text((margin, views_title_y), "Direct 3D views", font=font(22, bold=True), fill=TEXT)
    vx = margin
    vy = views_title_y + bottom_title_h
    for tile in view_tiles:
        paste(canvas, tile, (vx, vy))
        vx += tile.width + col_gap

    out_path = OUT / "teaser_layout2.png"
    report_path = REPORT_OUT / "teaser_layout2.png"
    canvas.save(out_path)
    canvas.save(report_path)

    summary = {
        "role": "win0356_teaser_layout2",
        "output": str(out_path),
        "report_output": str(report_path),
        "raw_global_rgb": str(RAW_GLOBAL_RGB),
        "raw_global_height": str(RAW_GLOBAL_HEIGHT),
        "window_box_global_xyxy": list(WIN_BOX),
        "crop_box_global_xyxy": list(CROP_GLOBAL),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
