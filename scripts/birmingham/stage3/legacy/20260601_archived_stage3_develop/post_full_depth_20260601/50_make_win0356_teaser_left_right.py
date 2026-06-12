#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("/data/data_jyz/uav/generation_workspace")
OUT = ROOT / "outputs/birmingham/stage3/82_win0356_teaser_left_right_v1"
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
TEXT = (18, 18, 18)
MUTED = (96, 96, 96)
LINE = (210, 210, 210)
GOLD = (234, 179, 8)
MAGENTA = (219, 39, 119)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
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


def annotate_global(img: np.ndarray) -> np.ndarray:
    out = draw_rect(draw_rect(img, WIN_BOX, GOLD, 6), CROP_GLOBAL, MAGENTA, 4)
    cv2.putText(out, "window", (WIN_BOX[0] + 10, WIN_BOX[1] + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, GOLD, 3, cv2.LINE_AA)
    cv2.putText(out, "detail", (CROP_GLOBAL[0] + 10, CROP_GLOBAL[1] + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.95, MAGENTA, 3, cv2.LINE_AA)
    return out


def fit(arr: np.ndarray, width: int) -> Image.Image:
    im = Image.fromarray(arr).convert("RGB")
    scale = width / float(im.width)
    return im.resize((width, int(round(im.height * scale))), Image.Resampling.LANCZOS)


def stack_rgb_depth(rgb_arr: np.ndarray, depth_arr: np.ndarray, width: int) -> Image.Image:
    rgb = fit(rgb_arr, width)
    depth = fit(depth_arr, width)
    gap = 8
    canvas = Image.new("RGB", (rgb.width, rgb.height + gap + depth.height), WHITE)
    canvas.paste(rgb, (0, 0))
    canvas.paste(depth, (0, rgb.height + gap))
    return canvas


def add_border(im: Image.Image) -> Image.Image:
    out = Image.new("RGB", (im.width + 2, im.height + 2), WHITE)
    out.paste(im, (1, 1))
    d = ImageDraw.Draw(out)
    d.rectangle((0, 0, out.width - 1, out.height - 1), outline=LINE, width=1)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.mkdir(parents=True, exist_ok=True)

    raw_global_rgb = np.asarray(Image.open(RAW_GLOBAL_RGB).convert("RGB"), dtype=np.uint8)
    raw_global_h = np.load(RAW_GLOBAL_HEIGHT).astype(np.float32)
    raw_global_d = colorize_height(raw_global_h, np.isfinite(raw_global_h) & (raw_global_h > 1e-6))

    done_global_rgb = np.asarray(Image.open(DONE_GLOBAL_RGB).convert("RGB"), dtype=np.uint8)
    done_global_h = np.load(DONE_GLOBAL_DEPTH).astype(np.float32)
    done_global_d = colorize_height(done_global_h, np.isfinite(done_global_h) & (done_global_h > 1e-6))

    raw_global_rgb = annotate_global(raw_global_rgb)
    raw_global_d = annotate_global(raw_global_d)
    done_global_rgb = annotate_global(done_global_rgb)
    done_global_d = annotate_global(done_global_d)

    gx0, gy0, gx1, gy1 = WIN_BOX
    raw_window_rgb = raw_global_rgb[gy0:gy1, gx0:gx1]
    raw_window_h = raw_global_h[gy0:gy1, gx0:gx1]
    raw_window_d = colorize_height(raw_window_h, np.isfinite(raw_window_h) & (raw_window_h > 1e-6))
    raw_window_rgb = draw_rect(raw_window_rgb, CROP_1024, GOLD, 6)
    raw_window_d = draw_rect(raw_window_d, CROP_1024, GOLD, 6)

    raw_detail_rgb = np.repeat(np.repeat(raw_global_rgb[CROP_GLOBAL[1]:CROP_GLOBAL[3], CROP_GLOBAL[0]:CROP_GLOBAL[2]], 4, axis=0), 4, axis=1)
    raw_detail_h = raw_global_h[CROP_GLOBAL[1]:CROP_GLOBAL[3], CROP_GLOBAL[0]:CROP_GLOBAL[2]]
    raw_detail_d = np.repeat(np.repeat(colorize_height(raw_detail_h, np.isfinite(raw_detail_h) & (raw_detail_h > 1e-6)), 4, axis=0), 4, axis=1)

    done_win_rgb = np.asarray(Image.open(DONE_WIN_RGB_4K).convert("RGB"), dtype=np.uint8)
    done_win_h = np.load(DONE_WIN_DEPTH_4K).astype(np.float32)
    done_win_d = colorize_height(done_win_h, np.isfinite(done_win_h) & (done_win_h > 1e-6))
    done_window_rgb = draw_rect(done_win_rgb, CROP_4K, GOLD, 10)
    done_window_d = draw_rect(done_win_d, CROP_4K, GOLD, 10)
    done_detail_rgb = done_win_rgb[CROP_4K[1]:CROP_4K[3], CROP_4K[0]:CROP_4K[2]]
    done_detail_d = done_win_d[CROP_4K[1]:CROP_4K[3], CROP_4K[0]:CROP_4K[2]]

    cell_w = 330
    left_col = [
        add_border(stack_rgb_depth(raw_global_rgb, raw_global_d, cell_w)),
        add_border(stack_rgb_depth(raw_window_rgb, raw_window_d, cell_w)),
        add_border(stack_rgb_depth(raw_detail_rgb, raw_detail_d, cell_w)),
    ]
    right_col = [
        add_border(stack_rgb_depth(done_global_rgb, done_global_d, cell_w)),
        add_border(stack_rgb_depth(done_window_rgb, done_window_d, cell_w)),
        add_border(stack_rgb_depth(done_detail_rgb, done_detail_d, cell_w)),
    ]
    row_labels = ["Global", "Window", "Detail"]

    row_gap = 16
    label_w = 82
    left_w = cell_w + 2
    right_w = cell_w + 2
    row_heights = [max(a.height, b.height) for a, b in zip(left_col, right_col)]
    top_block_h = sum(row_heights) + row_gap * 2

    # 3D right block, larger and same height as left+right RGB-D block
    view_w = 360
    view_tiles = []
    for az in (0, 45, 90, 135):
        img = np.asarray(Image.open(POINTCLOUD_VIEWS / f"view_az{az:03d}_e60_direct_rgb.png").convert("RGB"), dtype=np.uint8)
        tile = add_border(fit(img, view_w))
        view_tiles.append(tile)
    view_gap = 16
    view_row_h = max(v.height for v in view_tiles[:2])
    right_block_h = view_row_h * 2 + view_gap

    block_h = max(top_block_h, right_block_h)
    margin = 28
    title_h = 40
    header_h = 38
    gutter = 32
    left_block_w = label_w + left_w + 18 + right_w
    right_block_w = view_w * 2 + 2 + view_gap
    canvas_w = margin + left_block_w + gutter + right_block_w + margin
    canvas_h = margin + title_h + header_h + block_h + margin

    canvas = Image.new("RGB", (canvas_w, canvas_h), WHITE)
    draw = ImageDraw.Draw(canvas)

    left_title_x = margin + label_w
    incomplete_x = left_title_x
    completed_x = incomplete_x + left_w + 18
    right_title_x = margin + left_block_w + gutter

    draw.text((incomplete_x, margin), "Incomplete RGB-D", font=font(22, bold=True), fill=TEXT)
    draw.text((completed_x, margin), "Completed RGB-D", font=font(22, bold=True), fill=TEXT)
    draw.text((right_title_x, margin), "3D views", font=font(22, bold=True), fill=TEXT)

    top_y = margin + title_h + header_h + (block_h - top_block_h) // 2
    y = top_y
    for i, label in enumerate(row_labels):
        bbox = draw.textbbox((0, 0), label, font=font(20, bold=True))
        th = bbox[3] - bbox[1]
        draw.text((margin, y + (row_heights[i] - th) // 2), label, font=font(20, bold=True), fill=MUTED)
        canvas.paste(left_col[i], (incomplete_x, y))
        canvas.paste(right_col[i], (completed_x, y))
        y += row_heights[i] + row_gap

    right_y0 = margin + title_h + header_h + (block_h - right_block_h) // 2
    for idx, tile in enumerate(view_tiles):
        row = idx // 2
        col = idx % 2
        x = right_title_x + col * (view_w + 2 + view_gap)
        y = right_y0 + row * (view_row_h + view_gap)
        canvas.paste(tile, (x, y))

    out_path = OUT / "teaser_left_right.png"
    report_path = REPORT_OUT / "teaser_left_right.png"
    canvas.save(out_path)
    canvas.save(report_path)

    summary = {
        "role": "win0356_teaser_left_right",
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
