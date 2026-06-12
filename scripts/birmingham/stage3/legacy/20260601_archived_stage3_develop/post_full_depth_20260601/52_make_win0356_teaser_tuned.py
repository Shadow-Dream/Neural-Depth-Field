#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("/data/data_jyz/uav/generation_workspace")
OUT = ROOT / "outputs/birmingham/stage3/84_win0356_teaser_tuned_v1"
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
MUTED = (100, 100, 100)
LINE = (214, 214, 214)
GOLD = (234, 179, 8)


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


def fit(arr: np.ndarray, width: int) -> np.ndarray:
    h, w = arr.shape[:2]
    out_h = int(round(h * width / float(w)))
    return np.asarray(Image.fromarray(arr).resize((width, out_h), Image.Resampling.LANCZOS))


def draw_rect(img: np.ndarray, box: tuple[int, int, int, int], color: tuple[int, int, int], width: int) -> np.ndarray:
    out = img.copy()
    x0, y0, x1, y1 = box
    cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), color, width, lineType=cv2.LINE_AA)
    return out


def annotate_global_only_window(preview: np.ndarray, src_shape: tuple[int, int], win_box: tuple[int, int, int, int]) -> np.ndarray:
    h0, w0 = src_shape
    hp, wp = preview.shape[:2]
    sx = wp / float(w0)
    sy = hp / float(h0)
    x0, y0, x1, y1 = win_box
    box = (int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy)))
    return draw_rect(preview, box, GOLD, 4)


def annotate_window(preview: np.ndarray, src_shape: tuple[int, int], crop_box: tuple[int, int, int, int]) -> np.ndarray:
    h0, w0 = src_shape
    hp, wp = preview.shape[:2]
    sx = wp / float(w0)
    sy = hp / float(h0)
    x0, y0, x1, y1 = crop_box
    box = (int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy)))
    return draw_rect(preview, box, GOLD, 4)


def make_tile(arr: np.ndarray, width: int) -> Image.Image:
    arr = fit(arr, width)
    im = Image.fromarray(arr).convert("RGB")
    tile = Image.new("RGB", (im.width + 2, im.height + 2), WHITE)
    tile.paste(im, (1, 1))
    d = ImageDraw.Draw(tile)
    d.rectangle((0, 0, tile.width - 1, tile.height - 1), outline=LINE, width=1)
    return tile


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.mkdir(parents=True, exist_ok=True)

    raw_global_rgb_full = np.asarray(Image.open(RAW_GLOBAL_RGB).convert("RGB"), dtype=np.uint8)
    raw_global_h_full = np.load(RAW_GLOBAL_HEIGHT).astype(np.float32)
    raw_global_d_full = colorize_height(raw_global_h_full, np.isfinite(raw_global_h_full) & (raw_global_h_full > 1e-6))
    done_global_rgb_full = np.asarray(Image.open(DONE_GLOBAL_RGB).convert("RGB"), dtype=np.uint8)
    done_global_h_full = np.load(DONE_GLOBAL_DEPTH).astype(np.float32)
    done_global_d_full = colorize_height(done_global_h_full, np.isfinite(done_global_h_full) & (done_global_h_full > 1e-6))

    raw_global_rgb = annotate_global_only_window(fit(raw_global_rgb_full, 380), raw_global_rgb_full.shape[:2], WIN_BOX)
    raw_global_d = annotate_global_only_window(fit(raw_global_d_full, 380), raw_global_d_full.shape[:2], WIN_BOX)
    done_global_rgb = annotate_global_only_window(fit(done_global_rgb_full, 380), done_global_rgb_full.shape[:2], WIN_BOX)
    done_global_d = annotate_global_only_window(fit(done_global_d_full, 380), done_global_d_full.shape[:2], WIN_BOX)

    gx0, gy0, gx1, gy1 = WIN_BOX
    raw_window_rgb_full = raw_global_rgb_full[gy0:gy1, gx0:gx1]
    raw_window_h = raw_global_h_full[gy0:gy1, gx0:gx1]
    raw_window_d_full = colorize_height(raw_window_h, np.isfinite(raw_window_h) & (raw_window_h > 1e-6))
    raw_window_rgb = annotate_window(fit(raw_window_rgb_full, 380), raw_window_rgb_full.shape[:2], CROP_1024)
    raw_window_d = annotate_window(fit(raw_window_d_full, 380), raw_window_d_full.shape[:2], CROP_1024)

    raw_detail_rgb = np.repeat(np.repeat(raw_global_rgb_full[CROP_GLOBAL[1]:CROP_GLOBAL[3], CROP_GLOBAL[0]:CROP_GLOBAL[2]], 4, axis=0), 4, axis=1)
    raw_detail_h = raw_global_h_full[CROP_GLOBAL[1]:CROP_GLOBAL[3], CROP_GLOBAL[0]:CROP_GLOBAL[2]]
    raw_detail_d = np.repeat(np.repeat(colorize_height(raw_detail_h, np.isfinite(raw_detail_h) & (raw_detail_h > 1e-6)), 4, axis=0), 4, axis=1)

    done_win_rgb_full = np.asarray(Image.open(DONE_WIN_RGB_4K).convert("RGB"), dtype=np.uint8)
    done_win_h_full = np.load(DONE_WIN_DEPTH_4K).astype(np.float32)
    done_win_d_full = colorize_height(done_win_h_full, np.isfinite(done_win_h_full) & (done_win_h_full > 1e-6))
    done_window_rgb = annotate_window(fit(done_win_rgb_full, 380), done_win_rgb_full.shape[:2], CROP_4K)
    done_window_d = annotate_window(fit(done_win_d_full, 380), done_win_d_full.shape[:2], CROP_4K)
    done_detail_rgb = done_win_rgb_full[CROP_4K[1]:CROP_4K[3], CROP_4K[0]:CROP_4K[2]]
    done_detail_d = done_win_d_full[CROP_4K[1]:CROP_4K[3], CROP_4K[0]:CROP_4K[2]]

    inc_tiles = [make_tile(x, 380) for x in [raw_global_rgb, raw_global_d, raw_window_rgb, raw_window_d, raw_detail_rgb, raw_detail_d]]
    com_tiles = [make_tile(x, 380) for x in [done_global_rgb, done_global_d, done_window_rgb, done_window_d, done_detail_rgb, done_detail_d]]

    row_h = max(max(t.height for t in inc_tiles), max(t.height for t in com_tiles))
    row_gap = 16
    col_gap = 16
    label_w = 112
    col_w = inc_tiles[0].width
    pair_w = col_w * 2 + col_gap
    left_block_h = row_h * 3 + row_gap * 2

    # Right block: 2x2 larger views, exact same total height as left block
    target_view_h = (left_block_h - row_gap) // 2
    view_tiles = []
    for az in (0, 45, 90, 135):
        img = np.asarray(Image.open(POINTCLOUD_VIEWS / f"view_az{az:03d}_e60_direct_rgb.png").convert("RGB"), dtype=np.uint8)
        h, w = img.shape[:2]
        vw = int(round(w * target_view_h / float(h)))
        tile = make_tile(img, vw)
        draw = ImageDraw.Draw(tile)
        draw.text((12, 10), f"az={az}", font=font(18, bold=True), fill=TEXT)
        view_tiles.append(tile)
    right_block_h = view_tiles[0].height * 2 + row_gap
    right_block_w = view_tiles[0].width * 2 + col_gap

    margin = 28
    title_h = 42
    top_gap = 22
    gutter = 36
    canvas_w = margin + label_w + pair_w + gutter + label_w + pair_w + gutter + right_block_w + margin
    canvas_h = margin + title_h + top_gap + left_block_h + margin
    canvas = Image.new("RGB", (canvas_w, canvas_h), WHITE)
    draw = ImageDraw.Draw(canvas)

    inc_x = margin + label_w
    com_x = inc_x + pair_w + gutter + label_w
    view_x = com_x + pair_w + gutter
    y0 = margin + title_h + top_gap

    draw.text((inc_x, margin), "Incomplete RGB-D", font=font(22, bold=True), fill=TEXT)
    draw.text((com_x, margin), "Completed RGB-D", font=font(22, bold=True), fill=TEXT)
    draw.text((view_x, margin), "Backfilled Point Cloud", font=font(22, bold=True), fill=TEXT)

    labels = ["Global", "Window", "Detail"]
    for i, label in enumerate(labels):
        y = y0 + i * (row_h + row_gap)
        bbox = draw.textbbox((0, 0), label, font=font(20, bold=True))
        th = bbox[3] - bbox[1]
        draw.text((margin, y + (row_h - th) // 2), label, font=font(20, bold=True), fill=MUTED)
        draw.text((inc_x - label_w + 8 + label_w, y + (row_h - th) // 2), "", font=font(20), fill=MUTED)
        canvas.paste(inc_tiles[i * 2 + 0], (inc_x, y))
        canvas.paste(inc_tiles[i * 2 + 1], (inc_x + col_w + col_gap, y))
        canvas.paste(com_tiles[i * 2 + 0], (com_x, y))
        canvas.paste(com_tiles[i * 2 + 1], (com_x + col_w + col_gap, y))

    vy = y0
    for r in range(2):
        vx = view_x
        for c in range(2):
            tile = view_tiles[r * 2 + c]
            canvas.paste(tile, (vx, vy))
            vx += tile.width + col_gap
        vy += view_tiles[0].height + row_gap

    out_path = OUT / "teaser_tuned.png"
    report_path = REPORT_OUT / "teaser_tuned.png"
    canvas.save(out_path)
    canvas.save(report_path)

    summary = {
        "role": "win0356_teaser_tuned",
        "output": str(out_path),
        "report_output": str(report_path),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
