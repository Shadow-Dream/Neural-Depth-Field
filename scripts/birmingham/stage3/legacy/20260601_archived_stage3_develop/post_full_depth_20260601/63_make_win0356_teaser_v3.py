#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("/data/data_jyz/uav/generation_workspace")
OUT_RIGHT = ROOT / "outputs/birmingham/stage3/143_win0356_teaser_right_panel_v6"
OUT_FULL = ROOT / "outputs/birmingham/stage3/144_win0356_teaser_full_v3"
REPORT_OUT = ROOT / "report/figures/teaser"

RAW_GLOBAL_RGB = ROOT / "outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/rgb/original_canvas.png"
RAW_GLOBAL_HEIGHT = ROOT / "outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1/height/height_padded_raw.npy"
DONE_GLOBAL_RGB = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
DONE_GLOBAL_DEPTH = ROOT / "outputs/birmingham/stage3/68_d2_fixed_window_true_invalid_completion_clean_v1/height/stage3_d2_fixed_window_completed_height_m.npy"
DONE_WIN_RGB_4K = ROOT / "outputs/birmingham/stage3/124_nb2_superres_win0356_latest_canvas_v3/outputs/4k_jpg_p01_reference_locked/win0356_nb2_4k_jpg_p01_reference_locked_00.png"
DONE_WIN_DEPTH_4K = ROOT / "outputs/birmingham/stage3/70_win0356_blank_canvas_center_writeback_v1/height/win0356_blank_canvas_center_writeback_height_4096.npy"

ORIG_AZ0 = ROOT / "outputs/birmingham/stage3/126_win0356_sensaturban_raw_rerender_v2/render_az000_e60/view_az000_e60_original_v2_rgb.png"
ORIG_AZ90 = ROOT / "outputs/birmingham/stage3/126_win0356_sensaturban_raw_rerender_v2/render_az090_e60/view_az090_e60_original_v2_rgb.png"
GEN_AZ0 = ROOT / "outputs/birmingham/stage3/128_win0356_generated_ply_render_v3/render_az000_e60/view_az000_e60_generated_v3_rgb.png"
GEN_AZ90 = ROOT / "outputs/birmingham/stage3/128_win0356_generated_ply_render_v3/render_az090_e60/view_az090_e60_generated_v3_rgb.png"
BACK_AZ0 = ROOT / "outputs/birmingham/stage3/127_win0356_sensaturban_plus_generated_overlay_v3/render_az000_e60/view_az000_e60_overlay_v3_rgb.png"
BACK_AZ90 = ROOT / "outputs/birmingham/stage3/127_win0356_sensaturban_plus_generated_overlay_v3/render_az090_e60/view_az090_e60_overlay_v3_rgb.png"
INPAINT_AZ0 = ROOT / "outputs/birmingham/stage3/139_multiview_nb2_wuyinkeji_v1/view_az000_e60/aligned/nano_banana2_view_az000_e60_wuyinkeji_v1_00_aligned.png"
INPAINT_AZ90 = ROOT / "outputs/birmingham/stage3/142_multiview_nb2_wuyinkeji_az090_rerun_v2/view_az090_e60/aligned/nano_banana2_view_az090_e60_wuyinkeji_rerun_v2_00_aligned.png"

WIN_BOX = (6400, 512, 7424, 1536)
CROP_1024 = (128, 512, 512, 896)
CROP_GLOBAL = (WIN_BOX[0] + CROP_1024[0], WIN_BOX[1] + CROP_1024[1], WIN_BOX[0] + CROP_1024[2], WIN_BOX[1] + CROP_1024[3])
CROP_4K = tuple(v * 4 for v in CROP_1024)

WHITE = (255, 255, 255)
TEXT = (18, 18, 18)
MUTED = (96, 96, 96)
LINE = (214, 214, 214)
GOLD = (234, 179, 8)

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


def make_right_panel(*, outer_margin: int, title_h: int, top_gap: int, body_h: int) -> tuple[Image.Image, dict]:
    OUT_RIGHT.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.mkdir(parents=True, exist_ok=True)
    col_titles = ["Original", "Generated", "Backfilled", "Inpainted"]
    row_titles = ["az=0", "az=90"]
    imgs = [
        [
            np.asarray(Image.open(ORIG_AZ0).convert("RGB")),
            np.asarray(Image.open(GEN_AZ0).convert("RGB")),
            np.asarray(Image.open(BACK_AZ0).convert("RGB")),
            np.asarray(Image.open(INPAINT_AZ0).convert("RGB")),
        ],
        [
            np.asarray(Image.open(ORIG_AZ90).convert("RGB")),
            np.asarray(Image.open(GEN_AZ90).convert("RGB")),
            np.asarray(Image.open(BACK_AZ90).convert("RGB")),
            np.asarray(Image.open(INPAINT_AZ90).convert("RGB")),
        ],
    ]
    row_gap = 14
    col_gap = 14
    row_label_w = 92
    row_label_gap = 22
    content_h = max(64, (body_h - row_gap) // 2 - 2)
    tile_w = int(round(content_h * 4.0 / 3.0))
    tiles = [[make_tile(img, tile_w) for img in row] for row in imgs]
    tile_h = tiles[0][0].height
    tile_w2 = tiles[0][0].width
    canvas_w = outer_margin + row_label_w + row_label_gap + 4 * tile_w2 + 3 * col_gap + outer_margin
    canvas_h = outer_margin + title_h + top_gap + 2 * tile_h + row_gap + outer_margin
    canvas = Image.new("RGB", (canvas_w, canvas_h), WHITE)
    draw = ImageDraw.Draw(canvas)
    for c, label in enumerate(col_titles):
        x = outer_margin + row_label_w + row_label_gap + c * (tile_w2 + col_gap)
        draw.text((x, outer_margin), label, font=font(22, bold=True), fill=TEXT)
    for r, rlabel in enumerate(row_titles):
        y = outer_margin + title_h + top_gap + r * (tile_h + row_gap)
        bbox = draw.textbbox((0, 0), rlabel, font=font(20, bold=True))
        th = bbox[3] - bbox[1]
        draw.text((outer_margin, y + (tile_h - th) // 2), rlabel, font=font(20, bold=True), fill=MUTED)
        for c in range(4):
            x = outer_margin + row_label_w + row_label_gap + c * (tile_w2 + col_gap)
            canvas.paste(tiles[r][c], (x, y))
    out_path = OUT_RIGHT / "teaser_right_panel_v6.png"
    report_path = REPORT_OUT / "teaser_right_panel_v6.png"
    canvas.save(out_path)
    canvas.save(report_path)
    summary = {"role": "win0356_teaser_right_panel_v6", "output": str(out_path), "report_output": str(report_path)}
    (OUT_RIGHT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return canvas, summary


def main() -> None:
    OUT_FULL.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.mkdir(parents=True, exist_ok=True)

    raw_global_rgb_full = np.asarray(Image.open(RAW_GLOBAL_RGB).convert("RGB"), dtype=np.uint8)
    raw_global_h_full = np.load(RAW_GLOBAL_HEIGHT).astype(np.float32)
    raw_global_d_full = colorize_height(raw_global_h_full, np.isfinite(raw_global_h_full) & (raw_global_h_full > 1e-6))
    done_global_rgb_full = np.asarray(Image.open(DONE_GLOBAL_RGB).convert("RGB"), dtype=np.uint8)
    done_global_h_full = np.load(DONE_GLOBAL_DEPTH).astype(np.float32)
    done_global_d_full = colorize_height(done_global_h_full, np.isfinite(done_global_h_full) & (done_global_h_full > 1e-6))

    raw_global_rgb = annotate_global_only_window(fit(raw_global_rgb_full, 360), raw_global_rgb_full.shape[:2], WIN_BOX)
    raw_global_d = annotate_global_only_window(fit(raw_global_d_full, 360), raw_global_d_full.shape[:2], WIN_BOX)
    done_global_rgb = annotate_global_only_window(fit(done_global_rgb_full, 360), done_global_rgb_full.shape[:2], WIN_BOX)
    done_global_d = annotate_global_only_window(fit(done_global_d_full, 360), done_global_d_full.shape[:2], WIN_BOX)

    gx0, gy0, gx1, gy1 = WIN_BOX
    raw_window_rgb_full = raw_global_rgb_full[gy0:gy1, gx0:gx1]
    raw_window_h = raw_global_h_full[gy0:gy1, gx0:gx1]
    raw_window_d_full = colorize_height(raw_window_h, np.isfinite(raw_window_h) & (raw_window_h > 1e-6))
    raw_window_rgb = annotate_window(fit(raw_window_rgb_full, 360), raw_window_rgb_full.shape[:2], CROP_1024)
    raw_window_d = annotate_window(fit(raw_window_d_full, 360), raw_window_d_full.shape[:2], CROP_1024)
    raw_detail_rgb = np.repeat(np.repeat(raw_global_rgb_full[CROP_GLOBAL[1]:CROP_GLOBAL[3], CROP_GLOBAL[0]:CROP_GLOBAL[2]], 4, axis=0), 4, axis=1)
    raw_detail_h = raw_global_h_full[CROP_GLOBAL[1]:CROP_GLOBAL[3], CROP_GLOBAL[0]:CROP_GLOBAL[2]]
    raw_detail_d = np.repeat(np.repeat(colorize_height(raw_detail_h, np.isfinite(raw_detail_h) & (raw_detail_h > 1e-6)), 4, axis=0), 4, axis=1)

    done_win_rgb_full = np.asarray(Image.open(DONE_WIN_RGB_4K).convert("RGB"), dtype=np.uint8)
    done_win_h_full = np.load(DONE_WIN_DEPTH_4K).astype(np.float32)
    done_win_d_full = colorize_height(done_win_h_full, np.isfinite(done_win_h_full) & (done_win_h_full > 1e-6))
    done_window_rgb = annotate_window(fit(done_win_rgb_full, 360), done_win_rgb_full.shape[:2], CROP_4K)
    done_window_d = annotate_window(fit(done_win_d_full, 360), done_win_d_full.shape[:2], CROP_4K)
    done_detail_rgb = done_win_rgb_full[CROP_4K[1]:CROP_4K[3], CROP_4K[0]:CROP_4K[2]]
    done_detail_d = done_win_d_full[CROP_4K[1]:CROP_4K[3], CROP_4K[0]:CROP_4K[2]]

    inc_tiles = [make_tile(x, 360) for x in [raw_global_rgb, raw_global_d, raw_window_rgb, raw_window_d, raw_detail_rgb, raw_detail_d]]
    com_tiles = [make_tile(x, 360) for x in [done_global_rgb, done_global_d, done_window_rgb, done_window_d, done_detail_rgb, done_detail_d]]

    row_h = max(max(t.height for t in inc_tiles), max(t.height for t in com_tiles))
    row_gap = 14
    col_gap = 14
    label_w = 104
    col_w = inc_tiles[0].width
    pair_w = col_w * 2 + col_gap
    left_block_h = row_h * 3 + row_gap * 2

    margin = 28
    title_h = 42
    top_gap = 20
    gutter = 34

    right_panel, right_summary = make_right_panel(
        outer_margin=margin,
        title_h=title_h,
        top_gap=top_gap,
        body_h=left_block_h,
    )

    canvas_w = margin + label_w + pair_w + gutter + label_w + pair_w + gutter + right_panel.width + margin
    canvas_h = max(margin + title_h + top_gap + left_block_h + margin, right_panel.height)
    canvas = Image.new("RGB", (canvas_w, canvas_h), WHITE)
    draw = ImageDraw.Draw(canvas)

    inc_x = margin + label_w
    com_x = inc_x + pair_w + gutter + label_w
    rp_x = com_x + pair_w + gutter
    y0 = margin + title_h + top_gap

    draw.text((inc_x, margin), "Incomplete RGB-D", font=font(22, bold=True), fill=TEXT)
    draw.text((com_x, margin), "Completed RGB-D", font=font(22, bold=True), fill=TEXT)

    labels = ["Global", "Window", "Detail"]
    for i, label in enumerate(labels):
        y = y0 + i * (row_h + row_gap)
        bbox = draw.textbbox((0, 0), label, font=font(20, bold=True))
        th = bbox[3] - bbox[1]
        draw.text((margin, y + (row_h - th) // 2), label, font=font(20, bold=True), fill=MUTED)
        canvas.paste(inc_tiles[i * 2 + 0], (inc_x, y))
        canvas.paste(inc_tiles[i * 2 + 1], (inc_x + col_w + col_gap, y))
        canvas.paste(com_tiles[i * 2 + 0], (com_x, y))
        canvas.paste(com_tiles[i * 2 + 1], (com_x + col_w + col_gap, y))

    canvas.paste(right_panel, (rp_x, 0))

    out_path = OUT_FULL / "teaser_full_v3.png"
    report_path = REPORT_OUT / "teaser_full_v3.png"
    canvas.save(out_path)
    canvas.save(report_path)
    summary = {
        "role": "win0356_teaser_full_v3",
        "output": str(out_path),
        "report_output": str(report_path),
        "right_panel": str(right_summary["output"]),
    }
    (OUT_FULL / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
