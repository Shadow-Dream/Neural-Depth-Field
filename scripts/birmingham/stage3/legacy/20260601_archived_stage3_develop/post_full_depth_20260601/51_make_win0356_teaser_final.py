#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("/data/data_jyz/uav/generation_workspace")
OUT = ROOT / "outputs/birmingham/stage3/83_win0356_teaser_final_v1"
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

WHITE = (255, 255, 255)
TEXT = (18, 18, 18)
MUTED = (92, 92, 92)
LINE = (214, 214, 214)
GOLD = (234, 179, 8)
MAGENTA = (219, 39, 119)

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


def annotate_global_on_preview(preview: np.ndarray, src_shape: tuple[int, int], win_box: tuple[int, int, int, int], crop_box: tuple[int, int, int, int]) -> np.ndarray:
    h0, w0 = src_shape
    hp, wp = preview.shape[:2]
    sx = wp / float(w0)
    sy = hp / float(h0)

    def scale_box(box):
        x0, y0, x1, y1 = box
        return (
            int(round(x0 * sx)),
            int(round(y0 * sy)),
            int(round(x1 * sx)),
            int(round(y1 * sy)),
        )

    win = scale_box(win_box)
    crop = scale_box(crop_box)
    out = preview.copy()
    cv2.rectangle(out, (win[0], win[1]), (win[2] - 1, win[3] - 1), GOLD, 4, lineType=cv2.LINE_AA)
    cv2.rectangle(out, (crop[0], crop[1]), (crop[2] - 1, crop[3] - 1), MAGENTA, 3, lineType=cv2.LINE_AA)
    cv2.putText(out, "window", (win[0] + 8, max(28, win[1] + 26)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, GOLD, 2, cv2.LINE_AA)
    cv2.putText(out, "detail", (crop[0] + 8, max(26, crop[1] + 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, MAGENTA, 2, cv2.LINE_AA)
    return out


def annotate_window(preview: np.ndarray, src_shape: tuple[int, int], crop_box: tuple[int, int, int, int], *, color=GOLD) -> np.ndarray:
    h0, w0 = src_shape
    hp, wp = preview.shape[:2]
    sx = wp / float(w0)
    sy = hp / float(h0)
    x0, y0, x1, y1 = crop_box
    box = (
        int(round(x0 * sx)),
        int(round(y0 * sy)),
        int(round(x1 * sx)),
        int(round(y1 * sy)),
    )
    out = preview.copy()
    cv2.rectangle(out, (box[0], box[1]), (box[2] - 1, box[3] - 1), color, 4, lineType=cv2.LINE_AA)
    return out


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
    raw_global_d_full = colorize_height(raw_global_h_full, np.isfinite(raw_global_h_full) & (raw_global_h_full > 1.0e-6))

    done_global_rgb_full = np.asarray(Image.open(DONE_GLOBAL_RGB).convert("RGB"), dtype=np.uint8)
    done_global_h_full = np.load(DONE_GLOBAL_DEPTH).astype(np.float32)
    done_global_d_full = colorize_height(done_global_h_full, np.isfinite(done_global_h_full) & (done_global_h_full > 1.0e-6))

    raw_global_rgb = annotate_global_on_preview(fit(raw_global_rgb_full, 380), raw_global_rgb_full.shape[:2], WIN_BOX, CROP_GLOBAL)
    raw_global_d = annotate_global_on_preview(fit(raw_global_d_full, 380), raw_global_d_full.shape[:2], WIN_BOX, CROP_GLOBAL)
    done_global_rgb = annotate_global_on_preview(fit(done_global_rgb_full, 380), done_global_rgb_full.shape[:2], WIN_BOX, CROP_GLOBAL)
    done_global_d = annotate_global_on_preview(fit(done_global_d_full, 380), done_global_d_full.shape[:2], WIN_BOX, CROP_GLOBAL)

    gx0, gy0, gx1, gy1 = WIN_BOX
    raw_window_rgb_full = raw_global_rgb_full[gy0:gy1, gx0:gx1]
    raw_window_h = raw_global_h_full[gy0:gy1, gx0:gx1]
    raw_window_d_full = colorize_height(raw_window_h, np.isfinite(raw_window_h) & (raw_window_h > 1.0e-6))
    raw_window_rgb = annotate_window(fit(raw_window_rgb_full, 380), raw_window_rgb_full.shape[:2], CROP_1024)
    raw_window_d = annotate_window(fit(raw_window_d_full, 380), raw_window_d_full.shape[:2], CROP_1024)

    raw_detail_rgb = np.repeat(np.repeat(raw_global_rgb_full[CROP_GLOBAL[1]:CROP_GLOBAL[3], CROP_GLOBAL[0]:CROP_GLOBAL[2]], 4, axis=0), 4, axis=1)
    raw_detail_h = raw_global_h_full[CROP_GLOBAL[1]:CROP_GLOBAL[3], CROP_GLOBAL[0]:CROP_GLOBAL[2]]
    raw_detail_d = np.repeat(np.repeat(colorize_height(raw_detail_h, np.isfinite(raw_detail_h) & (raw_detail_h > 1.0e-6)), 4, axis=0), 4, axis=1)

    done_win_rgb_full = np.asarray(Image.open(DONE_WIN_RGB_4K).convert("RGB"), dtype=np.uint8)
    done_win_h_full = np.load(DONE_WIN_DEPTH_4K).astype(np.float32)
    done_win_d_full = colorize_height(done_win_h_full, np.isfinite(done_win_h_full) & (done_win_h_full > 1.0e-6))
    done_window_rgb = annotate_window(fit(done_win_rgb_full, 380), done_win_rgb_full.shape[:2], CROP_4K)
    done_window_d = annotate_window(fit(done_win_d_full, 380), done_win_d_full.shape[:2], CROP_4K)
    done_detail_rgb = done_win_rgb_full[CROP_4K[1]:CROP_4K[3], CROP_4K[0]:CROP_4K[2]]
    done_detail_d = done_win_d_full[CROP_4K[1]:CROP_4K[3], CROP_4K[0]:CROP_4K[2]]

    left_rows = [
        [make_tile(raw_global_rgb, 380), make_tile(raw_global_d, 380)],
        [make_tile(raw_window_rgb, 380), make_tile(raw_window_d, 380)],
        [make_tile(raw_detail_rgb, 380), make_tile(raw_detail_d, 380)],
    ]
    right_rows = [
        [make_tile(done_global_rgb, 380), make_tile(done_global_d, 380)],
        [make_tile(done_window_rgb, 380), make_tile(done_window_d, 380)],
        [make_tile(done_detail_rgb, 380), make_tile(done_detail_d, 380)],
    ]

    row_labels = ["Global", "Window", "Detail"]
    row_gap = 16
    col_gap = 16
    label_w = 88
    left_section_w = left_rows[0][0].width + col_gap + left_rows[0][1].width
    right_section_w = right_rows[0][0].width + col_gap + right_rows[0][1].width
    row_heights = [max(left_rows[i][0].height, left_rows[i][1].height, right_rows[i][0].height, right_rows[i][1].height) for i in range(3)]
    left_right_h = sum(row_heights) + row_gap * 2

    view_imgs = []
    for az in (0, 45, 90, 135):
        img = np.asarray(Image.open(POINTCLOUD_VIEWS / f"view_az{az:03d}_e60_direct_rgb.png").convert("RGB"), dtype=np.uint8)
        view_imgs.append(img)
    # scale 3D tiles so total right height matches left_right_h exactly
    target_view_h = (left_right_h - row_gap) // 2
    view_tiles = []
    for img in view_imgs:
        h, w = img.shape[:2]
        width = int(round(w * target_view_h / float(h)))
        view_tiles.append(make_tile(img, width))
    view_col_gap = 16
    right_block_w = view_tiles[0].width + view_col_gap + view_tiles[1].width
    right_block_h = view_tiles[0].height * 2 + row_gap

    margin = 28
    title_h = 44
    header_gap = 20
    gutter = 34
    canvas_w = margin + label_w + left_section_w + gutter + label_w + right_section_w + gutter + right_block_w + margin
    canvas_h = margin + title_h + header_gap + left_right_h + margin
    canvas = Image.new("RGB", (canvas_w, canvas_h), WHITE)
    draw = ImageDraw.Draw(canvas)

    left_x = margin + label_w
    mid_x = left_x + left_section_w + gutter + label_w
    right_x = mid_x + right_section_w + gutter
    top_y = margin + title_h + header_gap

    draw.text((left_x, margin), "Incomplete RGB-D", font=font(22, bold=True), fill=TEXT)
    draw.text((mid_x, margin), "Completed RGB-D", font=font(22, bold=True), fill=TEXT)

    y = top_y
    for i, label in enumerate(row_labels):
        bbox = draw.textbbox((0, 0), label, font=font(20, bold=True))
        th = bbox[3] - bbox[1]
        draw.text((margin, y + (row_heights[i] - th) // 2), label, font=font(20, bold=True), fill=MUTED)
        draw.text((left_x - label_w - 4 + label_w, y + (row_heights[i] - th) // 2), "", font=font(20), fill=MUTED)

        x = left_x
        for tile in left_rows[i]:
            canvas.paste(tile, (x, y))
            x += tile.width + col_gap

        x = mid_x
        for tile in right_rows[i]:
            canvas.paste(tile, (x, y))
            x += tile.width + col_gap

        y += row_heights[i] + row_gap

    # 3D views aligned to same total height
    y = top_y
    for row in range(2):
        x = right_x
        for col in range(2):
            tile = view_tiles[row * 2 + col]
            canvas.paste(tile, (x, y))
            x += tile.width + view_col_gap
        y += view_tiles[0].height + row_gap

    out_path = OUT / "teaser_left_right_final.png"
    report_path = REPORT_OUT / "teaser_left_right_final.png"
    canvas.save(out_path)
    canvas.save(report_path)

    summary = {
        "role": "win0356_teaser_left_right_final",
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
