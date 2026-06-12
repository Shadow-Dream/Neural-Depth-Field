#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("/data/data_jyz/uav/generation_workspace")
OUT = ROOT / "outputs/birmingham/stage3/78_win0356_teaser_composite_v1"
REPORT_OUT = ROOT / "report/figures/teaser"

GLOBAL_RGB = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
GLOBAL_DEPTH_RAW = ROOT / "outputs/birmingham/stage3/12_water_prefilled_depth_stage2_completed_v1/height/stage3_water_prefilled_height_m.npy"
GLOBAL_DEPTH_DONE = ROOT / "outputs/birmingham/stage3/68_d2_fixed_window_true_invalid_completion_clean_v1/height/stage3_d2_fixed_window_completed_height_m.npy"

WIN0356_RGB_INPUT = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/01_initial_input_win0356_v1/win0356_rgb_initial_input.png"
WIN0356_DEPTH_INPUT = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/01_initial_input_win0356_v1/win0356_height_initial_input.npy"
WIN0356_INVALID_MASK = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/01_initial_input_win0356_v1/win0356_height_invalid_mask_initial_input.png"
WIN0356_RGB_DONE = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/02_nb2_superres_win0356_v1/outputs/4k_jpg_p01_reference_locked/win0356_nb2_4k_jpg_p01_reference_locked_00.png"
WIN0356_DEPTH_DONE = ROOT / "outputs/birmingham/stage3/70_win0356_blank_canvas_center_writeback_v1/height/win0356_blank_canvas_center_writeback_height_4096.npy"

POINTCLOUD_VIEWS = ROOT / "outputs/birmingham/stage3/74_win0356_render_e60_direct_8views_v1"

WIN_BOX = (6400, 512, 7424, 1536)
CROP_1024 = (128, 512, 512, 896)
CROP_4K = tuple(v * 4 for v in CROP_1024)

BG = (10, 14, 24)
CARD = (18, 24, 38)
CARD2 = (14, 19, 31)
TEXT = (244, 246, 250)
MUTED = (148, 163, 184)
GOLD = (255, 200, 82)
MAGENTA = (255, 83, 184)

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


def colorize_height(height: np.ndarray, valid: np.ndarray, *, invalid_rgb=(255, 0, 255)) -> np.ndarray:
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


def draw_rect(img: np.ndarray, box: tuple[int, int, int, int], color: tuple[int, int, int], width: int = 4) -> np.ndarray:
    out = img.copy()
    x0, y0, x1, y1 = box
    cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), color, width, lineType=cv2.LINE_AA)
    return out


def overlay_mask(img: np.ndarray, mask: np.ndarray, color=(255, 0, 255), alpha: float = 0.5) -> np.ndarray:
    out = img.astype(np.float32).copy()
    out[mask] = out[mask] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def rounded_mask(size: tuple[int, int], radius: int) -> Image.Image:
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    d.rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius=radius, fill=255)
    return m


def put_rounded(canvas: Image.Image, img: Image.Image, xy: tuple[int, int], radius: int = 18) -> None:
    mask = rounded_mask(img.size, radius)
    canvas.paste(img, xy, mask)


def make_dual_image_card(rgb_img: np.ndarray, depth_img: np.ndarray, title: str, width: int = 560) -> Image.Image:
    rgb = Image.fromarray(rgb_img).convert("RGB")
    depth = Image.fromarray(depth_img).convert("RGB")
    inner_w = width - 32
    rgb = rgb.resize((inner_w, int(round(rgb.height * inner_w / rgb.width))), Image.Resampling.LANCZOS)
    depth = depth.resize((inner_w, int(round(depth.height * inner_w / depth.width))), Image.Resampling.LANCZOS)
    gap = 12
    header_h = 52
    footer_h = 14
    h = header_h + rgb.height + gap + depth.height + footer_h
    card = Image.new("RGB", (width, h), CARD)
    d = ImageDraw.Draw(card)
    d.rounded_rectangle((0, 0, width - 1, h - 1), radius=22, fill=CARD, outline=(42, 52, 72), width=2)
    d.text((16, 14), title, font=font(24, bold=True), fill=TEXT)
    put_rounded(card, rgb, (16, header_h), radius=14)
    put_rounded(card, depth, (16, header_h + rgb.height + gap), radius=14)
    return card


def make_view_tile(img: np.ndarray, label: str, width: int = 360) -> Image.Image:
    im = Image.fromarray(img).convert("RGB")
    im = im.resize((width, int(round(im.height * width / im.width))), Image.Resampling.LANCZOS)
    header = 36
    tile = Image.new("RGB", (im.width, im.height + header), CARD2)
    d = ImageDraw.Draw(tile)
    d.rounded_rectangle((0, 0, tile.width - 1, tile.height - 1), radius=18, fill=CARD2, outline=(42, 52, 72), width=2)
    d.text((14, 10), label, font=font(18, bold=True), fill=TEXT)
    put_rounded(tile, im, (12, header), radius=12)
    return tile


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.mkdir(parents=True, exist_ok=True)

    global_rgb = np.asarray(Image.open(GLOBAL_RGB).convert("RGB"), dtype=np.uint8)
    global_depth_raw = np.load(GLOBAL_DEPTH_RAW).astype(np.float32)
    global_depth_done = np.load(GLOBAL_DEPTH_DONE).astype(np.float32)

    rgb_in = np.asarray(Image.open(WIN0356_RGB_INPUT).convert("RGB"), dtype=np.uint8)
    depth_in = np.load(WIN0356_DEPTH_INPUT).astype(np.float32)
    invalid_in = np.asarray(Image.open(WIN0356_INVALID_MASK).convert("L")) > 127
    rgb_done = np.asarray(Image.open(WIN0356_RGB_DONE).convert("RGB"), dtype=np.uint8)
    depth_done = np.load(WIN0356_DEPTH_DONE).astype(np.float32)

    gx0, gy0, gx1, gy1 = WIN_BOX
    cx0, cy0, cx1, cy1 = CROP_1024
    crop_global = (gx0 + cx0, gy0 + cy0, gx0 + cx1, gy0 + cy1)

    global_rgb_in = draw_rect(draw_rect(global_rgb, WIN_BOX, GOLD, 6), crop_global, MAGENTA, 4)
    global_rgb_done = global_rgb_in.copy()
    valid_raw = np.isfinite(global_depth_raw) & (global_depth_raw > 1.0e-6)
    valid_done = np.isfinite(global_depth_done) & (global_depth_done > 1.0e-6)
    global_depth_in_vis = draw_rect(draw_rect(colorize_height(global_depth_raw, valid_raw), WIN_BOX, GOLD, 6), crop_global, MAGENTA, 4)
    global_depth_done_vis = draw_rect(draw_rect(colorize_height(global_depth_done, valid_done), WIN_BOX, GOLD, 6), crop_global, MAGENTA, 4)

    rgb_in_window = draw_rect(overlay_mask(rgb_in, invalid_in), CROP_1024, GOLD, 6)
    depth_in_window = draw_rect(colorize_height(depth_in, ~invalid_in), CROP_1024, GOLD, 6)
    rgb_done_window = draw_rect(rgb_done, CROP_4K, GOLD, 10)
    depth_done_vis = colorize_height(depth_done, np.isfinite(depth_done) & (depth_done > 1.0e-6))
    depth_done_window = draw_rect(depth_done_vis, CROP_4K, GOLD, 10)

    rgb_in_crop = np.repeat(np.repeat(rgb_in[cy0:cy1, cx0:cx1], 4, axis=0), 4, axis=1)
    rgb_in_crop = overlay_mask(rgb_in_crop, np.repeat(np.repeat(invalid_in[cy0:cy1, cx0:cx1], 4, axis=0), 4, axis=1))
    depth_in_crop = np.repeat(np.repeat(colorize_height(depth_in, ~invalid_in)[cy0:cy1, cx0:cx1], 4, axis=0), 4, axis=1)
    rgb_done_crop = rgb_done[CROP_4K[1] : CROP_4K[3], CROP_4K[0] : CROP_4K[2]]
    depth_done_crop = depth_done_vis[CROP_4K[1] : CROP_4K[3], CROP_4K[0] : CROP_4K[2]]

    cards = [
        make_dual_image_card(global_rgb_in, global_depth_in_vis, "Observed | Global"),
        make_dual_image_card(rgb_in_window, depth_in_window, "Observed | Window 0356"),
        make_dual_image_card(rgb_in_crop, depth_in_crop, "Observed | Detail Crop"),
        make_dual_image_card(global_rgb_done, global_depth_done_vis, "Completed | Global"),
        make_dual_image_card(rgb_done_window, depth_done_window, "Completed | Window 0356"),
        make_dual_image_card(rgb_done_crop, depth_done_crop, "Completed | Detail Crop"),
    ]

    view_tiles = []
    for az in (0, 45, 90, 135):
        img = np.asarray(Image.open(POINTCLOUD_VIEWS / f"view_az{az:03d}_e60_direct_rgb.png").convert("RGB"), dtype=np.uint8)
        view_tiles.append(make_view_tile(img, f"3D View | az={az}"))

    left_w = max(card.width for card in cards) * 3 + 2 * 18
    right_w = max(tile.width for tile in view_tiles) * 2 + 18
    header_h = 130
    row_gap = 18
    col_gap = 18
    left_h = cards[0].height * 2 + row_gap
    right_h = view_tiles[0].height * 2 + row_gap
    canvas_w = 48 + left_w + 36 + right_w + 48
    canvas_h = header_h + max(left_h, right_h) + 56

    canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((48, 34), "RGB-D Satellite Inpainting", font=font(40, bold=True), fill=TEXT)
    draw.text((48, 84), "From partial orthophoto observations to dense geometry and multi-view 3D appearance", font=font(22, bold=False), fill=MUTED)
    draw.text((canvas_w - right_w - 48, 84), "Backfilled Point Cloud", font=font(24, bold=True), fill=TEXT)

    start_x = 48
    start_y = header_h
    for idx, card in enumerate(cards):
        row = idx // 3
        col = idx % 3
        x = start_x + col * (card.width + col_gap)
        y = start_y + row * (card.height + row_gap)
        put_rounded(canvas, card, (x, y), radius=22)

    view_x0 = 48 + left_w + 36
    view_y0 = header_h + 24
    for idx, tile in enumerate(view_tiles):
        row = idx // 2
        col = idx % 2
        x = view_x0 + col * (tile.width + col_gap)
        y = view_y0 + row * (tile.height + row_gap)
        put_rounded(canvas, tile, (x, y), radius=18)

    out_path = OUT / "teaser_composite.png"
    report_path = REPORT_OUT / "teaser_composite.png"
    canvas.save(out_path)
    canvas.save(report_path)

    summary = {
        "role": "win0356_teaser_composite",
        "output": str(out_path),
        "report_output": str(report_path),
        "window_box_global_xyxy": list(WIN_BOX),
        "crop_box_local_1024_xyxy": list(CROP_1024),
        "crop_box_local_4096_xyxy": list(CROP_4K),
        "pointcloud_view_azimuths": [0, 45, 90, 135],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
