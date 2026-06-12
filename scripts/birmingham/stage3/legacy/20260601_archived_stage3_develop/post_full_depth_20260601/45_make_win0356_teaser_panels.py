#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
OUT = ROOT / "outputs/birmingham/stage3/77_win0356_teaser_panels_v1"
REPORT_OUT = ROOT / "report/figures/teaser"

GLOBAL_RGB = ROOT / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
GLOBAL_DEPTH_RAW = ROOT / "outputs/birmingham/stage3/12_water_prefilled_depth_stage2_completed_v1/height/stage3_water_prefilled_height_m.npy"
GLOBAL_DEPTH_DONE = ROOT / "outputs/birmingham/stage3/68_d2_fixed_window_true_invalid_completion_clean_v1/height/stage3_d2_fixed_window_completed_height_m.npy"

WIN0356_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/01_initial_input_win0356_v1/summary.json"
WIN0356_RGB_INPUT = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/01_initial_input_win0356_v1/win0356_rgb_initial_input.png"
WIN0356_DEPTH_INPUT = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/01_initial_input_win0356_v1/win0356_height_initial_input.npy"
WIN0356_INVALID_MASK = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/01_initial_input_win0356_v1/win0356_height_invalid_mask_initial_input.png"

WIN0356_RGB_DONE = ROOT / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/02_nb2_superres_win0356_v1/outputs/4k_jpg_p01_reference_locked/win0356_nb2_4k_jpg_p01_reference_locked_00.png"
WIN0356_DEPTH_DONE = ROOT / "outputs/birmingham/stage3/70_win0356_blank_canvas_center_writeback_v1/height/win0356_blank_canvas_center_writeback_height_4096.npy"

POINTCLOUD_VIEWS = ROOT / "outputs/birmingham/stage3/74_win0356_render_e60_direct_8views_v1"

WIN_BOX = (6400, 512, 7424, 1536)
CROP_1024 = (128, 512, 512, 896)
CROP_4K = tuple(v * 4 for v in CROP_1024)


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


def draw_rect(img: np.ndarray, box: tuple[int, int, int, int], color: tuple[int, int, int], width: int = 3) -> np.ndarray:
    out = img.copy()
    x0, y0, x1, y1 = box
    cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), color, width, lineType=cv2.LINE_AA)
    return out


def overlay_mask(img: np.ndarray, mask: np.ndarray, color=(255, 0, 255), alpha: float = 0.5) -> np.ndarray:
    out = img.astype(np.float32).copy()
    out[mask] = out[mask] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def panel(img: np.ndarray, label: str, width: int) -> Image.Image:
    im = Image.fromarray(img).convert("RGB")
    scale = width / float(im.width)
    im = im.resize((width, int(round(im.height * scale))), Image.Resampling.LANCZOS)
    header = 34
    canvas = Image.new("RGB", (im.width, im.height + header), "white")
    canvas.paste(im, (0, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), label, fill="black", font=font(18, bold=False))
    return canvas


def save_contact_sheet(images: list[Image.Image], cols: int, out_path: Path, bg="white", gap: int = 12) -> None:
    if not images:
        return
    cell_w = max(im.width for im in images)
    cell_h = max(im.height for im in images)
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w + (cols - 1) * gap, rows * cell_h + (rows - 1) * gap), bg)
    for idx, im in enumerate(images):
        x = (idx % cols) * (cell_w + gap)
        y = (idx // cols) * (cell_h + gap)
        sheet.paste(im, (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.mkdir(parents=True, exist_ok=True)

    global_rgb = np.asarray(Image.open(GLOBAL_RGB).convert("RGB"), dtype=np.uint8)
    global_depth_raw = np.load(GLOBAL_DEPTH_RAW).astype(np.float32)
    global_depth_done = np.load(GLOBAL_DEPTH_DONE).astype(np.float32)

    win_summary = json.loads(WIN0356_SUMMARY.read_text(encoding="utf-8"))
    _ = win_summary
    rgb_in = np.asarray(Image.open(WIN0356_RGB_INPUT).convert("RGB"), dtype=np.uint8)
    depth_in = np.load(WIN0356_DEPTH_INPUT).astype(np.float32)
    invalid_in = np.asarray(Image.open(WIN0356_INVALID_MASK).convert("L")) > 127
    rgb_done = np.asarray(Image.open(WIN0356_RGB_DONE).convert("RGB"), dtype=np.uint8)
    depth_done = np.load(WIN0356_DEPTH_DONE).astype(np.float32)

    # Global -> window -> crop
    gx0, gy0, gx1, gy1 = WIN_BOX
    cx0, cy0, cx1, cy1 = CROP_1024
    crop_global = (gx0 + cx0, gy0 + cy0, gx0 + cx1, gy0 + cy1)

    global_rgb_in = draw_rect(draw_rect(global_rgb, WIN_BOX, (255, 196, 0), 4), crop_global, (255, 0, 255), 3)
    global_rgb_done = global_rgb_in.copy()

    valid_raw = np.isfinite(global_depth_raw) & (global_depth_raw > 1.0e-6)
    valid_done = np.isfinite(global_depth_done) & (global_depth_done > 1.0e-6)
    global_depth_in_vis = draw_rect(draw_rect(colorize_height(global_depth_raw, valid_raw), WIN_BOX, (255, 196, 0), 4), crop_global, (255, 0, 255), 3)
    global_depth_done_vis = draw_rect(draw_rect(colorize_height(global_depth_done, valid_done), WIN_BOX, (255, 196, 0), 4), crop_global, (255, 0, 255), 3)

    rgb_in_window = draw_rect(overlay_mask(rgb_in, invalid_in), CROP_1024, (255, 196, 0), 4)
    depth_in_window = draw_rect(colorize_height(depth_in, ~invalid_in), CROP_1024, (255, 196, 0), 4)
    rgb_done_window = draw_rect(rgb_done, CROP_4K, (255, 196, 0), 8)
    depth_done_window = draw_rect(colorize_height(depth_done, np.isfinite(depth_done) & (depth_done > 1.0e-6)), CROP_4K, (255, 196, 0), 8)

    rgb_in_crop = np.repeat(np.repeat(rgb_in[cy0:cy1, cx0:cx1], 4, axis=0), 4, axis=1)
    rgb_in_crop = overlay_mask(rgb_in_crop, np.repeat(np.repeat(invalid_in[cy0:cy1, cx0:cx1], 4, axis=0), 4, axis=1))
    depth_in_crop = np.repeat(np.repeat(colorize_height(depth_in, ~invalid_in)[cy0:cy1, cx0:cx1], 4, axis=0), 4, axis=1)
    rgb_done_crop = rgb_done[CROP_4K[1] : CROP_4K[3], CROP_4K[0] : CROP_4K[2]]
    depth_done_vis = colorize_height(depth_done, np.isfinite(depth_done) & (depth_done > 1.0e-6))
    depth_done_crop = depth_done_vis[CROP_4K[1] : CROP_4K[3], CROP_4K[0] : CROP_4K[2]]

    width_global = 480
    width_window = 480
    width_crop = 480
    progression_panels = [
        panel(global_rgb_in, "Input RGB | Global", width_global),
        panel(rgb_in_window, "Input RGB | Window", width_window),
        panel(rgb_in_crop, "Input RGB | Crop", width_crop),
        panel(global_rgb_done, "Completed RGB | Global", width_global),
        panel(rgb_done_window, "Completed RGB | Window", width_window),
        panel(rgb_done_crop, "Completed RGB | Crop", width_crop),
        panel(global_depth_in_vis, "Input Depth | Global", width_global),
        panel(depth_in_window, "Input Depth | Window", width_window),
        panel(depth_in_crop, "Input Depth | Crop", width_crop),
        panel(global_depth_done_vis, "Completed Depth | Global", width_global),
        panel(depth_done_window, "Completed Depth | Window", width_window),
        panel(depth_done_crop, "Completed Depth | Crop", width_crop),
    ]
    progression_path = OUT / "teaser_progress_rgb_depth.png"
    save_contact_sheet(progression_panels, cols=3, out_path=progression_path)
    save_contact_sheet(progression_panels, cols=3, out_path=REPORT_OUT / "teaser_progress_rgb_depth.png")

    # Point cloud view strip: reuse existing direct renders
    pc_views = []
    for az in (0, 45, 90, 135):
        path = POINTCLOUD_VIEWS / f"view_az{az:03d}_e60_direct_rgb.png"
        img = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        pc_views.append(panel(img, f"Point Cloud | az={az}", 420))
    pointcloud_path = OUT / "teaser_pointcloud_views.png"
    save_contact_sheet(pc_views, cols=2, out_path=pointcloud_path)
    save_contact_sheet(pc_views, cols=2, out_path=REPORT_OUT / "teaser_pointcloud_views.png")

    summary = {
        "role": "win0356_teaser_panels",
        "progress_rgb_depth": str(progression_path),
        "pointcloud_views": str(pointcloud_path),
        "report_outputs": {
            "progress_rgb_depth": str(REPORT_OUT / "teaser_progress_rgb_depth.png"),
            "pointcloud_views": str(REPORT_OUT / "teaser_pointcloud_views.png"),
        },
        "sources": {
            "global_rgb": str(GLOBAL_RGB),
            "global_depth_raw": str(GLOBAL_DEPTH_RAW),
            "global_depth_done": str(GLOBAL_DEPTH_DONE),
            "window_rgb_input": str(WIN0356_RGB_INPUT),
            "window_depth_input": str(WIN0356_DEPTH_INPUT),
            "window_rgb_done_4k": str(WIN0356_RGB_DONE),
            "window_depth_done_4k": str(WIN0356_DEPTH_DONE),
            "pointcloud_views_dir": str(POINTCLOUD_VIEWS),
        },
        "window_box_global_xyxy": list(WIN_BOX),
        "crop_box_local_1024_xyxy": list(CROP_1024),
        "crop_box_local_4096_xyxy": list(CROP_4K),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
