#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("/data/data_jyz/uav/generation_workspace")
OUT = ROOT / "report/figures/depth_pipeline"
OUT.mkdir(parents=True, exist_ok=True)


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


def colorize_height(height: np.ndarray, valid: np.ndarray) -> np.ndarray:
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
    vis[~ok] = np.array([244, 114, 182], dtype=np.uint8)
    return vis


def fit(arr: np.ndarray, width: int) -> np.ndarray:
    h, w = arr.shape[:2]
    out_h = int(round(h * width / float(w)))
    return np.asarray(Image.fromarray(arr).resize((width, out_h), Image.Resampling.LANCZOS))


def tile(arr: np.ndarray, label: str, width: int) -> Image.Image:
    arr = fit(arr, width)
    im = Image.fromarray(arr).convert("RGB")
    out = Image.new("RGB", (im.width + 2, im.height + 34), "white")
    out.paste(im, (1, 33))
    d = ImageDraw.Draw(out)
    d.text((6, 6), label, font=font(20, bold=True), fill=(18, 18, 18))
    d.rectangle((0, 32, out.width - 1, out.height - 1), outline=(214, 214, 214), width=1)
    return out


def save_row(panels: list[Image.Image], path: Path, gap: int = 16) -> None:
    w = sum(p.width for p in panels) + gap * (len(panels) - 1)
    h = max(p.height for p in panels)
    canvas = Image.new("RGB", (w, h), "white")
    x = 0
    for p in panels:
        canvas.paste(p, (x, 0))
        x += p.width + gap
    canvas.save(path)


def save_grid(rows: list[list[Image.Image]], path: Path, hgap: int = 16, vgap: int = 20) -> None:
    row_ws = [sum(p.width for p in row) + hgap * (len(row) - 1) for row in rows]
    row_hs = [max(p.height for p in row) for row in rows]
    canvas = Image.new("RGB", (max(row_ws), sum(row_hs) + vgap * (len(rows) - 1)), "white")
    y = 0
    for row, rh in zip(rows, row_hs):
        x = 0
        for p in row:
            canvas.paste(p, (x, y))
            x += p.width + hgap
        y += rh + vgap
    canvas.save(path)


def main() -> None:
    orig_rgb = np.asarray(Image.open(ROOT / "outputs/birmingham/stage3/85_win0356_latest_canvas_input_v1/win0356_rgb_latest_canvas_input.png").convert("RGB"))
    sr_rgb = np.asarray(Image.open(ROOT / "outputs/birmingham/stage3/124_nb2_superres_win0356_latest_canvas_v3/outputs/4k_jpg_p01_reference_locked/win0356_nb2_4k_jpg_p01_reference_locked_00.png").convert("RGB"))
    depth_4k = np.load(ROOT / "outputs/birmingham/stage3/70_win0356_blank_canvas_center_writeback_v1/height/win0356_blank_canvas_center_writeback_height_4096.npy")
    depth_vis = colorize_height(depth_4k, np.isfinite(depth_4k) & (depth_4k > 1e-6))
    crop = (512, 2048, 2048, 3584)
    sr_crop = sr_rgb[crop[1]:crop[3], crop[0]:crop[2]]
    depth_crop = depth_vis[crop[1]:crop[3], crop[0]:crop[2]]
    save_row(
        [
            tile(orig_rgb, "Input RGB (1024)", 360),
            tile(sr_rgb, "NB2 Super-Resolution (4096)", 360),
            tile(depth_vis, "NDF Dense Height Query (4096)", 360),
            tile(np.concatenate([sr_crop, depth_crop], axis=1), "Detail Crop", 360),
        ],
        OUT / "superres_depth_sampling.png",
    )

    row0 = [
        tile(np.asarray(Image.open(ROOT / "outputs/birmingham/stage3/126_win0356_sensaturban_raw_rerender_v2/render_az000_e60/view_az000_e60_original_v2_rgb.png").convert("RGB")), "Original (az=0)", 320),
        tile(np.asarray(Image.open(ROOT / "outputs/birmingham/stage3/128_win0356_generated_ply_render_v3/render_az000_e60/view_az000_e60_generated_v3_rgb.png").convert("RGB")), "Generated (az=0)", 320),
        tile(np.asarray(Image.open(ROOT / "outputs/birmingham/stage3/127_win0356_sensaturban_plus_generated_overlay_v3/render_az000_e60/view_az000_e60_overlay_v3_rgb.png").convert("RGB")), "Backfilled (az=0)", 320),
    ]
    row1 = [
        tile(np.asarray(Image.open(ROOT / "outputs/birmingham/stage3/126_win0356_sensaturban_raw_rerender_v2/render_az090_e60/view_az090_e60_original_v2_rgb.png").convert("RGB")), "Original (az=90)", 320),
        tile(np.asarray(Image.open(ROOT / "outputs/birmingham/stage3/128_win0356_generated_ply_render_v3/render_az090_e60/view_az090_e60_generated_v3_rgb.png").convert("RGB")), "Generated (az=90)", 320),
        tile(np.asarray(Image.open(ROOT / "outputs/birmingham/stage3/127_win0356_sensaturban_plus_generated_overlay_v3/render_az090_e60/view_az090_e60_overlay_v3_rgb.png").convert("RGB")), "Backfilled (az=90)", 320),
    ]
    save_grid([row0, row1], OUT / "pointcloud_fusion_rendering.png")

    row0 = [
        tile(np.asarray(Image.open(ROOT / "outputs/birmingham/stage3/139_multiview_nb2_wuyinkeji_v1/view_az000_e60/inputs/06_pointcloud_rgb_with_invalid_mask_overlay.png").convert("RGB")), "Input Overlay (az=0)", 360),
        tile(np.asarray(Image.open(ROOT / "outputs/birmingham/stage3/139_multiview_nb2_wuyinkeji_v1/view_az000_e60/aligned/nano_banana2_view_az000_e60_wuyinkeji_v1_00_aligned.png").convert("RGB")), "Inpainted (az=0)", 360),
    ]
    row1 = [
        tile(np.asarray(Image.open(ROOT / "outputs/birmingham/stage3/139_multiview_nb2_wuyinkeji_v1/view_az090_e60/inputs/06_pointcloud_rgb_with_invalid_mask_overlay.png").convert("RGB")), "Input Overlay (az=90)", 360),
        tile(np.asarray(Image.open(ROOT / "outputs/birmingham/stage3/142_multiview_nb2_wuyinkeji_az090_rerun_v2/view_az090_e60/aligned/nano_banana2_view_az090_e60_wuyinkeji_rerun_v2_00_aligned.png").convert("RGB")), "Inpainted (az=90)", 360),
    ]
    save_grid([row0, row1], OUT / "multiview_inpainting.png")

    summary = {
        "role": "depth_pipeline_report_figures",
        "outputs": {
            "superres_depth_sampling": str(OUT / "superres_depth_sampling.png"),
            "pointcloud_fusion_rendering": str(OUT / "pointcloud_fusion_rendering.png"),
            "multiview_inpainting": str(OUT / "multiview_inpainting.png"),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
