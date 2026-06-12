#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("/data/data_jyz/uav/generation_workspace")
OUT = ROOT / "outputs/birmingham/stage3/115_multiview_nb2_inputs_v1"

VIEWS = [
    {
        "name": "view_az000_e60",
        "rgb": ROOT / "outputs/birmingham/stage3/112_win0356_generated_ply_render_v2_az0/view_az000_e60_generated_v2_ply_rgb.png",
        "depth": ROOT / "outputs/birmingham/stage3/112_win0356_generated_ply_render_v2_az0/view_az000_e60_generated_v2_ply_depth.npy",
        "mask": ROOT / "outputs/birmingham/stage3/112_win0356_generated_ply_render_v2_az0/view_az000_e60_generated_v2_ply_mask.png",
    },
    {
        "name": "view_az090_e60",
        "rgb": ROOT / "outputs/birmingham/stage3/113_win0356_generated_ply_render_v2_az90/view_az090_e60_generated_v2_ply_rgb.png",
        "depth": ROOT / "outputs/birmingham/stage3/113_win0356_generated_ply_render_v2_az90/view_az090_e60_generated_v2_ply_depth.npy",
        "mask": ROOT / "outputs/birmingham/stage3/113_win0356_generated_ply_render_v2_az90/view_az090_e60_generated_v2_ply_mask.png",
    },
]

PROMPT = (
    "The first image is a incomplete RGB view of a town captured by an UAV. "
    "The second image is the rough predicted depth. And the third image is a "
    "mask denoting the valid (black) and invalid (green) region in the RGB view. "
    "Please inpaint the invalid area (marked by green color as in the mask) in the RGB view, "
    "and keep the original geometry and material (which means, keep the valid area unchanged)."
)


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


def depth_to_u8(depth: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    valid = valid_mask > 0
    out = np.zeros(depth.shape, dtype=np.uint8)
    if not valid.any():
        return out
    vals = depth[valid]
    near = float(np.percentile(vals, 1))
    far = float(np.percentile(vals, 99))
    if not np.isfinite(near) or not np.isfinite(far) or far <= near:
        near = float(vals.min())
        far = float(vals.max()) if float(vals.max()) > near else near + 1.0
    d = np.clip(depth, near, far)
    norm = np.zeros_like(depth, dtype=np.float32)
    norm[valid] = (far - d[valid]) / (far - near + 1.0e-6)
    out[valid] = np.clip(norm[valid] * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def green_mask(mask: np.ndarray) -> np.ndarray:
    out = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    out[mask] = np.array([0, 255, 0], dtype=np.uint8)
    return out


def overlay_green(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    green = np.array([0, 255, 0], dtype=np.float32)
    out[mask] = out[mask] * (1.0 - alpha) + green * alpha
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def add_label(img: Image.Image, text: str) -> Image.Image:
    canvas = Image.new("RGB", (img.width, img.height + 30), "white")
    canvas.paste(img, (0, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), text, fill="black", font=font(18, bold=False))
    return canvas


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary_views = []

    for view in VIEWS:
        view_dir = OUT / view["name"]
        view_dir.mkdir(parents=True, exist_ok=True)

        rgb = np.asarray(Image.open(view["rgb"]).convert("RGB"), dtype=np.uint8)
        depth = np.load(view["depth"]).astype(np.float32)
        observed_mask = np.asarray(Image.open(view["mask"]).convert("L")) > 127
        invalid_mask = ~observed_mask

        rgb_path = view_dir / "01_pointcloud_rgb.png"
        depth_npy_path = view_dir / "02_pointcloud_depth.npy"
        depth_png_path = view_dir / "02_pointcloud_depth.png"
        invalid_bin_path = view_dir / "03_invalid_mask_inside_region.png"
        invalid_green_path = view_dir / "03_invalid_mask_inside_region_green.png"
        mesh_depth_npy_path = view_dir / "05_mesh_depth.npy"
        mesh_depth_png_path = view_dir / "05_mesh_depth.png"
        overlay_path = view_dir / "06_pointcloud_rgb_with_invalid_mask_overlay.png"
        review_path = view_dir / "review_sheet.png"
        prompt_path = view_dir / "prompt.txt"
        manifest_path = view_dir / "input_manifest.json"

        Image.fromarray(rgb).save(rgb_path)
        np.save(depth_npy_path, depth.astype(np.float32))
        Image.fromarray(depth_to_u8(depth, observed_mask)).save(depth_png_path)
        Image.fromarray((invalid_mask.astype(np.uint8) * 255), mode="L").save(invalid_bin_path)
        Image.fromarray(green_mask(invalid_mask), mode="RGB").save(invalid_green_path)
        # For this prep-only stage, reuse the point-cloud depth as the rough depth input.
        np.save(mesh_depth_npy_path, depth.astype(np.float32))
        Image.fromarray(depth_to_u8(depth, observed_mask)).save(mesh_depth_png_path)
        Image.fromarray(overlay_green(rgb, invalid_mask), mode="RGB").save(overlay_path)

        prompt_path.write_text(PROMPT + "\n", encoding="utf-8")
        manifest = {
            "prompt": str(prompt_path),
            "input_dir": str(view_dir),
            "image_order": [
                {"index": 1, "role": "green_overlay_rgb", "path": str(overlay_path)},
                {"index": 2, "role": "mesh_depth", "path": str(mesh_depth_png_path)},
                {"index": 3, "role": "green_invalid_mask", "path": str(invalid_green_path)},
            ],
            "comparison_original_rgb": str(rgb_path),
            "comparison_binary_invalid_mask": str(invalid_bin_path),
            "aspect_ratio": "4:3",
            "timeout": 900,
            "output_prefix": f"nano_banana2_stage11_{view['name']}",
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        panels = [
            add_label(Image.open(rgb_path).convert("RGB"), "01 Pointcloud RGB"),
            add_label(Image.open(depth_png_path).convert("RGB"), "02 Pointcloud Depth"),
            add_label(Image.open(invalid_green_path).convert("RGB"), "03 Invalid Mask"),
            add_label(Image.open(overlay_path).convert("RGB"), "06 RGB + Invalid Overlay"),
        ]
        w = max(p.width for p in panels)
        h = max(p.height for p in panels)
        gap = 12
        sheet = Image.new("RGB", (2 * w + gap, 2 * h + gap), "white")
        for idx, panel in enumerate(panels):
            x = (idx % 2) * (w + gap)
            y = (idx // 2) * (h + gap)
            sheet.paste(panel, (x, y))
        sheet.save(review_path)

        summary_views.append(
            {
                "name": view["name"],
                "invalid_pixels": int(invalid_mask.sum()),
                "invalid_ratio": float(invalid_mask.mean()),
                "input_manifest": str(manifest_path),
                "review_sheet": str(review_path),
            }
        )

    summary = {"role": "multiview_nb2_inputs", "views": summary_views}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
