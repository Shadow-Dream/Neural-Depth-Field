#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path("/data/data_jyz/uav/generation_workspace")
SOURCE_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/20260604_random512_e45_mesh_projection_visibility_compare_develop_only_v1/summary.json"
OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260604_r18_c10_threshold_sweep_red_invalid_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render r18_c10 under multiple nearest-visible-mesh thresholds with invalid pixels shown in red."
    )
    parser.add_argument("--source-summary", type=Path, default=SOURCE_SUMMARY)
    parser.add_argument("--render-url", default="http://127.0.0.1:18893/render")
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.15, 0.20, 0.25, 0.30, 0.40, 0.50])
    parser.add_argument("--timeout", type=float, default=1800.0)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def post_json(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    data = json.loads(body)
    if not data.get("ok", False):
        raise RuntimeError(data.get("error", "render service returned ok=false"))
    return data["result"]


def tile_to_cell_image(images: list[Image.Image], labels: list[str], spacing: int = 12, label_h: int = 28) -> Image.Image:
    widths = [img.width for img in images]
    heights = [img.height for img in images]
    canvas = Image.new("RGB", (sum(widths) + spacing * (len(images) - 1), max(heights) + label_h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for img, label in zip(images, labels):
        canvas.paste(img, (x, label_h))
        draw.text((x + 8, 6), label, fill=(235, 235, 235))
        x += img.width + spacing
    return canvas


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    review_dir = args.outdir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)

    source = load_json(args.source_summary)
    row = next(item for item in source["rows"] if item["tile_tag"] == "r18_c10")
    cam = row["render_result"]["camera"]
    base_image = row["render_result"]["image"]
    before = Image.open(ROOT / row["source_before_rgb"]).convert("RGB")

    cells: list[Image.Image] = []
    result_rows: list[dict] = []
    started = time.perf_counter()
    for thr in sorted({float(x) for x in args.thresholds}):
        tag = f"r18_c10_thr{str(thr).replace('.', 'p')}_red_invalid"
        payload = {
            "tag": tag,
            "eye_xyz": cam["eye_xyz"],
            "target_xyz": cam["target_xyz"],
            "up_xyz": cam["up_xyz"],
            "image_width": int(base_image["width"]),
            "image_height": int(base_image["height"]),
            "fov_deg": float(cam["fov_deg"]),
            "znear": float(cam["znear"]),
            "zfar": float(cam["zfar"]),
            "point_size_px": float(base_image["point_size_px"]),
            "background_rgb": [255, 0, 0],
            "projection_error_threshold_m": thr,
            "mesh_visibility_epsilon_m": 0.2,
        }
        result = post_json(args.render_url, payload, timeout=args.timeout)
        final_rgb = Image.open(Path(result["outputs"]["final_rgb_png"])).convert("RGB")
        rejected = Image.open(Path(result["outputs"]["rejected_png"])).convert("RGB")
        cell = tile_to_cell_image(
            [before, final_rgb, rejected],
            [f"r18_c10 before", f"thr={thr:.2f} final", "rejected mask"],
        )
        cell_path = review_dir / f"r18_c10_thr_{str(thr).replace('.', 'p')}_compare.png"
        cell.save(cell_path)
        cells.append(cell)
        result_rows.append(
            {
                "threshold_m": thr,
                "render_result": result,
                "review_compare_png": str(cell_path),
            }
        )

    spacing = 20
    width = max(img.width for img in cells)
    height = sum(img.height for img in cells) + spacing * (len(cells) - 1)
    canvas = Image.new("RGB", (width, height), (8, 8, 8))
    y = 0
    for img in cells:
        canvas.paste(img, (0, y))
        y += img.height + spacing
    contact_path = review_dir / "r18_c10_threshold_sweep_red_invalid_contact_sheet.png"
    canvas.save(contact_path)

    summary = {
        "role": "r18_c10_threshold_sweep_red_invalid",
        "develop_only": True,
        "do_not_use_as_default": True,
        "source_summary": str(args.source_summary.resolve()),
        "render_url": args.render_url,
        "thresholds_m": sorted({float(x) for x in args.thresholds}),
        "background_rgb": [255, 0, 0],
        "wall_time_s": time.perf_counter() - started,
        "outputs": {
            "contact_sheet_png": str(contact_path),
        },
        "rows": result_rows,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
