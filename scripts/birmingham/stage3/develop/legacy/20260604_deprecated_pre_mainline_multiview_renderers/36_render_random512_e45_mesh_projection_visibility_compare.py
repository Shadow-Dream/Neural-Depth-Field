#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
SOURCE_SUMMARY = ROOT / "outputs/birmingham/stage3/develop/20260603_random512_oblique_angle_compare_develop_only_v1/summary.json"
OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260604_random512_e45_mesh_projection_visibility_compare_develop_only_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Re-render the existing random 512x512 45-degree oblique sample views with the "
            "mesh-projection visibility service, then export comparison sheets. Develop-only."
        )
    )
    parser.add_argument("--source-summary", type=Path, default=SOURCE_SUMMARY)
    parser.add_argument("--render-url", default="http://127.0.0.1:18893/render")
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--timeout", type=float, default=600.0)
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
    canvas = Image.new("RGB", (sum(widths) + spacing * (len(images) - 1), max(heights) + label_h), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for img, label in zip(images, labels):
        canvas.paste(img, (x, label_h))
        draw.text((x + 8, 6), label, fill=(230, 230, 230))
        x += img.width + spacing
    return canvas


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    source = load_json(args.source_summary)
    rows = [row for row in source["rows"] if float(row["pitch_deg_down_from_horizontal"]) == 45.0]
    if len(rows) != 4:
        raise ValueError(f"Expected 4 e45 rows, found {len(rows)}")

    render_rows: list[dict] = []
    started = time.perf_counter()
    review_dir = args.outdir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)

    before_after_cells: list[Image.Image] = []
    diagnostics_cells: list[Image.Image] = []
    for row in rows:
        cam = row["render_result"]["camera"]
        tag = f"{row['tile_tag']}_az{int(round(row['azimuth_deg'])):03d}_e45_mesh_projection_visibility"
        payload = {
            "tag": tag,
            "eye_xyz": cam["eye_xyz"],
            "target_xyz": cam["target_xyz"],
            "up_xyz": cam["up_xyz"],
            "image_width": int(row["render_result"]["image"]["width"]),
            "image_height": int(row["render_result"]["image"]["height"]),
            "fov_deg": float(cam["fov_deg"]),
            "znear": float(cam["znear"]),
            "zfar": float(cam["zfar"]),
            "point_size_px": float(row["render_result"]["image"]["point_size_px"]),
            "background_rgb": row["render_result"]["image"]["background_rgb"],
            "projection_error_threshold_m": 0.5,
            "mesh_visibility_epsilon_m": 0.2,
        }
        result = post_json(args.render_url, payload, timeout=args.timeout)
        before = Image.open(ROOT / row["render_result"]["outputs"]["rgb_png"]).convert("RGB")
        full = Image.open(Path(result["outputs"]["points_full_rgb_png"])).convert("RGB")
        front = Image.open(Path(result["outputs"]["frontface_rgb_png"])).convert("RGB")
        final = Image.open(Path(result["outputs"]["final_rgb_png"])).convert("RGB")
        zmono = Image.open(Path(result["outputs"]["zmono_mesh_depth_png"])).convert("RGB")
        projerr = Image.open(Path(result["outputs"]["projection_error_png"])).convert("RGB")
        rejected = Image.open(Path(result["outputs"]["rejected_png"])).convert("RGB")

        before_after = tile_to_cell_image(
            [before, final],
            [f"{row['tile_tag']} before", f"{row['tile_tag']} final"],
        )
        before_after_path = review_dir / f"{row['tile_tag']}_before_after.png"
        before_after.save(before_after_path)
        before_after_cells.append(before_after)

        diagnostics = tile_to_cell_image(
            [full, front, zmono, projerr, rejected, final],
            [f"{row['tile_tag']} full", "frontface", "zmono depth", "proj error", "rejected", "final"],
        )
        diagnostics_path = review_dir / f"{row['tile_tag']}_diagnostics.png"
        diagnostics.save(diagnostics_path)
        diagnostics_cells.append(diagnostics)

        render_rows.append(
            {
                "tile_tag": row["tile_tag"],
                "azimuth_deg": float(row["azimuth_deg"]),
                "pitch_deg_down_from_horizontal": 45.0,
                "source_before_rgb": row["render_result"]["outputs"]["rgb_png"],
                "render_result": result,
                "review_outputs": {
                    "before_after_png": str(before_after_path),
                    "diagnostics_png": str(diagnostics_path),
                },
            }
        )

    def stack_rows(cells: list[Image.Image], out_path: Path) -> None:
        spacing = 20
        width = max(img.width for img in cells)
        height = sum(img.height for img in cells) + spacing * (len(cells) - 1)
        canvas = Image.new("RGB", (width, height), (8, 8, 8))
        y = 0
        for img in cells:
            canvas.paste(img, (0, y))
            y += img.height + spacing
        canvas.save(out_path)

    before_after_sheet = review_dir / "before_after_contact_sheet.png"
    diagnostics_sheet = review_dir / "diagnostics_contact_sheet.png"
    stack_rows(before_after_cells, before_after_sheet)
    stack_rows(diagnostics_cells, diagnostics_sheet)

    summary = {
        "role": "random512_e45_mesh_projection_visibility_compare",
        "develop_only": True,
        "do_not_use_as_default": True,
        "camera_semantics": "degrees_down_from_horizontal",
        "inputs": {
            "source_summary": str(args.source_summary.resolve()),
            "render_url": args.render_url,
        },
        "counts": {
            "render_count": len(render_rows),
        },
        "timing_ms": {
            "wall_time_total": (time.perf_counter() - started) * 1000.0,
            "request_total_avg": float(np.mean([row["render_result"]["timing_ms"]["request_total"] for row in render_rows])),
            "render_total_avg": float(np.mean([row["render_result"]["timing_ms"]["render_total"] for row in render_rows])),
        },
        "outputs": {
            "before_after_contact_sheet_png": str(before_after_sheet),
            "diagnostics_contact_sheet_png": str(diagnostics_sheet),
        },
        "rows": render_rows,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
