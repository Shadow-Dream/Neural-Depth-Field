#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import shutil
import time
from io import BytesIO
from pathlib import Path
from urllib import request

import numpy as np
from PIL import Image, ImageChops, ImageFilter


Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
PLAN_JSON = ROOT / "outputs/birmingham/stage3/develop/20260602_birmingham_land_tiles_1024_fourview_develop_only_v1/plan.json"
BATCH16_SUMMARY = (
    ROOT
    / "outputs/birmingham/stage3/develop/20260603_birmingham_opengl_render_service_develop_only_v1"
    / "batch16_first16_land_tiles_4views/summary.json"
)
DEFAULT_OUTDIR = (
    ROOT
    / "outputs/birmingham/stage3/develop/20260603_batch16_plus_win0356_rgb_dataset_tree_sam3_v1"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extend the existing 16-tile render batch with extra win0356-neighborhood views, "
            "gather all RGBs into one dataset folder, and extract tree masks via the local SAM3 service."
        )
    )
    parser.add_argument("--plan-json", type=Path, default=PLAN_JSON)
    parser.add_argument("--batch16-summary", type=Path, default=BATCH16_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--render-service-url", default="http://127.0.0.1:18890/render")
    parser.add_argument("--sam3-service-url", default="http://127.0.0.1:8765/infer")
    parser.add_argument("--image-width", type=int, default=1024)
    parser.add_argument("--image-height", type=int, default=768)
    parser.add_argument("--tree-prompt", default="tree")
    parser.add_argument(
        "--extra-tile-tags",
        nargs="+",
        default=["r03_c09", "r03_c08", "r03_c10", "r02_c09", "r04_c09"],
        help="Extra develop-only tiles near win0356 center.",
    )
    parser.add_argument(
        "--view-tags",
        nargs="+",
        default=["az000", "az090", "az180", "az270"],
    )
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def post_json(url: str, payload: dict, timeout: float) -> dict:
    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_render(render_url: str, tile_tag: str, view_tag: str, width: int, height: int, timeout: float) -> dict:
    payload = {
        "preset": {"tile_tag": tile_tag, "view_tag": view_tag},
        "image_width": width,
        "image_height": height,
        "tag": f"{tile_tag}_{view_tag}",
    }
    data = post_json(render_url, payload, timeout)
    if not data.get("ok"):
        raise RuntimeError(f"Render service failed for {tile_tag} {view_tag}: {data}")
    return data["result"]


def unpack_masks_little(packed_b64: str, count: int, height: int, width: int) -> np.ndarray:
    if count <= 0 or not packed_b64:
        return np.zeros((0, height, width), dtype=bool)
    packed = np.frombuffer(base64.b64decode(packed_b64), dtype=np.uint8)
    bits = np.unpackbits(packed, bitorder="little")
    need = count * height * width
    if bits.size < need:
        raise ValueError(f"packed SAM3 mask too short: got {bits.size}, need {need}")
    return bits[:need].reshape(count, height, width).astype(bool)


def call_sam3_tree(service_url: str, image_path: Path, prompt: str, timeout: float) -> dict:
    payload = {
        "image": base64.b64encode(image_path.read_bytes()).decode("utf-8"),
        "text_prompt": prompt,
    }
    return post_json(service_url, payload, timeout)


def overlay_mask(rgb: Image.Image, mask: Image.Image, color: tuple[int, int, int], alpha: float) -> Image.Image:
    color_img = Image.new("RGB", rgb.size, color)
    colored = Image.composite(color_img, rgb, mask)
    overlay = Image.blend(rgb, colored, alpha)
    edge = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(5)), mask.filter(ImageFilter.MinFilter(5)))
    edge_img = Image.new("RGB", rgb.size, (255, 255, 0))
    return Image.composite(edge_img, overlay, edge)


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rgb_dir = args.outdir / "rgb"
    tree_mask_dir = args.outdir / "tree_mask"
    tree_overlay_dir = args.outdir / "tree_overlay"
    sam3_json_dir = args.outdir / "sam3_response"
    render_json_dir = args.outdir / "render_meta"
    for path in [rgb_dir, tree_mask_dir, tree_overlay_dir, sam3_json_dir, render_json_dir]:
        path.mkdir(parents=True, exist_ok=True)

    plan = load_json(args.plan_json)
    plan_by_tile = {tile["tile_tag"]: tile for tile in plan["tiles"]}
    batch16 = load_json(args.batch16_summary)

    base_rows = list(batch16["renders"])
    extra_rows: list[dict] = []

    for tile_tag in args.extra_tile_tags:
        tile = plan_by_tile.get(tile_tag)
        if tile is None:
            raise KeyError(f"Unknown tile tag in plan: {tile_tag}")
        for view_tag in args.view_tags:
            started = time.perf_counter()
            result = call_render(
                render_url=args.render_service_url,
                tile_tag=tile_tag,
                view_tag=view_tag,
                width=int(args.image_width),
                height=int(args.image_height),
                timeout=float(args.timeout),
            )
            render_meta = {
                "tile_tag": tile_tag,
                "view_tag": view_tag,
                "source": "extra_win0356_neighborhood",
                **result,
            }
            extra_rows.append(
                {
                    "tile_tag": tile_tag,
                    "view_tag": view_tag,
                    "timing_ms": result["timing_ms"],
                    "candidate_tile_count": result["candidate_tile_count"],
                    "candidate_points": result["candidate_points"],
                    "written_pixels": result["written_pixels"],
                    "outputs": result["outputs"],
                    "http_elapsed_ms_client": (time.perf_counter() - started) * 1000.0,
                    "source": "extra_win0356_neighborhood",
                }
            )
            (render_json_dir / f"{tile_tag}_{view_tag}.json").write_text(json.dumps(render_meta, indent=2), encoding="utf-8")

    all_rows = []
    for row in base_rows:
        item = dict(row)
        item["source"] = "batch16_base"
        all_rows.append(item)
    all_rows.extend(extra_rows)

    dataset_rows = []
    tree_color = (0, 220, 70)
    for row in all_rows:
        tile_tag = row["tile_tag"]
        view_tag = row["view_tag"]
        stem = f"{tile_tag}_{view_tag}"
        src_rgb = Path(row["outputs"]["rgb_png"])
        dst_rgb = rgb_dir / f"{stem}.png"
        shutil.copy2(src_rgb, dst_rgb)

        sam_started = time.perf_counter()
        payload = call_sam3_tree(args.sam3_service_url, dst_rgb, args.tree_prompt, float(args.timeout))
        sam_elapsed_ms = (time.perf_counter() - sam_started) * 1000.0

        rgb = Image.open(dst_rgb).convert("RGB")
        w, h = rgb.size
        result = payload["results"][0] if payload.get("results") else {"prompt": args.tree_prompt, "boxes": [], "scores": [], "masks": {"count": 0, "packed": ""}}
        masks_payload = result.get("masks") or {}
        count = int(masks_payload.get("count") or 0)
        masks = unpack_masks_little(str(masks_payload.get("packed") or ""), count, h, w)
        union = masks.any(axis=0) if count > 0 else np.zeros((h, w), dtype=bool)
        union_img = Image.fromarray((union.astype(np.uint8) * 255), mode="L")
        overlay = overlay_mask(rgb, union_img, tree_color, float(args.alpha))

        mask_path = tree_mask_dir / f"{stem}_tree_mask.png"
        overlay_path = tree_overlay_dir / f"{stem}_tree_overlay.png"
        response_path = sam3_json_dir / f"{stem}_tree_response.json"
        union_img.save(mask_path)
        overlay.save(overlay_path)
        response_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        dataset_rows.append(
            {
                "tile_tag": tile_tag,
                "view_tag": view_tag,
                "source": row["source"],
                "rgb": str(dst_rgb),
                "tree_mask": str(mask_path),
                "tree_overlay": str(overlay_path),
                "sam3_response": str(response_path),
                "render_timing_ms": row["timing_ms"],
                "sam3_elapsed_ms": sam_elapsed_ms,
                "tree_mask_count": count,
                "tree_mask_pixels": int(union.sum()),
                "tree_mask_ratio": float(union.mean()),
                "tree_boxes": result.get("boxes", []),
                "tree_scores": result.get("scores", []),
            }
        )

    summary = {
        "role": "batch16_plus_win0356_rgb_dataset_tree_sam3",
        "develop_only": True,
        "do_not_use_as_default": True,
        "camera_semantics": "60deg_down_from_horizontal",
        "inputs": {
            "plan_json": str(args.plan_json),
            "batch16_summary": str(args.batch16_summary),
            "render_service_url": args.render_service_url,
            "sam3_service_url": args.sam3_service_url,
        },
        "counts": {
            "base_render_count": len(base_rows),
            "extra_render_count": len(extra_rows),
            "dataset_rgb_count": len(dataset_rows),
        },
        "extra_tile_tags": list(args.extra_tile_tags),
        "view_tags": list(args.view_tags),
        "outputs": {
            "rgb_dir": str(rgb_dir),
            "tree_mask_dir": str(tree_mask_dir),
            "tree_overlay_dir": str(tree_overlay_dir),
            "sam3_response_dir": str(sam3_json_dir),
            "render_meta_dir": str(render_json_dir),
        },
        "rows": dataset_rows,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "role": summary["role"],
                "counts": summary["counts"],
                "outputs": summary["outputs"],
                "extra_tile_tags": summary["extra_tile_tags"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
