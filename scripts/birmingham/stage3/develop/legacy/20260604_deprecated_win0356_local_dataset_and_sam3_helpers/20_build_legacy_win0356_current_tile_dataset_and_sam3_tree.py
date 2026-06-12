#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import shutil
import time
from pathlib import Path
from urllib import request

import numpy as np
from PIL import Image, ImageChops, ImageFilter


Image.MAX_IMAGE_PIXELS = None


ROOT = Path("/data/data_jyz/uav/generation_workspace")
PLAN_JSON = ROOT / "outputs/birmingham/stage3/develop/20260602_birmingham_land_tiles_1024_fourview_develop_only_v1/plan.json"
LEGACY_WIN0356_SUMMARY = ROOT / "outputs/birmingham/stage3/07_win0356_overlay_on_sensaturban_raw_v1/summary.json"
DEFAULT_OUTDIR = ROOT / "outputs/birmingham/stage3/develop/20260603_legacy_win0356_current_tiles_tree_sam3_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a dataset for the current 1024x1024 tiles that intersect the legacy win0356 footprint, "
            "render their 4 preset views, gather RGBs into one folder, and extract tree masks via local SAM3."
        )
    )
    parser.add_argument("--plan-json", type=Path, default=PLAN_JSON)
    parser.add_argument("--legacy-summary", type=Path, default=LEGACY_WIN0356_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--render-service-url", default="http://127.0.0.1:18890/render")
    parser.add_argument("--sam3-service-url", default="http://127.0.0.1:8765/infer")
    parser.add_argument("--image-width", type=int, default=1024)
    parser.add_argument("--image-height", type=int, default=768)
    parser.add_argument("--view-tags", nargs="+", default=["az000", "az090", "az180", "az270"])
    parser.add_argument("--tree-prompt", default="tree")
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


def render_preset(render_url: str, tile_tag: str, view_tag: str, width: int, height: int, timeout: float) -> dict:
    payload = {
        "preset": {"tile_tag": tile_tag, "view_tag": view_tag},
        "image_width": width,
        "image_height": height,
        "tag": f"{tile_tag}_{view_tag}",
    }
    response = post_json(render_url, payload, timeout)
    if not response.get("ok"):
        raise RuntimeError(f"Render failed for {tile_tag} {view_tag}: {response}")
    return response["result"]


def sam3_infer_tree(service_url: str, image_path: Path, prompt: str, timeout: float) -> dict:
    payload = {
        "image": base64.b64encode(image_path.read_bytes()).decode("utf-8"),
        "text_prompt": prompt,
    }
    return post_json(service_url, payload, timeout)


def unpack_masks_little(packed_b64: str, count: int, height: int, width: int) -> np.ndarray:
    if count <= 0 or not packed_b64:
        return np.zeros((0, height, width), dtype=bool)
    packed = np.frombuffer(base64.b64decode(packed_b64), dtype=np.uint8)
    bits = np.unpackbits(packed, bitorder="little")
    need = count * height * width
    if bits.size < need:
        raise ValueError(f"packed SAM3 mask too short: got {bits.size}, need {need}")
    return bits[:need].reshape(count, height, width).astype(bool)


def overlay_mask(rgb: Image.Image, mask: Image.Image, color: tuple[int, int, int], alpha: float) -> Image.Image:
    color_img = Image.new("RGB", rgb.size, color)
    colored = Image.composite(color_img, rgb, mask)
    overlay = Image.blend(rgb, colored, alpha)
    edge = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(5)), mask.filter(ImageFilter.MinFilter(5)))
    edge_img = Image.new("RGB", rgb.size, (255, 255, 0))
    return Image.composite(edge_img, overlay, edge)


def intersects(tile_xyxy: list[float], legacy_bbox: list[float]) -> bool:
    x0, y0, x1, y1 = tile_xyxy
    lx0, ly0, lx1, ly1 = legacy_bbox
    return not (x1 < lx0 or x0 > lx1 or y1 < ly0 or y0 > ly1)


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rgb_dir = args.outdir / "rgb"
    tree_mask_dir = args.outdir / "tree_mask"
    tree_overlay_dir = args.outdir / "tree_overlay"
    sam3_response_dir = args.outdir / "sam3_response"
    render_meta_dir = args.outdir / "render_meta"
    for path in [rgb_dir, tree_mask_dir, tree_overlay_dir, sam3_response_dir, render_meta_dir]:
        path.mkdir(parents=True, exist_ok=True)

    plan = load_json(args.plan_json)
    legacy = load_json(args.legacy_summary)
    legacy_bbox = [float(v) for v in legacy["bbox_xy"]]

    selected_tiles = []
    for tile in plan["tiles"]:
        bbox_min = tile["world_bbox_xyz_min"]
        bbox_max = tile["world_bbox_xyz_max"]
        tile_xyxy = [float(bbox_min[0]), float(bbox_min[1]), float(bbox_max[0]), float(bbox_max[1])]
        if intersects(tile_xyxy, legacy_bbox):
            selected_tiles.append(
                {
                    "tile_tag": tile["tile_tag"],
                    "tile_xyxy": tile_xyxy,
                    "target_xyz": tile["target_xyz"],
                    "views": [view for view in tile["views"] if view["tag"] in set(args.view_tags)],
                }
            )
    selected_tiles.sort(key=lambda item: item["tile_tag"])
    if not selected_tiles:
        raise RuntimeError("No current tiles intersect the legacy win0356 bbox")

    rows = []
    tree_color = (0, 220, 70)
    started_all = time.perf_counter()
    for tile in selected_tiles:
        tile_tag = tile["tile_tag"]
        for view in tile["views"]:
            view_tag = view["tag"]
            render_started = time.perf_counter()
            result = render_preset(
                render_url=args.render_service_url,
                tile_tag=tile_tag,
                view_tag=view_tag,
                width=int(args.image_width),
                height=int(args.image_height),
                timeout=float(args.timeout),
            )
            client_render_ms = (time.perf_counter() - render_started) * 1000.0
            (render_meta_dir / f"{tile_tag}_{view_tag}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

            src_rgb = Path(result["outputs"]["rgb_png"])
            dst_rgb = rgb_dir / f"{tile_tag}_{view_tag}.png"
            shutil.copy2(src_rgb, dst_rgb)

            sam_started = time.perf_counter()
            payload = sam3_infer_tree(args.sam3_service_url, dst_rgb, args.tree_prompt, float(args.timeout))
            sam_ms = (time.perf_counter() - sam_started) * 1000.0

            rgb = Image.open(dst_rgb).convert("RGB")
            w, h = rgb.size
            first = payload["results"][0] if payload.get("results") else {"prompt": args.tree_prompt, "boxes": [], "scores": [], "masks": {"count": 0, "packed": ""}}
            masks_info = first.get("masks") or {}
            mask_count = int(masks_info.get("count") or 0)
            masks = unpack_masks_little(str(masks_info.get("packed") or ""), mask_count, h, w)
            union = masks.any(axis=0) if mask_count > 0 else np.zeros((h, w), dtype=bool)
            union_img = Image.fromarray((union.astype(np.uint8) * 255), mode="L")
            overlay = overlay_mask(rgb, union_img, tree_color, float(args.alpha))

            mask_path = tree_mask_dir / f"{tile_tag}_{view_tag}_tree_mask.png"
            overlay_path = tree_overlay_dir / f"{tile_tag}_{view_tag}_tree_overlay.png"
            response_path = sam3_response_dir / f"{tile_tag}_{view_tag}_tree_response.json"
            union_img.save(mask_path)
            overlay.save(overlay_path)
            response_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

            rows.append(
                {
                    "tile_tag": tile_tag,
                    "view_tag": view_tag,
                    "tile_xyxy": tile["tile_xyxy"],
                    "legacy_bbox_xyxy": legacy_bbox,
                    "rgb": str(dst_rgb),
                    "tree_mask": str(mask_path),
                    "tree_overlay": str(overlay_path),
                    "sam3_response": str(response_path),
                    "render_timing_ms": result["timing_ms"],
                    "render_http_elapsed_ms_client": client_render_ms,
                    "candidate_tile_count": result["candidate_tile_count"],
                    "candidate_points": result["candidate_points"],
                    "written_pixels": result["written_pixels"],
                    "sam3_elapsed_ms": sam_ms,
                    "tree_mask_count": mask_count,
                    "tree_mask_pixels": int(union.sum()),
                    "tree_mask_ratio": float(union.mean()),
                    "tree_boxes": first.get("boxes", []),
                    "tree_scores": first.get("scores", []),
                }
            )

    summary = {
        "role": "legacy_win0356_current_tile_dataset_tree_sam3",
        "develop_only": True,
        "do_not_use_as_default": True,
        "camera_semantics": "60deg_down_from_horizontal",
        "legacy_reference": {
            "name": "win0356 legacy single-window test sample",
            "summary": str(args.legacy_summary),
            "bbox_xyxy": legacy_bbox,
        },
        "inputs": {
            "plan_json": str(args.plan_json),
            "render_service_url": args.render_service_url,
            "sam3_service_url": args.sam3_service_url,
        },
        "counts": {
            "selected_tile_count": len(selected_tiles),
            "views_per_tile": len(args.view_tags),
            "dataset_rgb_count": len(rows),
        },
        "selected_tile_tags": [item["tile_tag"] for item in selected_tiles],
        "outputs": {
            "rgb_dir": str(rgb_dir),
            "tree_mask_dir": str(tree_mask_dir),
            "tree_overlay_dir": str(tree_overlay_dir),
            "sam3_response_dir": str(sam3_response_dir),
            "render_meta_dir": str(render_meta_dir),
        },
        "wall_time_ms": (time.perf_counter() - started_all) * 1000.0,
        "rows": rows,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "role": summary["role"],
                "legacy_bbox_xyxy": legacy_bbox,
                "counts": summary["counts"],
                "selected_tile_tags": summary["selected_tile_tags"],
                "outputs": summary["outputs"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
