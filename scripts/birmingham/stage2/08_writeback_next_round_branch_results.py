#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from writeback_common import center_mask_from_row, center_mask_padded_from_row, compute_center_branch_local, resolve_source_invalid_local


Image.MAX_IMAGE_PIXELS = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write back next-round successful branch results and build five-panel reviews.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-results", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--mode", choices=("center_only", "sam_blend"), required=True)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_mask(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def save_mask(path: Path, mask: np.ndarray) -> None:
    Image.fromarray(mask.astype(np.uint8) * 255, "L").save(path)


def font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def add_label(im: Image.Image, text: str, size: int = 18) -> Image.Image:
    fnt = font(size)
    im = im.convert("RGB")
    out = Image.new("RGB", (im.width, im.height + 40), "white")
    out.paste(im, (0, 40))
    ImageDraw.Draw(out).text((10, 10), text, fill=(0, 0, 0), font=fnt)
    return out


def overlay(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.55) -> np.ndarray:
    out = image.astype(np.float32).copy()
    col = np.array(color, dtype=np.float32)
    out[mask] = out[mask] * (1.0 - alpha) + col * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def outline(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int] = (255, 220, 0)) -> np.ndarray:
    edge = mask.copy()
    inner = mask.copy()
    inner[1:-1, 1:-1] &= mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    edge &= ~inner
    thick = edge.copy()
    thick[1:, :] |= edge[:-1, :]
    thick[:-1, :] |= edge[1:, :]
    thick[:, 1:] |= edge[:, :-1]
    thick[:, :-1] |= edge[:, 1:]
    out = image.copy()
    out[thick] = np.array(color, dtype=np.uint8)
    return out


def center_weight_map(shape: tuple[int, int], center_xyxy_local: list[int]) -> np.ndarray:
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]
    cx0, cy0, cx1, cy1 = map(int, center_xyxy_local)
    dx = np.maximum.reduce([cx0 - x, x - (cx1 - 1), np.zeros_like(x)]).astype(np.float32)
    dy = np.maximum.reduce([cy0 - y, y - (cy1 - 1), np.zeros_like(y)]).astype(np.float32)
    dist = np.sqrt(dx * dx + dy * dy)

    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], dtype=np.float32)
    center_pts = np.array([[cx0, cy0], [cx1 - 1, cy0], [cx0, cy1 - 1], [cx1 - 1, cy1 - 1]], dtype=np.float32)
    max_dist = 0.0
    for px, py in center_pts:
        d = np.sqrt(((corners[:, 0] - px) ** 2 + (corners[:, 1] - py) ** 2)).max()
        max_dist = max(max_dist, float(d))
    if max_dist <= 0:
        return np.ones(shape, dtype=np.float32)
    return (1.0 - np.clip(dist / max_dist, 0.0, 1.0)).astype(np.float32)


def resolve_sam_mask_path(selected: dict) -> Path:
    path = selected.get("sam_mask")
    if path:
        p = Path(path)
        if p.exists():
            return p
    post = selected.get("post_review_writeback") or {}
    outputs = post.get("outputs") or {}
    path = outputs.get("sam_mask")
    if path:
        p = Path(path)
        if p.exists():
            return p
    raise FileNotFoundError(f"missing SAM mask for selected candidate: {selected.get('raw_output')}")


def save_overlay_thumbnail(path: Path, image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], max_side: int = 2400) -> None:
    h, w = image.shape[:2]
    scale = min(max_side / max(h, w), 1.0)
    if scale < 1.0:
        size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        small_img = np.asarray(Image.fromarray(image, "RGB").resize(size, Image.Resampling.BILINEAR))
        small_mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255, "L").resize(size, Image.Resampling.NEAREST)) > 127
    else:
        small_img = image
        small_mask = mask
    Image.fromarray(overlay(small_img, small_mask, color, alpha=0.55), "RGB").save(path)


def build_five_panel(
    row: dict,
    selected: dict,
    overlay_mask_local: np.ndarray,
    overlay_label: str,
    final_outline_mask_local: np.ndarray,
    final_rgb_local: np.ndarray,
    outpath: Path,
) -> None:
    input_img = Image.open(row["outputs"]["input"]).convert("RGB")
    original = np.asarray(Image.open(row["outputs"]["rgb"]).convert("RGB"))
    raw = np.asarray(Image.open(selected["raw_output"]).convert("RGB"))
    if raw.shape[:2] != original.shape[:2]:
        raw = np.asarray(Image.fromarray(raw, "RGB").resize((original.shape[1], original.shape[0]), Image.Resampling.LANCZOS))

    original_overlay = Image.fromarray(overlay(original, overlay_mask_local, (0, 210, 255), alpha=0.42), "RGB")
    raw_overlay = Image.fromarray(overlay(raw, overlay_mask_local, (0, 210, 255), alpha=0.42), "RGB")
    final_img = Image.fromarray(outline(final_rgb_local, final_outline_mask_local), "RGB")

    panels = [
        add_label(input_img, "input"),
        add_label(Image.fromarray(raw, "RGB"), "generated raw"),
        add_label(original_overlay, f"{overlay_label} on original"),
        add_label(raw_overlay, f"{overlay_label} on raw"),
        add_label(final_img, "final writeback + center outline"),
    ]
    gap = 8
    sheet = Image.new("RGB", (sum(p.width for p in panels) + gap * (len(panels) - 1), max(p.height for p in panels)), "white")
    x = 0
    for panel in panels:
        sheet.paste(panel, (x, 0))
        x += panel.width + gap
    sheet.save(outpath)


def main() -> int:
    args = parse_args()
    outdir = args.outdir.resolve()
    if args.clean and outdir.exists():
        shutil.rmtree(outdir)
    canvas_dir = outdir / "canvas"
    mask_dir = outdir / "masks"
    review_dir = outdir / "review_five_panel"
    canvas_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_json(args.manifest)
    run = load_json(args.run_results)
    rows_by_index = {int(row["index"]): row for row in manifest["selected"]}

    source_canvas_root = Path(manifest["source_canvas_root"])
    source_rgb_path = source_canvas_root / "rgb_canvas.png"
    source_invalid_path = source_canvas_root / "invalid_mask.png"
    source_mask_root = source_canvas_root.parent / "masks"

    rgb = np.asarray(Image.open(source_rgb_path).convert("RGB")).copy()
    invalid = load_mask(source_invalid_path)

    source_outside_sam_blended = (
        load_mask(source_mask_root / "outside_sam_blended_mask.png")
        if (source_mask_root / "outside_sam_blended_mask.png").exists()
        else np.zeros_like(invalid)
    )
    source_replaced_river = (
        load_mask(source_mask_root / "replaced_river_mask.png")
        if (source_mask_root / "replaced_river_mask.png").exists()
        else np.zeros_like(invalid)
    )

    changed = np.zeros_like(invalid)
    center_writeback = np.zeros_like(invalid)
    invalid_cleared = np.zeros_like(invalid)
    outside_sam_blended = source_outside_sam_blended.copy()
    replaced_river_mask = source_replaced_river.copy()
    overlap_blended = np.zeros_like(invalid)

    applied: list[dict] = []
    skipped: list[dict] = []

    for tile in run.get("tiles", []):
        idx = int(tile["index"])
        row = rows_by_index[idx]
        selected = tile.get("selected_candidate")
        if tile.get("status") != "completed" or not selected:
            skipped.append(
                {
                    "tile_index": idx,
                    "name": tile["name"],
                    "window_index": int(row["window_index"]),
                    "xyxy": [int(row["x0"]), int(row["y0"]), int(row["x1"]), int(row["y1"])],
                    "status": tile.get("status"),
                }
            )
            continue

        x0, y0, x1, y1 = map(int, (row["x0"], row["y0"], row["x1"], row["y1"]))
        crop_shape = (y1 - y0, x1 - x0)
        tile_type = str(row.get("tile_type", "")).lower()
        raw = np.asarray(Image.open(selected["raw_output"]).convert("RGB"))
        if raw.shape[:2] != crop_shape:
            raw = np.asarray(Image.fromarray(raw, "RGB").resize((crop_shape[1], crop_shape[0]), Image.Resampling.LANCZOS))

        source_invalid_local = resolve_source_invalid_local(row)
        exported_writeback_local = load_mask(row["outputs"]["writeback_mask"])
        center_mask = center_mask_from_row(row, crop_shape)
        branch_center_mask = center_mask_padded_from_row(row, crop_shape) if tile_type == "sea" else center_mask

        crop_rgb = rgb[y0:y1, x0:x1]
        crop_invalid = invalid[y0:y1, x0:x1]
        crop_hist = replaced_river_mask[y0:y1, x0:x1]

        uses_sam = tile_type in {"river", "estuary"}
        sam_local = load_mask(resolve_sam_mask_path(selected)) if uses_sam else np.zeros(crop_shape, dtype=bool)

        branch_local = compute_center_branch_local(
            tile_type,
            branch_center_mask,
            source_invalid_local,
            exported_writeback_local,
            sam_local,
        )

        branch_invalid_clear_local = branch_local & crop_invalid

        if np.any(branch_local):
            crop_rgb[branch_local] = raw[branch_local]
            crop_invalid[branch_invalid_clear_local] = False

        outside_local = np.zeros_like(sam_local)
        fresh_local = np.zeros_like(sam_local)
        intersect_local = np.zeros_like(sam_local)
        weights: np.ndarray | None = None
        if args.mode == "sam_blend" and uses_sam:
            outside_local = sam_local & (~center_mask)
            intersect_local = outside_local & crop_hist
            fresh_local = outside_local & (~crop_hist)
            if np.any(fresh_local):
                crop_rgb[fresh_local] = raw[fresh_local]
            if np.any(intersect_local):
                weights = center_weight_map(crop_shape, row["center_xyxy_local"])
                alpha = weights[intersect_local][..., None]
                blended = crop_rgb[intersect_local].astype(np.float32) * (1.0 - alpha) + raw[intersect_local].astype(np.float32) * alpha
                crop_rgb[intersect_local] = np.clip(blended, 0, 255).astype(np.uint8)
            outside_sam_blended[y0:y1, x0:x1] |= outside_local
            replaced_river_mask[y0:y1, x0:x1] |= outside_local

        local_changed = branch_local | outside_local
        changed[y0:y1, x0:x1] |= local_changed
        center_writeback[y0:y1, x0:x1] |= branch_local
        invalid_cleared[y0:y1, x0:x1] |= branch_invalid_clear_local
        if np.any(intersect_local):
            overlap_blended[y0:y1, x0:x1] |= intersect_local

        final_rgb_local = crop_rgb.copy()
        five_panel_path = review_dir / f"{tile['name']}_five_panel.png"
        overlay_mask_local = branch_local
        overlay_label = "canvas writeback mask" if not uses_sam else "center writeback mask"
        build_five_panel(row, selected, overlay_mask_local, overlay_label, center_mask, final_rgb_local, five_panel_path)

        applied.append(
            {
                "tile_index": idx,
                "name": tile["name"],
                "window_index": int(row["window_index"]),
                "xyxy": [x0, y0, x1, y1],
                "center_xyxy_local": row["center_xyxy_local"],
                "candidate_index": int(selected["candidate_index"]),
                "raw_output": selected["raw_output"],
                "sam_mask_path": str(resolve_sam_mask_path(selected).resolve()) if uses_sam else None,
                "center_writeback_pixels": int(branch_local.sum()),
                "center_invalid_cleared_pixels": int(branch_invalid_clear_local.sum()),
                "outside_sam_blended_pixels": int(outside_local.sum()),
                "fresh_sam_outside_center_pixels": int(fresh_local.sum()),
                "blended_overlap_pixels": int(intersect_local.sum()),
                "five_panel": str(five_panel_path.resolve()),
                "writeback_status": "applied",
                "outside_alpha_min": float(weights[outside_local].min()) if weights is not None and np.any(outside_local) else None,
                "outside_alpha_max": float(weights[outside_local].max()) if weights is not None and np.any(outside_local) else None,
            }
        )

    Image.fromarray(rgb, "RGB").save(canvas_dir / "rgb_canvas.png")
    save_mask(canvas_dir / "invalid_mask.png", invalid)
    save_mask(mask_dir / "changed_mask.png", changed)
    save_mask(mask_dir / "center_writeback_mask.png", center_writeback)
    save_mask(mask_dir / "invalid_cleared_mask.png", invalid_cleared)
    save_mask(mask_dir / "outside_sam_blended_mask.png", outside_sam_blended)
    save_mask(mask_dir / "replaced_river_mask.png", replaced_river_mask)
    save_mask(mask_dir / "overlap_blended_mask.png", overlap_blended)
    save_overlay_thumbnail(canvas_dir / "changed_overlay_max2400.png", rgb, changed, (255, 0, 255))
    save_overlay_thumbnail(canvas_dir / "center_writeback_overlay_max2400.png", rgb, center_writeback, (255, 220, 0))
    save_overlay_thumbnail(canvas_dir / "outside_sam_blended_overlay_max2400.png", rgb, outside_sam_blended, (0, 180, 255))

    contact_path = None

    summary = {
        "method": {
            "mode": args.mode,
            "land_branch": "writeback_mask only; no SAM finalize and no outside-center extension",
            "sea_branch": "sea uses pad64(center_mask) AND (source_invalid_before_window_knn OR exported_writeback_mask); exported sea pad is computed on the full canvas before window cropping.",
            "center_branch": "land uses center_mask AND (source_invalid_before_window_knn OR exported_writeback_mask); river / estuary additionally include SAM3.",
            "invalid_update": "Only applied branch pixels that were currently invalid are cleared in invalid_mask.",
            "outside_center_branch": (
                "No outside-center writeback."
                if args.mode == "center_only"
                else "SAM3 AND NOT center_mask. Fresh pixels are copied from raw; overlap pixels are alpha blended by center_weight_map; invalid remains true."
            ),
        },
        "inputs": {
            "manifest": str(args.manifest.resolve()),
            "run_results": str(args.run_results.resolve()),
            "source_canvas_root": str(source_canvas_root.resolve()),
            "source_rgb": str(source_rgb_path.resolve()),
            "source_invalid": str(source_invalid_path.resolve()),
        },
        "applied_window_count": len(applied),
        "skipped_window_count": len(skipped),
        "applied_windows": applied,
        "skipped_windows": skipped,
        "outputs": {
            "rgb_canvas": str((canvas_dir / "rgb_canvas.png").resolve()),
            "invalid_mask": str((canvas_dir / "invalid_mask.png").resolve()),
            "changed_mask": str((mask_dir / "changed_mask.png").resolve()),
            "center_writeback_mask": str((mask_dir / "center_writeback_mask.png").resolve()),
            "invalid_cleared_mask": str((mask_dir / "invalid_cleared_mask.png").resolve()),
            "outside_sam_blended_mask": str((mask_dir / "outside_sam_blended_mask.png").resolve()),
            "replaced_river_mask": str((mask_dir / "replaced_river_mask.png").resolve()),
            "overlap_blended_mask": str((mask_dir / "overlap_blended_mask.png").resolve()),
            "five_panel_dir": str(review_dir.resolve()),
            "contact_sheet": None,
        },
    }
    summary_path = outdir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "outdir": str(outdir),
                "mode": args.mode,
                "applied_window_count": len(applied),
                "skipped_window_count": len(skipped),
                "summary": str(summary_path.resolve()),
                "rgb_canvas": str((canvas_dir / "rgb_canvas.png").resolve()),
                "five_panel_dir": str(review_dir.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
