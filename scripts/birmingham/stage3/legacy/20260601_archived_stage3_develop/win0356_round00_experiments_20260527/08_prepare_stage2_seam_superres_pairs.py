#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path("/file/share/data_jyz/uav/generation_workspace")
DEFAULT_CANVAS = (
    WORKSPACE
    / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/rgb_canvas.png"
)
DEFAULT_INVALID = (
    WORKSPACE
    / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round09_writeback/canvas/invalid_mask.png"
)
DEFAULT_OUT_DIR = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/08_stage2_seam_superres_pairs_v1"

# Previous depth-benchmark crops. New seam-test windows must not overlap these.
DEFAULT_EXCLUDE_RECTS = [
    (4864, 512, 5888, 1536),
    (5888, 512, 6912, 1536),
    (6912, 1024, 7936, 2048),
    (7936, 1024, 8960, 2048),
]

PRESET_PAIRS = [
    ("horizontal", 512, 2560),
    ("vertical", 10240, 512),
    ("horizontal", 4096, 8704),
    ("vertical", 7680, 11264),
]


@dataclass(frozen=True)
class Rect:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


@dataclass(frozen=True)
class Candidate:
    orientation: str
    a: Rect
    b: Rect
    bbox: Rect
    score: float
    invalid_pixels: int


def intersects(a: Rect, b: Rect) -> bool:
    return a.x0 < b.x1 and a.x1 > b.x0 and a.y0 < b.y1 and a.y1 > b.y0


def rect_distance(a: Rect, b: Rect) -> int:
    dx = max(b.x0 - a.x1, a.x0 - b.x1, 0)
    dy = max(b.y0 - a.y1, a.y0 - b.y1, 0)
    return min(dx, dy) if dx and dy else max(dx, dy)


def parse_rect(raw: str) -> Rect:
    parts = [int(x) for x in raw.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("rect must be x0,y0,x1,y1")
    return Rect(*parts)


def label_image(im: Image.Image, text: str) -> Image.Image:
    out = Image.new("RGB", (im.width, im.height + 36), "white")
    out.paste(im.convert("RGB"), (0, 36))
    draw = ImageDraw.Draw(out)
    draw.text((8, 10), text, fill=(0, 0, 0))
    return out


def make_scoring_map(canvas_path: Path, scale: int) -> np.ndarray:
    with Image.open(canvas_path) as src:
        small_size = (src.width // scale, src.height // scale)
        gray = src.convert("L").resize(small_size, Image.Resampling.BOX)
    arr = np.asarray(gray, dtype=np.float32)
    gy, gx = np.gradient(arr)
    edge = np.hypot(gx, gy)
    edge /= max(float(np.percentile(edge, 99.5)), 1.0)
    texture = np.clip(edge, 0.0, 1.0)
    local = np.abs(arr - arr.mean()) / max(float(arr.std()), 1.0)
    return texture + 0.08 * np.clip(local, 0.0, 2.0)


def score_rect(scoring: np.ndarray, rect: Rect, scale: int) -> float:
    sx0 = max(0, rect.x0 // scale)
    sy0 = max(0, rect.y0 // scale)
    sx1 = min(scoring.shape[1], max(sx0 + 1, rect.x1 // scale))
    sy1 = min(scoring.shape[0], max(sy0 + 1, rect.y1 // scale))
    return float(scoring[sy0:sy1, sx0:sx1].mean())


def make_integral(mask: np.ndarray) -> np.ndarray:
    integral = mask.astype(np.uint32).cumsum(axis=0).cumsum(axis=1)
    return np.pad(integral, ((1, 0), (1, 0)), mode="constant")


def invalid_count(integral: np.ndarray, rect: Rect) -> int:
    return int(
        integral[rect.y1, rect.x1]
        - integral[rect.y0, rect.x1]
        - integral[rect.y1, rect.x0]
        + integral[rect.y0, rect.x0]
    )


def invalid_count_direct(mask: np.ndarray, rect: Rect) -> int:
    return int(mask[rect.y0 : rect.y1, rect.x0 : rect.x1].sum())


def build_candidates(
    scoring: np.ndarray,
    invalid: np.ndarray,
    *,
    tile: int,
    step: int,
    scale: int,
    max_invalid: int,
    exclude: list[Rect],
) -> list[Candidate]:
    h, w = invalid.shape
    invalid_integral = make_integral(invalid)
    candidates: list[Candidate] = []
    for y0 in range(step, h - tile + 1, step):
        for x0 in range(step, w - tile + 1, step):
            for orientation in ("horizontal", "vertical"):
                if orientation == "horizontal":
                    if x0 + 2 * tile > w:
                        continue
                    a = Rect(x0, y0, x0 + tile, y0 + tile)
                    b = Rect(x0 + tile, y0, x0 + 2 * tile, y0 + tile)
                    bbox = Rect(x0, y0, x0 + 2 * tile, y0 + tile)
                else:
                    if y0 + 2 * tile > h:
                        continue
                    a = Rect(x0, y0, x0 + tile, y0 + tile)
                    b = Rect(x0, y0 + tile, x0 + tile, y0 + 2 * tile)
                    bbox = Rect(x0, y0, x0 + tile, y0 + 2 * tile)
                if any(intersects(a, r) or intersects(b, r) for r in exclude):
                    continue
                bad = invalid_count(invalid_integral, a) + invalid_count(invalid_integral, b)
                if bad > max_invalid:
                    continue
                score = 0.5 * (score_rect(scoring, a, scale) + score_rect(scoring, b, scale))
                candidates.append(Candidate(orientation, a, b, bbox, score, bad))
    return sorted(candidates, key=lambda x: x.score, reverse=True)


def select_pairs(candidates: list[Candidate], *, num_pairs: int, min_gap: int) -> list[Candidate]:
    selected: list[Candidate] = []
    # Prefer a mixed set so both left/right and up/down seam behavior are covered.
    target_by_orientation = {"horizontal": num_pairs // 2, "vertical": num_pairs - num_pairs // 2}
    for orientation in ("horizontal", "vertical"):
        for cand in candidates:
            if cand.orientation != orientation:
                continue
            if sum(1 for item in selected if item.orientation == orientation) >= target_by_orientation[orientation]:
                break
            if all(rect_distance(cand.bbox, prev.bbox) >= min_gap for prev in selected):
                selected.append(cand)
    if len(selected) < num_pairs:
        for cand in candidates:
            if cand in selected:
                continue
            if all(rect_distance(cand.bbox, prev.bbox) >= min_gap for prev in selected):
                selected.append(cand)
                if len(selected) == num_pairs:
                    break
    if len(selected) != num_pairs:
        raise RuntimeError(f"selected {len(selected)} pairs, expected {num_pairs}; relax min-gap or max-invalid")
    return selected


def preset_pairs(invalid: np.ndarray, *, tile: int, max_invalid: int, exclude: list[Rect], min_gap: int) -> list[Candidate]:
    h, w = invalid.shape
    selected: list[Candidate] = []
    for orientation, x0, y0 in PRESET_PAIRS:
        if orientation == "horizontal":
            a = Rect(x0, y0, x0 + tile, y0 + tile)
            b = Rect(x0 + tile, y0, x0 + 2 * tile, y0 + tile)
            bbox = Rect(x0, y0, x0 + 2 * tile, y0 + tile)
        else:
            a = Rect(x0, y0, x0 + tile, y0 + tile)
            b = Rect(x0, y0 + tile, x0 + tile, y0 + 2 * tile)
            bbox = Rect(x0, y0, x0 + tile, y0 + 2 * tile)
        if bbox.x1 > w or bbox.y1 > h:
            raise RuntimeError(f"preset pair out of bounds: {orientation} x={x0} y={y0}, canvas={w}x{h}")
        if any(intersects(a, r) or intersects(b, r) for r in exclude):
            raise RuntimeError(f"preset pair overlaps excluded rect: {orientation} x={x0} y={y0}")
        bad = invalid_count_direct(invalid, a) + invalid_count_direct(invalid, b)
        if bad > max_invalid:
            raise RuntimeError(f"preset pair has {bad} invalid pixels, max {max_invalid}: {orientation} x={x0} y={y0}")
        cand = Candidate(orientation, a, b, bbox, 0.0, bad)
        if any(rect_distance(cand.bbox, prev.bbox) < min_gap for prev in selected):
            raise RuntimeError(f"preset pair is too close to another pair: {orientation} x={x0} y={y0}")
        selected.append(cand)
    return selected


def save_crop(canvas: Image.Image, rect: Rect, path: Path) -> None:
    crop = canvas.crop((rect.x0, rect.y0, rect.x1, rect.y1)).convert("RGB")
    if crop.size != (rect.width, rect.height):
        raise RuntimeError(f"bad crop size for {path}: {crop.size}")
    crop.save(path)


def save_pair_preview(canvas: Image.Image, pair: Candidate, pair_id: str, out_dir: Path) -> dict[str, str]:
    review_dir = out_dir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    a = canvas.crop((pair.a.x0, pair.a.y0, pair.a.x1, pair.a.y1)).convert("RGB")
    b = canvas.crop((pair.b.x0, pair.b.y0, pair.b.x1, pair.b.y1)).convert("RGB")
    if pair.orientation == "horizontal":
        stitched = Image.new("RGB", (a.width + b.width, a.height))
        stitched.paste(a, (0, 0))
        stitched.paste(b, (a.width, 0))
        seam = (a.width, 0, a.width, a.height)
    else:
        stitched = Image.new("RGB", (a.width, a.height + b.height))
        stitched.paste(a, (0, 0))
        stitched.paste(b, (0, a.height))
        seam = (0, a.height, a.width, a.height)
    draw = ImageDraw.Draw(stitched)
    draw.line(seam, fill=(255, 0, 0), width=3)
    full_path = review_dir / f"{pair_id}_input_stitched_with_seam.png"
    stitched.save(full_path)
    thumb = stitched.copy()
    thumb.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
    thumb_path = review_dir / f"{pair_id}_input_stitched_with_seam_thumb.png"
    label_image(thumb, f"{pair_id} {pair.orientation} input seam").save(thumb_path)
    return {"stitched": str(full_path), "thumb": str(thumb_path)}


def rect_json(rect: Rect) -> dict[str, int]:
    return {"x0": rect.x0, "y0": rect.y0, "x1": rect.x1, "y1": rect.y1, "width": rect.width, "height": rect.height}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare new adjacent 1024 stage2 seam-test windows for stage3 super-resolution.")
    parser.add_argument("--canvas", type=Path, default=DEFAULT_CANVAS)
    parser.add_argument("--invalid-mask", type=Path, default=DEFAULT_INVALID)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--tile", type=int, default=1024)
    parser.add_argument("--step", type=int, default=512)
    parser.add_argument("--score-scale", type=int, default=8)
    parser.add_argument("--selection-mode", choices=("preset", "score"), default="preset")
    parser.add_argument("--num-pairs", type=int, default=4)
    parser.add_argument("--min-group-gap", type=int, default=1024)
    parser.add_argument("--max-invalid", type=int, default=0)
    parser.add_argument("--exclude-rect", type=parse_rect, action="append", default=[])
    parser.add_argument("--allow-prev-round00-overlap", action="store_true")
    parser.add_argument("--save-lanczos-png", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and args.force:
        import shutil

        shutil.rmtree(out_dir)
    crops_dir = out_dir / "crops"
    lanczos_dir = out_dir / "lanczos_4k"
    crops_dir.mkdir(parents=True, exist_ok=True)
    lanczos_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(args.invalid_mask) as invalid_im:
        invalid = np.asarray(invalid_im.convert("L")) > 127
    exclude = list(args.exclude_rect)
    if not args.allow_prev_round00_overlap:
        exclude.extend(Rect(*r) for r in DEFAULT_EXCLUDE_RECTS)
    candidates: list[Candidate] = []
    if args.selection_mode == "preset":
        selected = preset_pairs(
            invalid,
            tile=args.tile,
            max_invalid=args.max_invalid,
            exclude=exclude,
            min_gap=args.min_group_gap,
        )
        if len(selected) != args.num_pairs:
            raise RuntimeError(f"preset selected {len(selected)} pairs, expected {args.num_pairs}")
    else:
        scoring = make_scoring_map(args.canvas, args.score_scale)
        candidates = build_candidates(
            scoring,
            invalid,
            tile=args.tile,
            step=args.step,
            scale=args.score_scale,
            max_invalid=args.max_invalid,
            exclude=exclude,
        )
        selected = select_pairs(candidates, num_pairs=args.num_pairs, min_gap=args.min_group_gap)

    with Image.open(args.canvas) as canvas:
        pairs: list[dict[str, object]] = []
        for idx, pair in enumerate(selected):
            pair_id = f"pair{idx:02d}_{pair.orientation}"
            windows = []
            for side, rect in (("A", pair.a), ("B", pair.b)):
                crop_id = f"{pair_id}_{side}_x{rect.x0:05d}_y{rect.y0:05d}"
                crop_path = crops_dir / f"{crop_id}_rgb_1024.png"
                lanczos_png = lanczos_dir / f"{crop_id}_rgb_lanczos_4096.png" if args.save_lanczos_png else None
                lanczos_jpg = lanczos_dir / f"{crop_id}_rgb_lanczos_4096_q94.jpg"
                save_crop(canvas, rect, crop_path)
                with Image.open(crop_path) as crop_im:
                    sr_ref = crop_im.convert("RGB").resize((4096, 4096), Image.Resampling.LANCZOS)
                    if lanczos_png is not None:
                        sr_ref.save(lanczos_png)
                    sr_ref.save(lanczos_jpg, quality=94)
                windows.append(
                    {
                        "side": side,
                        "crop_id": crop_id,
                        "rect": rect_json(rect),
                        "rgb_1024": str(crop_path),
                        "lanczos_4096_png": str(lanczos_png) if lanczos_png is not None else None,
                        "lanczos_4096_q94_jpg": str(lanczos_jpg),
                    }
                )
            previews = save_pair_preview(canvas, pair, pair_id, out_dir)
            pairs.append(
                {
                    "pair_id": pair_id,
                    "orientation": pair.orientation,
                    "bbox": rect_json(pair.bbox),
                    "score": pair.score,
                    "invalid_pixels": pair.invalid_pixels,
                    "windows": windows,
                    "input_preview": previews,
                }
            )

    manifest = {
        "status": "prepared",
        "source_stage2_canvas": str(args.canvas.resolve()),
        "source_invalid_mask": str(args.invalid_mask.resolve()),
        "out_dir": str(out_dir),
        "tile": args.tile,
        "selection": {
            "step": args.step,
            "score_scale": args.score_scale,
            "selection_mode": args.selection_mode,
            "num_pairs": args.num_pairs,
            "min_group_gap": args.min_group_gap,
            "max_invalid": args.max_invalid,
            "exclude_prev_round00_overlap": not args.allow_prev_round00_overlap,
            "explicit_exclude_rects": [rect_json(r) for r in args.exclude_rect],
            "candidate_count": len(candidates),
        },
        "pairs": pairs,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "prepared", "manifest": str(manifest_path), "pairs": pairs}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
