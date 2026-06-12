#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


DEFAULT_FRAMES = Path("outputs/scannet/ndf_generalization_v1/manifests/frames_s100_step20_maxf100.jsonl")
DEFAULT_OUTDIR = Path("outputs/scannet/ndf_generalization_v1/masks_partial2d")


def load_frames(path: Path, valid_floor: float) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if not rec.get("pose_ok") or not rec.get("depth_ok"):
                continue
            if float(rec.get("valid_ratio", 0.0)) < valid_floor:
                continue
            groups.setdefault(rec["scene_id"], []).append(rec)
    for frames in groups.values():
        frames.sort(key=lambda r: int(r["frame_id"]))
    return groups


def read_valid_mask(depth_path: str | Path) -> np.ndarray:
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2:
        raise ValueError(f"Could not read depth: {depth_path}")
    return depth > 0


def sample_rect_mask(
    valid: np.ndarray,
    min_area_frac: float,
    max_area_frac: float,
    min_pixels: int,
    max_pixels: int,
    max_attempts: int,
    rng: np.random.Generator,
) -> np.ndarray | None:
    h, w = valid.shape
    image_area = h * w
    for _ in range(max_attempts):
        area_frac = float(rng.uniform(min_area_frac, max_area_frac))
        aspect = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        rect_area = max(1.0, image_area * area_frac)
        rh = int(round(np.sqrt(rect_area / aspect)))
        rw = int(round(rh * aspect))
        rh = int(np.clip(rh, 8, h))
        rw = int(np.clip(rw, 8, w))
        y0 = int(rng.integers(0, max(1, h - rh + 1)))
        x0 = int(rng.integers(0, max(1, w - rw + 1)))
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y0 : y0 + rh, x0 : x0 + rw] = 255
        mask[~valid] = 0
        count = int(np.count_nonzero(mask))
        if count < min_pixels or count > max_pixels:
            continue
        return mask
    return None


def choose_frame_indices(frame_count: int, frame_fraction: float, min_frames: int, rng: np.random.Generator) -> list[int]:
    if frame_count <= 0:
        return []
    count = int(round(frame_count * frame_fraction))
    count = int(np.clip(count, min_frames, frame_count))
    indices = rng.choice(frame_count, size=count, replace=False)
    return sorted(int(v) for v in indices.tolist())


def generate_scene_masks(
    scene_id: str,
    frames: list[dict],
    masks_per_scene: int,
    frame_fraction: float,
    min_frames_per_mask: int,
    min_pixels_per_frame: int,
    max_pixels_per_frame: int,
    min_total_pixels: int,
    min_area_frac: float,
    max_area_frac: float,
    max_attempts: int,
    rng: np.random.Generator,
) -> list[dict]:
    boxes = []
    if not frames:
        return boxes
    for mask_index in range(masks_per_scene):
        selected = choose_frame_indices(len(frames), frame_fraction, min_frames_per_mask, rng)
        frame_masks = []
        total_pixels = 0
        for frame_pos in selected:
            rec = frames[frame_pos]
            valid = read_valid_mask(rec["depth_path"])
            mask = sample_rect_mask(
                valid,
                min_area_frac=min_area_frac,
                max_area_frac=max_area_frac,
                min_pixels=min_pixels_per_frame,
                max_pixels=max_pixels_per_frame,
                max_attempts=max_attempts,
                rng=rng,
            )
            if mask is None:
                continue
            count = int(np.count_nonzero(mask))
            total_pixels += count
            frame_masks.append(
                {
                    "frame_id": int(rec["frame_id"]),
                    "mask": mask,
                    "pixel_count": count,
                    "shape": [int(mask.shape[1]), int(mask.shape[0])],
                    "color_path": rec["color_path"],
                    "depth_path": rec["depth_path"],
                    "pose_path": rec["pose_path"],
                }
            )
        if len(frame_masks) < min_frames_per_mask or total_pixels < min_total_pixels:
            continue
        boxes.append(
            {
                "box_index": len(boxes),
                "mask_type": "partial_view_random_rect",
                "region_type": "image_space",
                "selection": "fixed_subset_of_views",
                "requested_frame_fraction": float(frame_fraction),
                "total_pixels": int(total_pixels),
                "visible_frames": int(len(frame_masks)),
                "frame_masks": frame_masks,
            }
        )
    return boxes


def write_scene_masks(scene_id: str, boxes: list[dict], outdir: Path) -> dict:
    scene_dir = outdir / scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)
    manifest_boxes = []
    for box in boxes:
        box_dir = scene_dir / f"mask_{box['box_index']:02d}"
        box_dir.mkdir(parents=True, exist_ok=True)
        frame_entries = []
        for item in box["frame_masks"]:
            mask_path = box_dir / f"{int(item['frame_id']):06d}.png"
            cv2.imwrite(str(mask_path), item["mask"])
            frame_entries.append(
                {
                    "frame_id": int(item["frame_id"]),
                    "mask_path": str(mask_path),
                    "pixel_count": int(item["pixel_count"]),
                    "shape": item["shape"],
                    "color_path": item["color_path"],
                    "depth_path": item["depth_path"],
                    "pose_path": item["pose_path"],
                }
            )
        clean = {k: v for k, v in box.items() if k != "frame_masks"}
        clean["frames"] = frame_entries
        manifest_boxes.append(clean)
    return {"scene_id": scene_id, "boxes": manifest_boxes}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ScanNet fixed partial-view 2D heldout masks.")
    parser.add_argument("--frames-jsonl", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--run-name", default="partial2d_smoke_v1")
    parser.add_argument("--scene-ids", nargs="*", default=None)
    parser.add_argument("--max-scenes", type=int, default=3)
    parser.add_argument("--max-frames-per-scene", type=int, default=50)
    parser.add_argument("--valid-floor", type=float, default=0.70)
    parser.add_argument("--masks-per-scene", type=int, default=3)
    parser.add_argument("--frame-fraction", type=float, default=0.35)
    parser.add_argument("--min-frames-per-mask", type=int, default=5)
    parser.add_argument("--min-pixels-per-frame", type=int, default=800)
    parser.add_argument("--max-pixels-per-frame", type=int, default=45000)
    parser.add_argument("--min-total-pixels", type=int, default=10000)
    parser.add_argument("--min-area-frac", type=float, default=0.015)
    parser.add_argument("--max-area-frac", type=float, default=0.08)
    parser.add_argument("--max-attempts", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20260612)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    groups = load_frames(args.frames_jsonl, args.valid_floor)
    if args.scene_ids:
        scene_ids = [s for s in args.scene_ids if s in groups]
    else:
        scene_ids = sorted(groups)[: args.max_scenes]
    run_dir = args.outdir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    scene_manifests = []
    for scene_id in scene_ids:
        frames = groups[scene_id][: args.max_frames_per_scene]
        boxes = generate_scene_masks(
            scene_id=scene_id,
            frames=frames,
            masks_per_scene=args.masks_per_scene,
            frame_fraction=args.frame_fraction,
            min_frames_per_mask=args.min_frames_per_mask,
            min_pixels_per_frame=args.min_pixels_per_frame,
            max_pixels_per_frame=args.max_pixels_per_frame,
            min_total_pixels=args.min_total_pixels,
            min_area_frac=args.min_area_frac,
            max_area_frac=args.max_area_frac,
            max_attempts=args.max_attempts,
            rng=rng,
        )
        scene_manifest = write_scene_masks(scene_id, boxes, run_dir)
        scene_manifest["selected_frames"] = len(frames)
        scene_manifests.append(scene_manifest)
        print(
            f"[INFO] {scene_id}: frames={len(frames)} masks={len(boxes)} "
            f"pixels={sum(int(b['total_pixels']) for b in boxes)}",
            flush=True,
        )

    summary = {
        "run_name": args.run_name,
        "benchmark_type": "partial_view_fixed_2d",
        "frames_jsonl": str(args.frames_jsonl),
        "run_dir": str(run_dir),
        "scene_count": len(scene_manifests),
        "requested_masks_per_scene": int(args.masks_per_scene),
        "valid_floor": float(args.valid_floor),
        "max_frames_per_scene": int(args.max_frames_per_scene),
        "frame_fraction": float(args.frame_fraction),
        "min_frames_per_mask": int(args.min_frames_per_mask),
        "min_pixels_per_frame": int(args.min_pixels_per_frame),
        "max_pixels_per_frame": int(args.max_pixels_per_frame),
        "min_total_pixels": int(args.min_total_pixels),
        "min_area_frac": float(args.min_area_frac),
        "max_area_frac": float(args.max_area_frac),
        "scenes": scene_manifests,
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(summary_path), "scene_count": len(scene_manifests)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
