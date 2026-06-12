#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


DEFAULT_FRAMES = Path("outputs/scannet/ndf_generalization_v1/manifests/frames_s100_step20_maxf100.jsonl")
DEFAULT_OUTDIR = Path("outputs/scannet/ndf_generalization_v1/masks_3d")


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


def load_mat(path: str | Path) -> np.ndarray:
    mat = np.loadtxt(path, dtype=np.float64)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError(f"Invalid 4x4 matrix: {path}")
    return mat


def backproject_valid(depth_path: str | Path, k: np.ndarray, world_pose: np.ndarray, stride: int = 1) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2:
        raise ValueError(f"Could not read depth: {depth_path}")
    valid = depth > 0
    if stride > 1:
        valid_mask = np.zeros_like(valid)
        valid_mask[::stride, ::stride] = True
        valid &= valid_mask
    ys, xs = np.nonzero(valid)
    if ys.size == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 2), dtype=np.int32), depth.shape

    z = depth[ys, xs].astype(np.float64) / 1000.0
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    x = (xs.astype(np.float64) - cx) * z / fx
    y = (ys.astype(np.float64) - cy) * z / fy
    cam = np.stack([x, y, z, np.ones_like(z)], axis=0)
    world = (world_pose @ cam)[:3].T.astype(np.float32)
    pix = np.stack([ys, xs], axis=1).astype(np.int32)
    return world, pix, depth.shape


def sample_scene_points(frames: list[dict], max_frames: int, sample_stride: int, points_per_frame: int, rng: np.random.Generator) -> np.ndarray:
    if max_frames > 0:
        frames = frames[:max_frames]
    k = load_mat(frames[0]["depth_intrinsic_path"])
    axis = load_mat(frames[0]["axis_align_matrix_path"])
    chunks = []
    for rec in frames:
        pose = load_mat(rec["pose_path"])
        world_pose = axis @ pose
        points, _, _ = backproject_valid(rec["depth_path"], k, world_pose, stride=sample_stride)
        if points.shape[0] == 0:
            continue
        if points.shape[0] > points_per_frame:
            keep = rng.choice(points.shape[0], size=points_per_frame, replace=False)
            points = points[keep]
        chunks.append(points)
    if not chunks:
        return np.empty((0, 3), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def mask_for_box(points: np.ndarray, pixels: np.ndarray, shape: tuple[int, int], lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    inside = np.all((points >= lo[None, :]) & (points <= hi[None, :]), axis=1)
    mask = np.zeros(shape, dtype=np.uint8)
    if inside.any():
        yp = pixels[inside, 0]
        xp = pixels[inside, 1]
        mask[yp, xp] = 255
    return mask


def evaluate_box(frames: list[dict], center: np.ndarray, size: float, mask_stride: int) -> tuple[list[dict], int, int]:
    k = load_mat(frames[0]["depth_intrinsic_path"])
    axis = load_mat(frames[0]["axis_align_matrix_path"])
    half = np.full(3, float(size) / 2.0, dtype=np.float32)
    lo = center.astype(np.float32) - half
    hi = center.astype(np.float32) + half
    frame_masks = []
    total_pixels = 0
    visible_frames = 0
    for rec in frames:
        pose = load_mat(rec["pose_path"])
        points, pixels, shape = backproject_valid(rec["depth_path"], k, axis @ pose, stride=mask_stride)
        mask = mask_for_box(points, pixels, shape, lo, hi)
        count = int(np.count_nonzero(mask))
        total_pixels += count
        if count > 0:
            visible_frames += 1
        frame_masks.append(
            {
                "frame_id": int(rec["frame_id"]),
                "mask": mask,
                "pixel_count": count,
                "shape": [int(shape[1]), int(shape[0])],
                "color_path": rec["color_path"],
                "depth_path": rec["depth_path"],
                "pose_path": rec["pose_path"],
            }
        )
    return frame_masks, total_pixels, visible_frames


def choose_boxes(
    frames: list[dict],
    scene_points: np.ndarray,
    sizes: list[float],
    boxes_per_scene: int,
    min_total_pixels: int,
    min_visible_frames: int,
    mask_stride: int,
    max_attempts: int,
    rng: np.random.Generator,
) -> list[dict]:
    boxes = []
    if scene_points.shape[0] == 0:
        return boxes
    for attempt in range(max_attempts):
        if len(boxes) >= boxes_per_scene:
            break
        size = float(sizes[len(boxes) % len(sizes)])
        center = scene_points[int(rng.integers(0, scene_points.shape[0]))]
        frame_masks, total_pixels, visible_frames = evaluate_box(frames, center, size, mask_stride=mask_stride)
        if total_pixels < min_total_pixels or visible_frames < min_visible_frames:
            continue
        boxes.append(
            {
                "box_index": len(boxes),
                "center_world": [float(v) for v in center.tolist()],
                "size_m": size,
                "lo_world": [float(v) for v in (center - size / 2.0).tolist()],
                "hi_world": [float(v) for v in (center + size / 2.0).tolist()],
                "total_pixels": int(total_pixels),
                "visible_frames": int(visible_frames),
                "frame_masks": frame_masks,
                "accepted_attempt": int(attempt),
            }
        )
    return boxes


def write_scene_masks(scene_id: str, boxes: list[dict], outdir: Path) -> dict:
    scene_dir = outdir / scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)
    manifest_boxes = []
    for box in boxes:
        box_dir = scene_dir / f"box_{box['box_index']:02d}"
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
    parser = argparse.ArgumentParser(description="Generate ScanNet all-view 3D heldout box masks.")
    parser.add_argument("--frames-jsonl", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--run-name", default="heldout3d_smoke_v1")
    parser.add_argument("--max-scenes", type=int, default=3)
    parser.add_argument("--max-frames-per-scene", type=int, default=20)
    parser.add_argument("--valid-floor", type=float, default=0.70)
    parser.add_argument("--box-sizes", type=float, nargs="+", default=[0.3, 0.5, 0.8])
    parser.add_argument("--boxes-per-scene", type=int, default=3)
    parser.add_argument("--sample-stride", type=int, default=8)
    parser.add_argument("--mask-stride", type=int, default=1)
    parser.add_argument("--points-per-frame", type=int, default=5000)
    parser.add_argument("--min-total-pixels", type=int, default=500)
    parser.add_argument("--min-visible-frames", type=int, default=3)
    parser.add_argument("--max-attempts", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20260612)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    groups = load_frames(args.frames_jsonl, args.valid_floor)
    scene_ids = sorted(groups)[: args.max_scenes]
    run_dir = args.outdir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    scene_manifests = []
    for scene_id in scene_ids:
        frames = groups[scene_id][: args.max_frames_per_scene]
        points = sample_scene_points(
            frames,
            max_frames=args.max_frames_per_scene,
            sample_stride=args.sample_stride,
            points_per_frame=args.points_per_frame,
            rng=rng,
        )
        boxes = choose_boxes(
            frames,
            points,
            sizes=args.box_sizes,
            boxes_per_scene=args.boxes_per_scene,
            min_total_pixels=args.min_total_pixels,
            min_visible_frames=args.min_visible_frames,
            mask_stride=args.mask_stride,
            max_attempts=args.max_attempts,
            rng=rng,
        )
        scene_manifest = write_scene_masks(scene_id, boxes, run_dir)
        scene_manifest["selected_frames"] = len(frames)
        scene_manifest["sampled_scene_points"] = int(points.shape[0])
        scene_manifests.append(scene_manifest)
        print(
            f"[INFO] {scene_id}: frames={len(frames)} points={points.shape[0]} boxes={len(boxes)}",
            flush=True,
        )
    summary = {
        "run_name": args.run_name,
        "frames_jsonl": str(args.frames_jsonl),
        "run_dir": str(run_dir),
        "scene_count": len(scene_manifests),
        "requested_boxes_per_scene": int(args.boxes_per_scene),
        "valid_floor": float(args.valid_floor),
        "box_sizes": [float(v) for v in args.box_sizes],
        "sample_stride": int(args.sample_stride),
        "mask_stride": int(args.mask_stride),
        "min_total_pixels": int(args.min_total_pixels),
        "min_visible_frames": int(args.min_visible_frames),
        "scenes": scene_manifests,
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(summary_path), "scene_count": len(scene_manifests)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
