#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


DEFAULT_ROOT = Path("/data/dataset/scannet/scannet_2d")
DEFAULT_OUTDIR = Path("outputs/scannet/ndf_generalization_v1")


def read_ids(path: Path) -> list[int] | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return [int(tok) for tok in text.replace(",", " ").split()]


def ids_from_dir(path: Path, suffix: str) -> set[int]:
    if not path.exists():
        return set()
    out = set()
    for item in path.glob(f"*{suffix}"):
        try:
            out.add(int(item.stem))
        except ValueError:
            continue
    return out


def finite_matrix(path: Path, shape: tuple[int, int] = (4, 4)) -> tuple[bool, list[float] | None]:
    try:
        mat = np.loadtxt(path, dtype=np.float64)
    except Exception:
        return False, None
    if mat.shape != shape or not np.isfinite(mat).all():
        return False, None
    return True, mat.reshape(-1).tolist()


def pose_center(path: Path) -> tuple[bool, np.ndarray | None]:
    try:
        mat = np.loadtxt(path, dtype=np.float64)
    except Exception:
        return False, None
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        return False, None
    return True, mat[:3, 3].astype(np.float64)


def depth_stats(path: Path) -> dict | None:
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2:
        return None
    valid = depth > 0
    valid_count = int(valid.sum())
    total = int(depth.size)
    if valid_count == 0:
        return {
            "depth_size": [int(depth.shape[1]), int(depth.shape[0])],
            "valid_pixels": 0,
            "total_pixels": total,
            "valid_ratio": 0.0,
            "depth_min_m": None,
            "depth_p50_m": None,
            "depth_p95_m": None,
            "depth_max_m": None,
        }
    vals = depth[valid].astype(np.float32) / 1000.0
    return {
        "depth_size": [int(depth.shape[1]), int(depth.shape[0])],
        "valid_pixels": valid_count,
        "total_pixels": total,
        "valid_ratio": float(valid_count / total),
        "depth_min_m": float(vals.min()),
        "depth_p50_m": float(np.quantile(vals, 0.50)),
        "depth_p95_m": float(np.quantile(vals, 0.95)),
        "depth_max_m": float(vals.max()),
    }


def image_size(path: Path) -> list[int] | None:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    return [int(image.shape[1]), int(image.shape[0])]


def quantiles(values: list[float], qs: Iterable[float]) -> dict[str, float | None]:
    if not values:
        return {f"p{int(q * 100):02d}": None for q in qs}
    arr = np.asarray(values, dtype=np.float64)
    return {f"p{int(q * 100):02d}": float(np.quantile(arr, q)) for q in qs}


def summarize_threshold(frames: list[dict], threshold: float) -> dict:
    kept = [f for f in frames if f["pose_ok"] and f["depth_ok"] and f["valid_ratio"] >= threshold]
    scene_to_counts: dict[str, int] = {}
    scene_to_all_centers: dict[str, list[list[float]]] = {}
    scene_to_kept_centers: dict[str, list[list[float]]] = {}
    for f in frames:
        scene = f["scene_id"]
        if f.get("camera_center") is not None:
            scene_to_all_centers.setdefault(scene, []).append(f["camera_center"])
    for f in kept:
        scene = f["scene_id"]
        scene_to_counts[scene] = scene_to_counts.get(scene, 0) + 1
        if f.get("camera_center") is not None:
            scene_to_kept_centers.setdefault(scene, []).append(f["camera_center"])

    coverage_ratios = []
    for scene, all_centers in scene_to_all_centers.items():
        kept_centers = scene_to_kept_centers.get(scene, [])
        if len(all_centers) < 2 or len(kept_centers) < 2:
            continue
        all_arr = np.asarray(all_centers, dtype=np.float64)
        kept_arr = np.asarray(kept_centers, dtype=np.float64)
        all_diag = float(np.linalg.norm(all_arr.max(axis=0) - all_arr.min(axis=0)))
        kept_diag = float(np.linalg.norm(kept_arr.max(axis=0) - kept_arr.min(axis=0)))
        if all_diag > 1e-6:
            coverage_ratios.append(min(kept_diag / all_diag, 1.0))

    counts = list(scene_to_counts.values())
    return {
        "threshold": float(threshold),
        "kept_frames": int(len(kept)),
        "kept_frame_ratio": float(len(kept) / max(len(frames), 1)),
        "kept_scenes": int(len(scene_to_counts)),
        "frames_per_kept_scene": {
            "min": int(min(counts)) if counts else 0,
            "median": float(np.median(counts)) if counts else 0.0,
            "mean": float(np.mean(counts)) if counts else 0.0,
            "max": int(max(counts)) if counts else 0,
        },
        "trajectory_bbox_diag_coverage_ratio": {
            "median": float(np.median(coverage_ratios)) if coverage_ratios else None,
            "p10": float(np.quantile(coverage_ratios, 0.10)) if coverage_ratios else None,
            "p90": float(np.quantile(coverage_ratios, 0.90)) if coverage_ratios else None,
        },
    }


def select_frame_ids(scene: Path, frame_step: int, max_frames: int | None) -> list[int]:
    color_ids = ids_from_dir(scene / "color", ".jpg")
    depth_ids = ids_from_dir(scene / "depth", ".png")
    pose_ids = ids_from_dir(scene / "pose", ".txt")
    frame_ids = read_ids(scene / "frame.txt")
    if frame_ids is None:
        ids = sorted(color_ids & depth_ids & pose_ids)
    else:
        ids = [fid for fid in frame_ids if fid in color_ids and fid in depth_ids and fid in pose_ids]
    if frame_step > 1:
        ids = ids[::frame_step]
    if max_frames is not None:
        ids = ids[:max_frames]
    return ids


def process_scene(scene: Path, args: argparse.Namespace, frames_f) -> dict:
    scene_id = scene.name
    ids = select_frame_ids(scene, args.frame_step, args.max_frames_per_scene)
    intrinsic_ok, intrinsic_flat = finite_matrix(scene / "depth_intrinsic.txt")
    axis_ok, axis_flat = finite_matrix(scene / "axis_align_matrix.txt")

    frame_records = []
    missing_depth = 0
    bad_depth = 0
    bad_pose = 0
    bad_color = 0
    for fid in ids:
        color_path = scene / "color" / f"{fid}.jpg"
        depth_path = scene / "depth" / f"{fid}.png"
        pose_path = scene / "pose" / f"{fid}.txt"
        dstat = depth_stats(depth_path)
        depth_ok = dstat is not None
        if not depth_ok:
            missing_depth += 1
            bad_depth += 1
            dstat = {
                "depth_size": None,
                "valid_pixels": 0,
                "total_pixels": 0,
                "valid_ratio": 0.0,
                "depth_min_m": None,
                "depth_p50_m": None,
                "depth_p95_m": None,
                "depth_max_m": None,
            }
        pose_ok, center = pose_center(pose_path)
        if not pose_ok:
            bad_pose += 1
        rgb_size = None
        if args.check_rgb_size:
            rgb_size = image_size(color_path)
            if rgb_size is None:
                bad_color += 1
        rec = {
            "scene_id": scene_id,
            "frame_id": int(fid),
            "color_path": str(color_path),
            "depth_path": str(depth_path),
            "pose_path": str(pose_path),
            "depth_intrinsic_path": str(scene / "depth_intrinsic.txt"),
            "axis_align_matrix_path": str(scene / "axis_align_matrix.txt"),
            "intrinsic_ok": bool(intrinsic_ok),
            "axis_align_ok": bool(axis_ok),
            "pose_ok": bool(pose_ok),
            "depth_ok": bool(depth_ok),
            "rgb_size": rgb_size,
            "camera_center": center.tolist() if center is not None else None,
            **dstat,
        }
        frames_f.write(json.dumps(rec, sort_keys=True) + "\n")
        frame_records.append(rec)

    ratios = [float(f["valid_ratio"]) for f in frame_records if f["depth_ok"]]
    depth_max = [float(f["depth_max_m"]) for f in frame_records if f["depth_max_m"] is not None]
    return {
        "scene_id": scene_id,
        "scene_path": str(scene),
        "selected_frames": int(len(ids)),
        "processed_frames": int(len(frame_records)),
        "bad_depth_frames": int(bad_depth),
        "missing_depth_frames": int(missing_depth),
        "bad_pose_frames": int(bad_pose),
        "bad_color_frames": int(bad_color),
        "intrinsic_ok": bool(intrinsic_ok),
        "axis_align_ok": bool(axis_ok),
        "depth_intrinsic": intrinsic_flat,
        "axis_align_matrix": axis_flat,
        "valid_ratio": quantiles(ratios, [0.0, 0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99, 1.0]),
        "depth_max_m": quantiles(depth_max, [0.0, 0.50, 0.90, 0.95, 0.99, 1.0]),
    }, frame_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ScanNet frame manifest and depth-validity statistics.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--scene-prefix", default="scene")
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--max-frames-per-scene", type=int, default=None)
    parser.add_argument("--check-rgb-size", action="store_true")
    parser.add_argument("--train-valid-floor", type=float, default=0.50)
    parser.add_argument("--eval-valid-floor", type=float, default=0.70)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.frame_step < 1:
        raise ValueError("--frame-step must be >= 1")
    manifest_dir = args.outdir / "manifests"
    stats_dir = args.outdir / "cached_stats"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    scenes = sorted(p for p in args.root.iterdir() if p.is_dir() and p.name.startswith(args.scene_prefix))
    if args.max_scenes is not None:
        scenes = scenes[: args.max_scenes]

    tag = f"s{len(scenes)}_step{args.frame_step}"
    if args.max_frames_per_scene is not None:
        tag += f"_maxf{args.max_frames_per_scene}"
    frames_path = manifest_dir / f"frames_{tag}.jsonl"
    scenes_path = manifest_dir / f"scenes_{tag}.json"
    summary_path = stats_dir / f"summary_{tag}.json"

    scene_summaries = []
    all_frames = []
    with frames_path.open("w", encoding="utf-8") as frames_f:
        for idx, scene in enumerate(scenes):
            summary, frames = process_scene(scene, args, frames_f)
            scene_summaries.append(summary)
            all_frames.extend(frames)
            if (idx + 1) % 25 == 0:
                print(f"[INFO] processed {idx + 1}/{len(scenes)} scenes", flush=True)

    ratios = [float(f["valid_ratio"]) for f in all_frames if f["depth_ok"]]
    depth_max = [float(f["depth_max_m"]) for f in all_frames if f["depth_max_m"] is not None]
    summary = {
        "root": str(args.root),
        "outdir": str(args.outdir),
        "scene_count": int(len(scenes)),
        "frame_count": int(len(all_frames)),
        "frame_step": int(args.frame_step),
        "max_frames_per_scene": args.max_frames_per_scene,
        "check_rgb_size": bool(args.check_rgb_size),
        "frames_jsonl": str(frames_path),
        "scenes_json": str(scenes_path),
        "valid_ratio_quantiles": quantiles(ratios, [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]),
        "depth_max_m_quantiles": quantiles(depth_max, [0.0, 0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99, 1.0]),
        "threshold_audit": {
            "train_provisional": summarize_threshold(all_frames, args.train_valid_floor),
            "eval_provisional": summarize_threshold(all_frames, args.eval_valid_floor),
        },
        "notes": [
            "0.50 and 0.70 are provisional floors only; use threshold_audit to decide whether they retain enough views.",
            "This manifest may be sampled if frame_step > 1 or max_frames_per_scene is set.",
        ],
    }
    scenes_path.write_text(json.dumps({"scenes": scene_summaries}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
