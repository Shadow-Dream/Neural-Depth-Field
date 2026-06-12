#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav")
WORKSPACE = ROOT / "generation_workspace"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plan city-scale InfiniDepth windows for remaining invalid depth pixels, "
            "using the Stage 2 DFS/max-center-coverage semantics with rectangular InfiniDepth crops."
        )
    )
    parser.add_argument("--city", default="birmingham")
    parser.add_argument("--rgb", type=Path, default=None)
    parser.add_argument("--depth", type=Path, default=None)
    parser.add_argument("--no-depth-mask", type=Path, default=None)
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--window-width", type=int, default=672)
    parser.add_argument("--window-height", type=int, default=512)
    parser.add_argument("--downsample", type=int, default=8)
    parser.add_argument("--candidate-step-frac", type=float, default=0.5)
    parser.add_argument("--candidate-offsets-per-axis", type=int, default=2)
    parser.add_argument("--center-cover-frac", type=float, default=0.5)
    parser.add_argument("--min-target-ratio", type=float, default=0.0)
    parser.add_argument("--min-new-target-pixels", type=int, default=1)
    parser.add_argument("--min-overlap-ratio", type=float, default=0.08)
    parser.add_argument("--max-center-offset-frac", type=float, default=0.75)
    parser.add_argument("--tie-new-pixels-bin", type=int, default=64)
    parser.add_argument(
        "--tie-break",
        choices=("centered-new-pixels", "full-window-target"),
        default="full-window-target",
    )
    parser.add_argument("--preview-max-side", type=int, default=2400)
    parser.add_argument(
        "--target-policy",
        choices=("all_not_no_depth", "invalid_not_no_depth"),
        default="all_not_no_depth",
        help=(
            "Coverage target. all_not_no_depth covers every pixel outside the confirmed no-depth mask so valid "
            "depth regions can provide context/prior; invalid_not_no_depth only covers currently invalid depth."
        ),
    )
    return parser.parse_args()


def default_water_summary(city: str) -> Path:
    return WORKSPACE / "outputs" / city / "stage3" / "water_prefilled_depth_current.json"


def default_no_depth_mask(city: str) -> Path:
    return (
        WORKSPACE
        / "outputs"
        / city
        / "stage3"
        / "03_no_depth_sea_estuary_sam3_no_pure_river_v1"
        / "mask"
        / "sea_estuary_no_depth_raw_plus_exterior_no_pure_river.png"
    )


def default_outdir(city: str) -> Path:
    return WORKSPACE / "outputs" / city / "stage3" / "04_infinidepth_remaining_dfs_window_plan_v1"


def load_water_summary(city: str) -> dict[str, Any]:
    return json.loads(default_water_summary(city).read_text(encoding="utf-8"))


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def integral_image(mask: np.ndarray) -> np.ndarray:
    integral = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
    integral[1:, 1:] = mask.astype(np.uint8).cumsum(axis=0, dtype=np.int64).cumsum(axis=1, dtype=np.int64)
    return integral


def rect_sum(integral: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> int:
    return int(integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0])


def downsample_mask(mask: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return mask.copy()
    h, w = mask.shape
    small_size = (int(math.ceil(w / factor)), int(math.ceil(h / factor)))
    small = Image.fromarray(mask.astype(np.uint8) * 255, mode="L").resize(small_size, Image.Resampling.BOX)
    return np.asarray(small) > 0


def candidate_starts(length: int, tile: int, step: int, offsets_per_axis: int) -> list[int]:
    if tile >= length:
        return [0]
    max_start = length - tile
    starts = {0, max_start}
    offsets_per_axis = max(1, int(offsets_per_axis))
    offsets = {int(round(step * i / offsets_per_axis)) for i in range(offsets_per_axis)}
    for offset in offsets:
        pos = min(offset, max_start)
        while pos <= max_start:
            starts.add(int(pos))
            pos += step
    return sorted(starts)


def center_box(window: dict[str, Any], frac: float) -> tuple[int, int, int, int]:
    w = int(window["x1"] - window["x0"])
    h = int(window["y1"] - window["y0"])
    cw = max(1, int(round(w * frac)))
    ch = max(1, int(round(h * frac)))
    x0 = int(window["x0"] + (w - cw) // 2)
    y0 = int(window["y0"] + (h - ch) // 2)
    return x0, y0, x0 + cw, y0 + ch


def make_candidate_pool(
    *,
    target_small: np.ndarray,
    tile_w_small: int,
    tile_h_small: int,
    step_x_small: int,
    step_y_small: int,
    center_cover_frac: float,
    min_target_ratio: float,
    candidate_offsets_per_axis: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    h, w = target_small.shape
    x_starts = candidate_starts(w, tile_w_small, step_x_small, candidate_offsets_per_axis)
    y_starts = candidate_starts(h, tile_h_small, step_y_small, candidate_offsets_per_axis)
    target_integral = integral_image(target_small)
    candidates: list[dict[str, Any]] = []
    tile_area = int(tile_w_small * tile_h_small)
    for row, y0 in enumerate(y_starts):
        for col, x0 in enumerate(x_starts):
            x1 = x0 + tile_w_small
            y1 = y0 + tile_h_small
            target_pixels = rect_sum(target_integral, y0, y1, x0, x1)
            target_ratio = target_pixels / float(tile_area)
            if target_ratio < min_target_ratio:
                continue
            cand: dict[str, Any] = {
                "candidate_id": len(candidates),
                "candidate_row": row,
                "candidate_col": col,
                "x0": int(x0),
                "y0": int(y0),
                "x1": int(x1),
                "y1": int(y1),
                "width": int(tile_w_small),
                "height": int(tile_h_small),
                "target_pixels": int(target_pixels),
                "target_ratio": float(target_ratio),
            }
            cx0, cy0, cx1, cy1 = center_box(cand, center_cover_frac)
            center_target = rect_sum(target_integral, cy0, cy1, cx0, cx1)
            if center_target <= 0:
                continue
            yy, xx = np.where(target_small[cy0:cy1, cx0:cx1])
            cand.update(
                {
                    "center_x0": int(cx0),
                    "center_y0": int(cy0),
                    "center_x1": int(cx1),
                    "center_y1": int(cy1),
                    "center_target_pixels": int(center_target),
                    "center_flat_indices": ((yy + cy0) * w + (xx + cx0)).astype(np.int64),
                    "center_distance_sq": (
                        (yy + cy0 - ((cy0 + cy1 - 1) / 2.0)) ** 2
                        + (xx + cx0 - ((cx0 + cx1 - 1) / 2.0)) ** 2
                    ).astype(np.float32),
                }
            )
            candidates.append(cand)
    return candidates, {
        "candidate_count": int(len(candidates)),
        "candidate_grid_rows": int(len(y_starts)),
        "candidate_grid_cols": int(len(x_starts)),
        "candidate_rows_y0": [int(v) for v in y_starts],
        "candidate_cols_x0": [int(v) for v in x_starts],
    }


def intersection_area(a: dict[str, Any], b: dict[str, Any]) -> int:
    x0 = max(int(a["x0"]), int(b["x0"]))
    x1 = min(int(a["x1"]), int(b["x1"]))
    y0 = max(int(a["y0"]), int(b["y0"]))
    y1 = min(int(a["y1"]), int(b["y1"]))
    return max(0, x1 - x0) * max(0, y1 - y0)


def overlap_ok(a: dict[str, Any], b: dict[str, Any], area: int, min_overlap_ratio: float, max_dx: int, max_dy: int) -> bool:
    ax = (int(a["x0"]) + int(a["x1"])) / 2.0
    ay = (int(a["y0"]) + int(a["y1"])) / 2.0
    bx = (int(b["x0"]) + int(b["x1"])) / 2.0
    by = (int(b["y0"]) + int(b["y1"])) / 2.0
    if abs(ax - bx) > max_dx or abs(ay - by) > max_dy:
        return False
    return intersection_area(a, b) / float(area) >= min_overlap_ratio


def build_neighbors(candidates: list[dict[str, Any]], area: int, min_overlap_ratio: float, max_dx: int, max_dy: int) -> list[list[tuple[int, int]]]:
    neighbors: list[list[tuple[int, int]]] = [[] for _ in candidates]
    cell_w = max(1, int(max_dx))
    cell_h = max(1, int(max_dy))
    buckets: dict[tuple[int, int], list[int]] = {}
    centers: list[tuple[float, float]] = []
    for idx, candidate in enumerate(candidates):
        cx = (int(candidate["x0"]) + int(candidate["x1"])) / 2.0
        cy = (int(candidate["y0"]) + int(candidate["y1"])) / 2.0
        centers.append((cx, cy))
        buckets.setdefault((int(cx // cell_w), int(cy // cell_h)), []).append(idx)

    seen: set[tuple[int, int]] = set()
    for i, left in enumerate(candidates):
        bx = int(centers[i][0] // cell_w)
        by = int(centers[i][1] // cell_h)
        for yy in range(by - 1, by + 2):
            for xx in range(bx - 1, bx + 2):
                for j in buckets.get((xx, yy), []):
                    if j <= i:
                        continue
                    pair = (i, j)
                    if pair in seen:
                        continue
                    seen.add(pair)
                    right = candidates[j]
                    if not overlap_ok(left, right, area, min_overlap_ratio, max_dx, max_dy):
                        continue
                    overlap = intersection_area(left, right)
                    neighbors[i].append((j, overlap))
                    neighbors[j].append((i, overlap))
    return neighbors


def score_center(candidate: dict[str, Any], remaining_flat: np.ndarray) -> tuple[int, float]:
    remain = remaining_flat[candidate["center_flat_indices"]]
    new_pixels = int(remain.sum())
    if new_pixels <= 0:
        return 0, float("inf")
    return new_pixels, float(candidate["center_distance_sq"][remain].mean())


def tie_bucket(new_pixels: int, bin_size: int) -> int:
    bin_size = max(1, int(bin_size))
    return int(new_pixels if bin_size == 1 else new_pixels // bin_size)


def tie_values(candidate: dict[str, Any], mean_center_distance_sq: float, mode: str) -> tuple[Any, ...]:
    if mode == "centered-new-pixels":
        return (-mean_center_distance_sq, int(candidate["target_pixels"]), int(candidate["center_target_pixels"]))
    if mode == "full-window-target":
        return (int(candidate["target_pixels"]), -mean_center_distance_sq, int(candidate["center_target_pixels"]))
    raise ValueError(mode)


def choose_seed(
    candidates: list[dict[str, Any]],
    used: set[int],
    remaining_flat: np.ndarray,
    min_new_pixels: int,
    tie_break: str,
    tie_new_pixels_bin: int,
) -> tuple[int, int] | None:
    best_idx = None
    best_score = None
    best_new = 0
    for idx, cand in enumerate(candidates):
        if int(cand["candidate_id"]) in used:
            continue
        new_pixels, mean_dist = score_center(cand, remaining_flat)
        if new_pixels < min_new_pixels:
            continue
        score = (tie_bucket(new_pixels, tie_new_pixels_bin), *tie_values(cand, mean_dist, tie_break), new_pixels, -int(cand["candidate_id"]))
        if best_idx is None or score > best_score:
            best_idx = idx
            best_score = score
            best_new = new_pixels
    if best_idx is None:
        return None
    return int(best_idx), int(best_new)


def choose_next(
    candidates: list[dict[str, Any]],
    selected_indices: list[int],
    used: set[int],
    remaining_flat: np.ndarray,
    neighbors: list[list[tuple[int, int]]],
    min_new_pixels: int,
    tie_break: str,
    tie_new_pixels_bin: int,
) -> tuple[int, int, int, int] | None:
    parent_by_candidate: dict[int, tuple[int, int]] = {}
    for parent_idx in selected_indices:
        for cand_idx, overlap in neighbors[parent_idx]:
            cand = candidates[cand_idx]
            if int(cand["candidate_id"]) in used:
                continue
            prev = parent_by_candidate.get(cand_idx)
            if prev is None or overlap > prev[1]:
                parent_by_candidate[cand_idx] = (parent_idx, overlap)

    best = None
    best_score = None
    for cand_idx, (parent_idx, overlap) in parent_by_candidate.items():
        cand = candidates[cand_idx]
        new_pixels, mean_dist = score_center(cand, remaining_flat)
        if new_pixels < min_new_pixels:
            continue
        score = (tie_bucket(new_pixels, tie_new_pixels_bin), *tie_values(cand, mean_dist, tie_break), new_pixels, overlap, -int(cand["candidate_id"]))
        if best is None or score > best_score:
            best = (cand_idx, parent_idx, new_pixels, overlap)
            best_score = score
    return best


def serializable_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in candidate.items() if k not in {"center_flat_indices", "center_distance_sq"}}


def select_dfs_windows(
    *,
    target_small: np.ndarray,
    candidates: list[dict[str, Any]],
    tile_area_small: int,
    min_overlap_ratio: float,
    max_dx_small: int,
    max_dy_small: int,
    min_new_pixels: int,
    tie_break: str,
    tie_new_pixels_bin: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray]:
    remaining_flat = target_small.ravel().copy()
    neighbors = build_neighbors(candidates, tile_area_small, min_overlap_ratio, max_dx_small, max_dy_small)
    selected: list[dict[str, Any]] = []
    selected_indices: list[int] = []
    selected_pos_by_idx: dict[int, int] = {}
    used: set[int] = set()
    frontier: dict[int, tuple[int, int]] = {}
    branch_id = -1

    def add_frontier_from(parent_idx: int) -> None:
        for cand_idx, overlap in neighbors[parent_idx]:
            cand_id = int(candidates[cand_idx]["candidate_id"])
            if cand_id in used:
                continue
            prev = frontier.get(cand_idx)
            if prev is None or overlap > prev[1]:
                frontier[cand_idx] = (parent_idx, overlap)

    while int(remaining_flat.sum()) > 0:
        chosen_idx = None
        parent_idx = None
        new_pixels = 0
        parent_overlap = 0
        mode = "dfs_frontier_next"

        stale: list[int] = []
        best_score = None
        for cand_idx, (frontier_parent_idx, overlap) in frontier.items():
            cand = candidates[cand_idx]
            if int(cand["candidate_id"]) in used:
                stale.append(cand_idx)
                continue
            cand_new_pixels, mean_dist = score_center(cand, remaining_flat)
            if cand_new_pixels < min_new_pixels:
                stale.append(cand_idx)
                continue
            score = (
                tie_bucket(cand_new_pixels, tie_new_pixels_bin),
                *tie_values(cand, mean_dist, tie_break),
                cand_new_pixels,
                overlap,
                -int(cand["candidate_id"]),
            )
            if chosen_idx is None or score > best_score:
                chosen_idx = cand_idx
                parent_idx = frontier_parent_idx
                new_pixels = cand_new_pixels
                parent_overlap = overlap
                best_score = score
        for cand_idx in stale:
            frontier.pop(cand_idx, None)

        if chosen_idx is None:
            seed = choose_seed(candidates, used, remaining_flat, min_new_pixels, tie_break, tie_new_pixels_bin)
            if seed is None:
                break
            chosen_idx, new_pixels = seed
            branch_id += 1
            mode = "dfs_new_seed"
        chosen = candidates[chosen_idx]
        parent = None if parent_idx is None else candidates[parent_idx]
        rec = serializable_candidate(chosen)
        rec["window_index"] = int(len(selected))
        rec["branch_id"] = int(branch_id)
        rec["selection_mode"] = mode
        rec["parent_window_index"] = None if parent_idx is None else int(selected_pos_by_idx[parent_idx])
        rec["parent_candidate_id"] = None if parent is None else int(parent["candidate_id"])
        rec["parent_overlap_pixels_small"] = int(parent_overlap)
        rec["covered_center_target_pixels_small"] = int(new_pixels)
        used.add(int(chosen["candidate_id"]))
        frontier.pop(chosen_idx, None)
        remaining_flat[chosen["center_flat_indices"]] = False
        rec["remaining_target_pixels_small_after"] = int(remaining_flat.sum())
        selected.append(rec)
        selected_pos_by_idx[chosen_idx] = len(selected_indices)
        selected_indices.append(chosen_idx)
        add_frontier_from(chosen_idx)
    return selected, {
        "branch_count": int(branch_id + 1),
        "used_candidate_count": int(len(used)),
        "remaining_target_pixels_small_after": int(remaining_flat.sum()),
        "overlap_neighbor_edges": int(sum(len(v) for v in neighbors) // 2),
    }, remaining_flat.reshape(target_small.shape)


def project_to_highres(
    window: dict[str, Any],
    downsample: int,
    shape: tuple[int, int],
    tile_w: int,
    tile_h: int,
    center_cover_frac: float,
) -> dict[str, Any]:
    h, w = shape
    center_w = max(1, int(round(tile_w * center_cover_frac)))
    center_h = max(1, int(round(tile_h * center_cover_frac)))
    off_x = (tile_w - center_w) // 2
    off_y = (tile_h - center_h) // 2
    x0 = int(round(int(window["center_x0"]) * downsample - off_x))
    y0 = int(round(int(window["center_y0"]) * downsample - off_y))
    x0 = max(0, min(w - tile_w, x0))
    y0 = max(0, min(h - tile_h, y0))
    rec = dict(window)
    rec.update({"x0": x0, "y0": y0, "x1": x0 + tile_w, "y1": y0 + tile_h, "width": tile_w, "height": tile_h, "area": tile_w * tile_h})
    cx0, cy0, cx1, cy1 = center_box(rec, center_cover_frac)
    rec.update({"center_x0": cx0, "center_y0": cy0, "center_x1": cx1, "center_y1": cy1})
    return rec


def center_coverage_for(windows: list[dict[str, Any]], shape: tuple[int, int]) -> np.ndarray:
    coverage = np.zeros(shape, dtype=np.uint16)
    for win in windows:
        coverage[int(win["center_y0"]) : int(win["center_y1"]), int(win["center_x0"]) : int(win["center_x1"])] += 1
    return coverage


def full_coverage_for(windows: list[dict[str, Any]], shape: tuple[int, int]) -> np.ndarray:
    coverage = np.zeros(shape, dtype=np.uint16)
    for win in windows:
        coverage[int(win["y0"]) : int(win["y1"]), int(win["x0"]) : int(win["x1"])] += 1
    return coverage


def window_stats(win: dict[str, Any], target: np.ndarray, invalid: np.ndarray, no_depth: np.ndarray) -> dict[str, Any]:
    x0, x1, y0, y1 = (int(win[k]) for k in ("x0", "x1", "y0", "y1"))
    cx0, cx1, cy0, cy1 = (int(win[k]) for k in ("center_x0", "center_x1", "center_y0", "center_y1"))
    area = int((x1 - x0) * (y1 - y0))
    center_area = int((cx1 - cx0) * (cy1 - cy0))
    return {
        "target_pixels": int(target[y0:y1, x0:x1].sum()),
        "target_ratio": float(target[y0:y1, x0:x1].sum() / area),
        "center_target_pixels": int(target[cy0:cy1, cx0:cx1].sum()),
        "center_target_ratio": float(target[cy0:cy1, cx0:cx1].sum() / center_area),
        "invalid_depth_pixels": int(invalid[y0:y1, x0:x1].sum()),
        "no_depth_pixels": int(no_depth[y0:y1, x0:x1].sum()),
    }


def repair_projection_misses(
    windows: list[dict[str, Any]],
    *,
    target: np.ndarray,
    invalid: np.ndarray,
    no_depth: np.ndarray,
    tile_w: int,
    tile_h: int,
    center_cover_frac: float,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Cover high-res pixels missed by downsampled DFS projection.

    The repair keeps the same Stage 2 coverage contract: only the center region
    of a window marks target pixels as covered. It only adds windows when the
    downsampled projection leaves exact high-res target pixels outside all
    selected centers.
    """

    h, w = target.shape
    center_w = max(1, int(round(tile_w * center_cover_frac)))
    center_h = max(1, int(round(tile_h * center_cover_frac)))
    off_x = (tile_w - center_w) // 2
    off_y = (tile_h - center_h) // 2
    coverage = center_coverage_for(windows, target.shape)
    used_boxes = {(int(win["x0"]), int(win["y0"])) for win in windows}
    added: list[dict[str, Any]] = []

    while True:
        missing = target & (coverage == 0)
        if not np.any(missing):
            break
        ys, xs = np.where(missing)
        remaining_integral = integral_image(missing)
        best = None
        best_score = None
        # For every missed pixel, create the natural window whose center region
        # contains that pixel near its middle. Deduping keeps this cheap for the
        # sparse projection residues this pass is meant to fix.
        starts: set[tuple[int, int]] = set()
        for y, x in zip(ys.tolist(), xs.tolist()):
            x0 = int(max(0, min(w - tile_w, x - off_x - center_w // 2)))
            y0 = int(max(0, min(h - tile_h, y - off_y - center_h // 2)))
            starts.add((x0, y0))
        for x0, y0 in starts:
            if (x0, y0) in used_boxes:
                continue
            win = {"x0": x0, "y0": y0, "x1": x0 + tile_w, "y1": y0 + tile_h, "width": tile_w, "height": tile_h}
            cx0, cy0, cx1, cy1 = center_box(win, center_cover_frac)
            new_pixels = rect_sum(remaining_integral, cy0, cy1, cx0, cx1)
            if new_pixels <= 0:
                continue
            score = (new_pixels, int(target[y0 : y0 + tile_h, x0 : x0 + tile_w].sum()), -y0, -x0)
            if best is None or score > best_score:
                best = (x0, y0, cx0, cy0, cx1, cy1, new_pixels)
                best_score = score
        if best is None:
            break
        x0, y0, cx0, cy0, cx1, cy1, new_pixels = best
        rec: dict[str, Any] = {
            "candidate_id": f"repair_{len(added)}",
            "candidate_row": None,
            "candidate_col": None,
            "x0": int(x0),
            "y0": int(y0),
            "x1": int(x0 + tile_w),
            "y1": int(y0 + tile_h),
            "width": int(tile_w),
            "height": int(tile_h),
            "area": int(tile_w * tile_h),
            "center_x0": int(cx0),
            "center_y0": int(cy0),
            "center_x1": int(cx1),
            "center_y1": int(cy1),
            "window_index": int(len(windows)),
            "branch_id": None,
            "selection_mode": "highres_projection_repair",
            "parent_window_index": None,
            "parent_candidate_id": None,
            "parent_overlap_pixels_small": 0,
            "covered_center_target_pixels_small": None,
            "covered_center_target_pixels_repair": int(new_pixels),
            "remaining_target_pixels_small_after": None,
        }
        rec.update(window_stats(rec, target, invalid, no_depth))
        windows.append(rec)
        added.append(rec)
        used_boxes.add((int(x0), int(y0)))
        coverage[cy0:cy1, cx0:cx1] += 1

    return coverage, added


def make_windows(
    *,
    target: np.ndarray,
    invalid: np.ndarray,
    no_depth: np.ndarray,
    tile_w: int,
    tile_h: int,
    downsample: int,
    candidate_step_frac: float,
    candidate_offsets_per_axis: int,
    center_cover_frac: float,
    min_target_ratio: float,
    min_overlap_ratio: float,
    max_center_offset_frac: float,
    min_new_target_pixels: int,
    tie_break: str,
    tie_new_pixels_bin: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray, np.ndarray]:
    target_small = downsample_mask(target, downsample)
    tile_w_small = max(1, int(round(tile_w / downsample)))
    tile_h_small = max(1, int(round(tile_h / downsample)))
    step_x_small = max(1, int(round(tile_w_small * candidate_step_frac)))
    step_y_small = max(1, int(round(tile_h_small * candidate_step_frac)))
    candidates, candidate_meta = make_candidate_pool(
        target_small=target_small,
        tile_w_small=tile_w_small,
        tile_h_small=tile_h_small,
        step_x_small=step_x_small,
        step_y_small=step_y_small,
        center_cover_frac=center_cover_frac,
        min_target_ratio=min_target_ratio,
        candidate_offsets_per_axis=candidate_offsets_per_axis,
    )
    if not candidates:
        raise RuntimeError("no DFS candidates were generated")
    selected_small, select_meta, remaining_small = select_dfs_windows(
        target_small=target_small,
        candidates=candidates,
        tile_area_small=tile_w_small * tile_h_small,
        min_overlap_ratio=min_overlap_ratio,
        max_dx_small=max(1, int(round(tile_w * max_center_offset_frac / downsample))),
        max_dy_small=max(1, int(round(tile_h * max_center_offset_frac / downsample))),
        min_new_pixels=max(1, int(round(min_new_target_pixels / max(1, downsample * downsample)))),
        tie_break=tie_break,
        tie_new_pixels_bin=tie_new_pixels_bin,
    )
    windows: list[dict[str, Any]] = []
    for item in selected_small:
        projected = project_to_highres(item, downsample, target.shape, tile_w, tile_h, center_cover_frac)
        projected["window_index"] = len(windows)
        projected.update(window_stats(projected, target, invalid, no_depth))
        windows.append(projected)
    center_coverage, repair_windows = repair_projection_misses(
        windows,
        target=target,
        invalid=invalid,
        no_depth=no_depth,
        tile_w=tile_w,
        tile_h=tile_h,
        center_cover_frac=center_cover_frac,
    )
    full_coverage = full_coverage_for(windows, target.shape)
    meta = {
        **candidate_meta,
        **select_meta,
        "downsample": int(downsample),
        "target_small_hw": [int(target_small.shape[0]), int(target_small.shape[1])],
        "target_pixels_small": int(target_small.sum()),
        "tile_w_small": int(tile_w_small),
        "tile_h_small": int(tile_h_small),
        "step_x_small": int(step_x_small),
        "step_y_small": int(step_y_small),
        "center_cover_frac": float(center_cover_frac),
        "tie_break": tie_break,
        "tie_new_pixels_bin": int(max(1, tie_new_pixels_bin)),
        "missing_target_pixels_after_projection": int((target & (center_coverage == 0)).sum()),
        "missing_target_pixels_outside_full_windows_after_projection": int((target & (center_coverage == 0) & (full_coverage == 0)).sum()),
        "highres_projection_repair_window_count": int(len(repair_windows)),
    }
    return windows, meta, center_coverage, full_coverage


def preview_size(h: int, w: int, max_side: int) -> tuple[tuple[int, int], float]:
    scale = min(1.0, float(max_side) / float(max(h, w)))
    return (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), scale


def scale_box(win: dict[str, Any], scale: float, center: bool = False) -> tuple[int, int, int, int]:
    keys = ("center_x0", "center_y0", "center_x1", "center_y1") if center else ("x0", "y0", "x1", "y1")
    return tuple(int(round(int(win[k]) * scale)) for k in keys)


def save_overlays(
    *,
    rgb_path: Path,
    target: np.ndarray,
    no_depth: np.ndarray,
    center_coverage: np.ndarray,
    windows: list[dict[str, Any]],
    outdir: Path,
    max_side: int,
) -> dict[str, str]:
    h, w = target.shape
    size, scale = preview_size(h, w, max_side)
    rgb = Image.open(rgb_path).convert("RGB").resize(size, Image.Resampling.BOX)
    rgb_arr = np.asarray(rgb).astype(np.float32)
    target_p = np.asarray(Image.fromarray(target.astype(np.uint8) * 255, mode="L").resize(size, Image.Resampling.NEAREST)) > 0
    no_depth_p = np.asarray(Image.fromarray(no_depth.astype(np.uint8) * 255, mode="L").resize(size, Image.Resampling.NEAREST)) > 0
    cov_p = np.asarray(
        Image.fromarray(np.clip(center_coverage / max(1, int(center_coverage.max())) * 255, 0, 255).astype(np.uint8), mode="L").resize(
            size, Image.Resampling.NEAREST
        )
    )

    plan = rgb_arr.copy()
    plan[no_depth_p] = plan[no_depth_p] * 0.45 + np.array([25, 85, 230], dtype=np.float32) * 0.55
    plan[target_p] = plan[target_p] * 0.45 + np.array([255, 64, 64], dtype=np.float32) * 0.55
    plan_img = Image.fromarray(np.clip(plan, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(plan_img)
    for win in windows:
        draw.rectangle(scale_box(win, scale), outline=(255, 232, 0), width=1)
        if int(win["window_index"]) % 25 == 0:
            x0, y0, _, _ = scale_box(win, scale)
            draw.text((x0 + 2, y0 + 2), str(win["window_index"]), fill=(255, 232, 0))
    plan_path = outdir / "review/window_plan_overlay_max2400.png"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_img.save(plan_path)

    center_img = Image.fromarray(np.clip(plan, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(center_img)
    for win in windows:
        draw.rectangle(scale_box(win, scale, center=True), outline=(0, 255, 180), width=1)
    center_path = outdir / "review/center_half_coverage_boxes_overlay_max2400.png"
    center_img.save(center_path)

    heat = rgb_arr.copy()
    mask = cov_p > 0
    colors = np.zeros_like(heat)
    colors[..., 0] = cov_p
    colors[..., 1] = 200 - cov_p * 0.45
    colors[..., 2] = 35
    heat[mask] = heat[mask] * 0.50 + colors[mask] * 0.50
    heat[target_p] = heat[target_p] * 0.70 + np.array([255, 64, 64], dtype=np.float32) * 0.30
    cov_path = outdir / "review/center_window_coverage_overlay_max2400.png"
    Image.fromarray(np.clip(heat, 0, 255).astype(np.uint8)).save(cov_path)
    return {
        "window_plan_overlay": str(plan_path.resolve()),
        "center_half_boxes_overlay": str(center_path.resolve()),
        "center_window_coverage_overlay": str(cov_path.resolve()),
    }


def main() -> int:
    args = parse_args()
    city = str(args.city)
    water_summary = load_water_summary(city)
    rgb_path = (args.rgb or Path(water_summary["rgb_canvas"])).resolve()
    depth_path = (args.depth or Path(water_summary["outputs"]["depth_prefilled"])).resolve()
    no_depth_path = (args.no_depth_mask or default_no_depth_mask(city)).resolve()
    outdir = (args.outdir or default_outdir(city)).resolve()
    for sub in ("mask", "review", "tables"):
        (outdir / sub).mkdir(parents=True, exist_ok=True)

    depth = np.load(depth_path, mmap_mode="r")
    invalid_depth = ~(np.isfinite(depth) & (depth > 1e-6))
    no_depth = load_mask(no_depth_path)
    if invalid_depth.shape != no_depth.shape:
        raise SystemExit(f"shape mismatch depth={invalid_depth.shape} no_depth={no_depth.shape}")
    if args.target_policy == "all_not_no_depth":
        target = ~no_depth
    elif args.target_policy == "invalid_not_no_depth":
        target = invalid_depth & ~no_depth
    else:
        raise ValueError(f"unknown target policy: {args.target_policy}")

    windows, plan_meta, center_coverage, full_coverage = make_windows(
        target=target,
        invalid=invalid_depth,
        no_depth=no_depth,
        tile_w=int(args.window_width),
        tile_h=int(args.window_height),
        downsample=int(args.downsample),
        candidate_step_frac=float(args.candidate_step_frac),
        candidate_offsets_per_axis=int(args.candidate_offsets_per_axis),
        center_cover_frac=float(args.center_cover_frac),
        min_target_ratio=float(args.min_target_ratio),
        min_overlap_ratio=float(args.min_overlap_ratio),
        max_center_offset_frac=float(args.max_center_offset_frac),
        min_new_target_pixels=int(args.min_new_target_pixels),
        tie_break=str(args.tie_break),
        tie_new_pixels_bin=int(args.tie_new_pixels_bin),
    )

    missing_center = target & (center_coverage == 0)
    missing_full = target & (full_coverage == 0)
    save_mask(outdir / "mask/remaining_depth_completion_target_mask.png", target)
    save_mask(outdir / "mask/input_no_depth_exclusion_mask.png", no_depth)
    Image.fromarray(np.clip(center_coverage / max(1, int(center_coverage.max())) * 255, 0, 255).astype(np.uint8), mode="L").save(
        outdir / "mask/center_window_coverage_count_scaled.png"
    )
    save_mask(outdir / "mask/missing_target_after_center_coverage.png", missing_center)

    overlays = save_overlays(
        rgb_path=rgb_path,
        target=target,
        no_depth=no_depth,
        center_coverage=center_coverage,
        windows=windows,
        outdir=outdir,
        max_side=int(args.preview_max_side),
    )

    save_csv(outdir / "tables/windows.csv", windows)
    save_json(outdir / "tables/windows.json", windows)

    ys, xs = np.where(target)
    my, mx = np.where(missing_center)
    summary = {
        "script": str(Path(__file__).resolve()),
        "definition": (
            "Coverage target is controlled by target_policy. The default all_not_no_depth covers every pixel outside "
            "the confirmed sea+estuary+exterior no-depth mask, including finite depth pixels that can provide "
            "context/prior. Pure river is not part of that no-depth mask."
        ),
        "inputs": {
            "rgb": str(rgb_path),
            "depth": str(depth_path),
            "no_depth_mask": str(no_depth_path),
            "water_prefilled_summary": str(default_water_summary(city).resolve()),
        },
        "settings": {
            "window_width": int(args.window_width),
            "window_height": int(args.window_height),
            "target_policy": str(args.target_policy),
            "center_cover_frac": float(args.center_cover_frac),
            "center_width": int(round(args.window_width * args.center_cover_frac)),
            "center_height": int(round(args.window_height * args.center_cover_frac)),
            "downsample": int(args.downsample),
            "candidate_step_frac": float(args.candidate_step_frac),
            "candidate_offsets_per_axis": int(args.candidate_offsets_per_axis),
            "min_overlap_ratio": float(args.min_overlap_ratio),
            "max_center_offset_frac": float(args.max_center_offset_frac),
            "tie_break": str(args.tie_break),
            "tie_new_pixels_bin": int(args.tie_new_pixels_bin),
            "planning_method": (
                "Rectangular InfiniDepth adaptation of Stage 2 DFS planner: candidate windows are scored by "
                "remaining target pixels inside the center region only; only the center region marks pixels covered; "
                "DFS expands through overlapping neighboring windows and starts a new seed only when no frontier "
                "candidate can cover new center target pixels."
            ),
        },
        "counts": {
            "image_hw": [int(target.shape[0]), int(target.shape[1])],
            "invalid_depth_pixels": int(invalid_depth.sum()),
            "no_depth_pixels": int(no_depth.sum()),
            "invalid_pixels_inside_no_depth_mask": int((invalid_depth & no_depth).sum()),
            "coverage_target_pixels": int(target.sum()),
            "remaining_target_pixels": int(target.sum()),
            "invalid_depth_pixels_inside_coverage_target": int((invalid_depth & target).sum()),
            "finite_depth_pixels_inside_coverage_target": int(((~invalid_depth) & target).sum()),
            "remaining_target_bbox_yx": [int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1] if ys.size else None,
            "window_count": int(len(windows)),
            "center_covered_target_pixels": int((target & (center_coverage > 0)).sum()),
            "missing_target_pixels_after_center_coverage": int(missing_center.sum()),
            "missing_target_bbox_yx": [int(my.min()), int(my.max()) + 1, int(mx.min()), int(mx.max()) + 1] if my.size else None,
            "missing_target_pixels_outside_full_windows": int(missing_full.sum()),
            "max_center_coverage_count": int(center_coverage.max()),
        },
        "dfs_layout": plan_meta,
        "outputs": {
            "target_mask": str((outdir / "mask/remaining_depth_completion_target_mask.png").resolve()),
            "no_depth_mask_copy": str((outdir / "mask/input_no_depth_exclusion_mask.png").resolve()),
            "center_coverage_count_scaled": str((outdir / "mask/center_window_coverage_count_scaled.png").resolve()),
            "missing_target_after_center_coverage": str((outdir / "mask/missing_target_after_center_coverage.png").resolve()),
            "windows_csv": str((outdir / "tables/windows.csv").resolve()),
            "windows_json": str((outdir / "tables/windows.json").resolve()),
            **overlays,
        },
    }
    save_json(outdir / "summary.json", summary)
    print(json.dumps({"counts": summary["counts"], "outputs": summary["outputs"]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
