#!/usr/bin/env python3
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav")
WORKSPACE = ROOT / "generation_workspace"


def stage1(city: str) -> Path:
    return WORKSPACE / "outputs" / city / "stage1"


def default_stage2_01(city: str) -> Path:
    return WORKSPACE / "outputs" / city / "stage2" / "01_aligned_small_holes_rgb_height_knn_then_erode_v1"


def default_image(city: str) -> Path:
    return default_stage2_01(city) / "rgb" / "stage2_01_rgb_knn_prefilled.png"


def default_invalid_mask(city: str) -> Path:
    return default_stage2_01(city) / "mask" / "stage2_01_remaining_invalid_mask.png"


def default_inside_mask(city: str) -> Path:
    summary_path = stage1(city) / "02_native_boundary_pad1q_v1" / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        inside_mask = summary.get("outputs", {}).get("inside_keep_mask")
        if inside_mask:
            return Path(inside_mask)
    candidates = sorted((stage1(city) / "02_native_boundary_pad1q_v1" / "inside_keep_mask").glob("*.png"))
    if candidates:
        return candidates[0]
    return stage1(city) / "02_native_boundary_pad1q_v1" / "inside_keep_mask" / "outside_mask.png"


def default_outdir(city: str) -> Path:
    return WORKSPACE / "outputs" / city / "stage2" / "02_nb2_rgb_dfs_window_plan_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plan native-scale Stage 2 Nano Banana 2 RGB DFS windows.")
    parser.add_argument("--city", default="birmingham", help="City key used for default input/output paths.")
    parser.add_argument("--image", default=None)
    parser.add_argument("--invalid-mask", default=None, help="Only used for statistics/review overlays; planning target is inside-boundary.")
    parser.add_argument("--inside-mask", default=None)
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--tile-size", type=int, default=1328)
    parser.add_argument("--downsample", type=int, default=8)
    parser.add_argument("--candidate-step-frac", type=float, default=0.5)
    parser.add_argument(
        "--candidate-offsets-per-axis",
        type=int,
        default=2,
        help=(
            "Number of phase offsets to use for the candidate grid on each axis. "
            "Each phase keeps the configured step, so this adds alternate aligned grids without forcing a smaller coverage step."
        ),
    )
    parser.add_argument("--center-cover-frac", type=float, default=0.5)
    parser.add_argument("--min-inside-ratio", type=float, default=0.0)
    parser.add_argument("--min-target-ratio", type=float, default=0.0)
    parser.add_argument("--min-new-target-pixels", type=int, default=1)
    parser.add_argument("--min-overlap-ratio", type=float, default=0.08)
    parser.add_argument(
        "--tie-break",
        choices=["centered-new-pixels", "full-window-target"],
        default="full-window-target",
        help="Tie-break used after equal center-half remaining target coverage.",
    )
    parser.add_argument(
        "--tie-new-pixels-bin",
        type=int,
        default=64,
        help=(
            "Quantize center-half remaining target coverage before tie-break. "
            "Use 1 for exact ties; larger values treat small coverage differences as ties."
        ),
    )
    parser.add_argument(
        "--max-center-offset-frac",
        type=float,
        default=0.75,
        help="Max x/y center offset for DFS expansion as a fraction of the high-res tile size.",
    )
    parser.add_argument("--preview-max-side", type=int, default=2400)
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).copy()


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        path.write_text("", encoding="utf-8")
        return
    keys = []
    for record in records:
        for key in record.keys():
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def integral_image(values: np.ndarray) -> np.ndarray:
    integral = np.zeros((values.shape[0] + 1, values.shape[1] + 1), dtype=np.int64)
    integral[1:, 1:] = values.cumsum(axis=0, dtype=np.int64).cumsum(axis=1, dtype=np.int64)
    return integral


def rect_sum(integral: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> int:
    return int(integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0])


def mask_integral(mask: np.ndarray) -> np.ndarray:
    return integral_image(mask.astype(np.uint8))


def window_stats(
    *,
    x0: int,
    y0: int,
    tile_size: int,
    shape: tuple[int, int],
    invalid: np.ndarray,
    inside: np.ndarray,
) -> dict:
    height, width = shape
    x0 = int(max(0, min(width - tile_size, x0)))
    y0 = int(max(0, min(height - tile_size, y0)))
    x1 = int(min(width, x0 + tile_size))
    y1 = int(min(height, y0 + tile_size))
    tile_invalid = invalid[y0:y1, x0:x1]
    tile_inside = inside[y0:y1, x0:x1]
    area = int((y1 - y0) * (x1 - x0))
    invalid_pixels = int(tile_invalid.sum())
    inside_pixels = int(tile_inside.sum())
    context_pixels = int((tile_inside & ~tile_invalid).sum())
    return {
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "width": int(x1 - x0),
        "height": int(y1 - y0),
        "area": area,
        "invalid_pixels": invalid_pixels,
        "invalid_ratio": float(invalid_pixels / area),
        "inside_pixels": inside_pixels,
        "inside_ratio": float(inside_pixels / area),
        "outside_pixels": int(area - inside_pixels),
        "outside_ratio": float((area - inside_pixels) / area),
        "valid_inside_context_pixels": context_pixels,
        "valid_inside_context_ratio": float(context_pixels / area),
    }


def coverage_for(windows: list[dict], shape: tuple[int, int]) -> np.ndarray:
    coverage = np.zeros(shape, dtype=np.uint16)
    for window in windows:
        coverage[window["y0"] : window["y1"], window["x0"] : window["x1"]] += 1
    return coverage


def intersection_area(a: dict, b: dict) -> int:
    x0 = max(a["x0"], b["x0"])
    x1 = min(a["x1"], b["x1"])
    y0 = max(a["y0"], b["y0"])
    y1 = min(a["y1"], b["y1"])
    return max(0, x1 - x0) * max(0, y1 - y0)



def downsample_mask(mask: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return mask.copy()
    height, width = mask.shape
    out_w = int(math.ceil(width / factor))
    out_h = int(math.ceil(height / factor))
    small = Image.fromarray(mask.astype(np.uint8) * 255, mode="L").resize((out_w, out_h), Image.Resampling.BOX)
    return np.asarray(small) > 0


def candidate_starts(length: int, tile_size: int, step: int, offsets_per_axis: int) -> list[int]:
    if tile_size >= length:
        return [0]
    if step <= 0:
        raise ValueError("candidate step must be positive")
    max_start = length - tile_size
    offsets_per_axis = max(1, int(offsets_per_axis))
    starts = {0, max_start}
    offsets = {int(round(step * i / offsets_per_axis)) for i in range(offsets_per_axis)}
    for offset in offsets:
        pos = int(min(offset, max_start))
        while pos <= max_start:
            starts.add(pos)
            pos += step
    return sorted(starts)


def center_box(window: dict, cover_frac: float) -> tuple[int, int, int, int]:
    width = window["x1"] - window["x0"]
    height = window["y1"] - window["y0"]
    cover_w = max(1, int(round(width * cover_frac)))
    cover_h = max(1, int(round(height * cover_frac)))
    x0 = window["x0"] + (width - cover_w) // 2
    y0 = window["y0"] + (height - cover_h) // 2
    return x0, y0, x0 + cover_w, y0 + cover_h


def make_candidate_pool(
    *,
    target_small: np.ndarray,
    tile_small: int,
    step_small: int,
    center_cover_frac: float,
    min_inside_ratio: float,
    min_target_ratio: float,
    candidate_offsets_per_axis: int,
) -> tuple[list[dict], dict]:
    height, width = target_small.shape
    y_starts = candidate_starts(height, tile_small, step_small, candidate_offsets_per_axis)
    x_starts = candidate_starts(width, tile_small, step_small, candidate_offsets_per_axis)
    target_integral = mask_integral(target_small)
    flat_target = target_small.ravel()
    candidates = []
    tile_area = tile_small * tile_small
    for row, y0 in enumerate(y_starts):
        for col, x0 in enumerate(x_starts):
            x1 = x0 + tile_small
            y1 = y0 + tile_small
            target_pixels = rect_sum(target_integral, y0, y1, x0, x1)
            target_ratio = target_pixels / float(tile_area)
            if target_ratio < min_target_ratio or target_ratio < min_inside_ratio:
                continue
            candidate = {
                "candidate_id": int(len(candidates)),
                "candidate_row": int(row),
                "candidate_col": int(col),
                "x0": int(x0),
                "y0": int(y0),
                "x1": int(x1),
                "y1": int(y1),
                "width": int(tile_small),
                "height": int(tile_small),
                "target_pixels": int(target_pixels),
                "target_ratio": float(target_ratio),
            }
            cx0, cy0, cx1, cy1 = center_box(candidate, center_cover_frac)
            center_target_pixels = rect_sum(target_integral, cy0, cy1, cx0, cx1)
            if center_target_pixels <= 0:
                continue
            yy, xx = np.where(target_small[cy0:cy1, cx0:cx1])
            center_flat_indices = ((yy + cy0) * width + (xx + cx0)).astype(np.int64)
            center_y = (cy0 + cy1 - 1) / 2.0
            center_x = (cx0 + cx1 - 1) / 2.0
            center_distance_sq = ((yy + cy0 - center_y) ** 2 + (xx + cx0 - center_x) ** 2).astype(np.float32)
            candidate.update(
                {
                    "center_x0": int(cx0),
                    "center_y0": int(cy0),
                    "center_x1": int(cx1),
                    "center_y1": int(cy1),
                    "center_target_pixels": int(center_target_pixels),
                    "center_flat_indices": center_flat_indices,
                    "center_distance_sq": center_distance_sq,
                }
            )
            candidates.append(candidate)
    return candidates, {
        "candidate_count": int(len(candidates)),
        "candidate_grid_rows": int(len(y_starts)),
        "candidate_grid_cols": int(len(x_starts)),
        "candidate_rows_y0": [int(v) for v in y_starts],
        "candidate_cols_x0": [int(v) for v in x_starts],
        "target_flat_pixels": int(flat_target.sum()),
    }


def small_intersection_area(a: dict, b: dict) -> int:
    x0 = max(a["x0"], b["x0"])
    x1 = min(a["x1"], b["x1"])
    y0 = max(a["y0"], b["y0"])
    y1 = min(a["y1"], b["y1"])
    return max(0, x1 - x0) * max(0, y1 - y0)


def small_overlap_ok(a: dict, b: dict, tile_small: int, min_overlap_ratio: float, max_center_offset_small: int) -> bool:
    ax = (a["x0"] + a["x1"]) / 2.0
    ay = (a["y0"] + a["y1"]) / 2.0
    bx = (b["x0"] + b["x1"]) / 2.0
    by = (b["y0"] + b["y1"]) / 2.0
    if abs(ax - bx) > max_center_offset_small or abs(ay - by) > max_center_offset_small:
        return False
    return small_intersection_area(a, b) / float(tile_small * tile_small) >= min_overlap_ratio


def build_overlap_neighbors(candidates: list[dict], tile_small: int, min_overlap_ratio: float, max_center_offset_small: int) -> list[list[tuple[int, int]]]:
    neighbors: list[list[tuple[int, int]]] = [[] for _ in candidates]
    for i, left in enumerate(candidates):
        for j in range(i + 1, len(candidates)):
            right = candidates[j]
            if not small_overlap_ok(left, right, tile_small, min_overlap_ratio, max_center_offset_small):
                continue
            overlap = small_intersection_area(left, right)
            neighbors[i].append((j, overlap))
            neighbors[j].append((i, overlap))
    return neighbors


def score_center(candidate: dict, remaining_flat: np.ndarray) -> tuple[int, float]:
    remaining_mask = remaining_flat[candidate["center_flat_indices"]]
    new_pixels = int(remaining_mask.sum())
    if new_pixels <= 0:
        return 0, float("inf")
    mean_center_distance_sq = float(candidate["center_distance_sq"][remaining_mask].mean())
    return new_pixels, mean_center_distance_sq


def tie_values(candidate: dict, mean_center_distance_sq: float, mode: str) -> tuple:
    if mode == "centered-new-pixels":
        return (-mean_center_distance_sq, candidate["target_pixels"], candidate["center_target_pixels"])
    if mode == "full-window-target":
        return (candidate["target_pixels"], -mean_center_distance_sq, candidate["center_target_pixels"])
    raise ValueError(f"unknown tie-break mode: {mode}")


def tie_coverage_bucket(new_pixels: int, bin_size: int) -> int:
    bin_size = max(1, int(bin_size))
    if bin_size == 1:
        return int(new_pixels)
    return int(new_pixels // bin_size)


def choose_seed(
    candidates: list[dict],
    used_ids: set[int],
    remaining_flat: np.ndarray,
    min_new_pixels: int,
    tie_break: str,
    tie_new_pixels_bin: int,
) -> tuple[int, int] | None:
    best_idx = None
    best_score = None
    best_new_pixels = 0
    for idx, candidate in enumerate(candidates):
        if candidate["candidate_id"] in used_ids:
            continue
        new_pixels, mean_center_distance_sq = score_center(candidate, remaining_flat)
        if new_pixels < min_new_pixels:
            continue
        score = (
            tie_coverage_bucket(new_pixels, tie_new_pixels_bin),
            *tie_values(candidate, mean_center_distance_sq, tie_break),
            new_pixels,
            -candidate["candidate_id"],
        )
        if best_idx is None or score > best_score:
            best_idx = idx
            best_score = score
            best_new_pixels = new_pixels
    if best_idx is None:
        return None
    return int(best_idx), int(best_new_pixels)


def choose_next(
    candidates: list[dict],
    selected_indices: list[int],
    used_ids: set[int],
    remaining_flat: np.ndarray,
    neighbors: list[list[tuple[int, int]]],
    min_new_pixels: int,
    tie_break: str,
    tie_new_pixels_bin: int,
) -> tuple[int, int, int, int] | None:
    best = None
    best_score = None
    parent_by_candidate: dict[int, tuple[int, int]] = {}
    for parent_idx in selected_indices:
        parent = candidates[parent_idx]
        for cand_idx, overlap in neighbors[parent_idx]:
            candidate = candidates[cand_idx]
            if candidate["candidate_id"] in used_ids:
                continue
            prev = parent_by_candidate.get(cand_idx)
            if prev is None or overlap > prev[1]:
                parent_by_candidate[cand_idx] = (parent_idx, overlap)

    for cand_idx, (parent_idx, parent_overlap) in parent_by_candidate.items():
        candidate = candidates[cand_idx]
        new_pixels, mean_center_distance_sq = score_center(candidate, remaining_flat)
        if new_pixels < min_new_pixels:
            continue
        score = (
            tie_coverage_bucket(new_pixels, tie_new_pixels_bin),
            *tie_values(candidate, mean_center_distance_sq, tie_break),
            new_pixels,
            parent_overlap,
            -candidate["candidate_id"],
        )
        if best is None or score > best_score:
            best = (cand_idx, parent_idx, new_pixels, parent_overlap)
            best_score = score
    return best


def serializable_candidate(candidate: dict) -> dict:
    return {key: value for key, value in candidate.items() if key not in {"center_flat_indices", "center_distance_sq"}}


def select_dfs_windows(
    *,
    target_small: np.ndarray,
    candidates: list[dict],
    tile_small: int,
    center_cover_frac: float,
    min_overlap_ratio: float,
    max_center_offset_small: int,
    min_new_pixels: int,
    tie_break: str,
    tie_new_pixels_bin: int,
) -> tuple[list[dict], dict, np.ndarray]:
    remaining_flat = target_small.ravel().copy()
    neighbors = build_overlap_neighbors(candidates, tile_small, min_overlap_ratio, max_center_offset_small)
    selected: list[dict] = []
    selected_indices: list[int] = []
    used_ids: set[int] = set()
    branch_id = -1
    while int(remaining_flat.sum()) > 0:
        chosen_idx = None
        parent_idx = None
        new_pixels = 0
        parent_overlap = 0
        mode = "dfs_frontier_next"
        if selected_indices:
            next_choice = choose_next(
                candidates,
                selected_indices,
                used_ids,
                remaining_flat,
                neighbors,
                min_new_pixels,
                tie_break,
                tie_new_pixels_bin,
            )
            if next_choice is not None:
                chosen_idx, parent_idx, new_pixels, parent_overlap = next_choice
        if chosen_idx is None:
            seed_choice = choose_seed(candidates, used_ids, remaining_flat, min_new_pixels, tie_break, tie_new_pixels_bin)
            if seed_choice is None:
                break
            chosen_idx, new_pixels = seed_choice
            branch_id += 1
            mode = "dfs_new_seed"

        chosen = candidates[chosen_idx]
        parent = None if parent_idx is None else candidates[parent_idx]
        record = serializable_candidate(chosen)
        record["window_index"] = int(len(selected))
        record["branch_id"] = int(branch_id)
        record["selection_mode"] = mode
        record["parent_window_index"] = None if parent_idx is None else int(selected_indices.index(parent_idx))
        record["parent_candidate_id"] = None if parent is None else int(parent["candidate_id"])
        record["parent_overlap_pixels_small"] = int(parent_overlap)
        record["covered_center_target_pixels_small"] = int(new_pixels)
        used_ids.add(int(record["candidate_id"]))
        remaining_flat[chosen["center_flat_indices"]] = False
        record["remaining_target_pixels_small_after"] = int(remaining_flat.sum())
        selected.append(record)
        selected_indices.append(chosen_idx)

    meta = {
        "branch_count": int(branch_id + 1),
        "used_candidate_count": int(len(used_ids)),
        "remaining_target_pixels_small_after": int(remaining_flat.sum()),
        "overlap_neighbor_edges": int(sum(len(v) for v in neighbors) // 2),
        "tie_new_pixels_bin": int(max(1, tie_new_pixels_bin)),
    }
    return selected, meta, remaining_flat.reshape(target_small.shape)


def project_window_to_highres(window: dict, downsample: int, shape: tuple[int, int], tile_size: int, center_cover_frac: float) -> dict:
    height, width = shape
    center_w = max(1, int(round(tile_size * center_cover_frac)))
    center_h = max(1, int(round(tile_size * center_cover_frac)))
    center_offset_x = (tile_size - center_w) // 2
    center_offset_y = (tile_size - center_h) // 2
    x0 = int(round(window["center_x0"] * downsample - center_offset_x))
    y0 = int(round(window["center_y0"] * downsample - center_offset_y))
    x0 = max(0, min(width - tile_size, x0))
    y0 = max(0, min(height - tile_size, y0))
    record = dict(window)
    record.update({"x0": x0, "y0": y0, "x1": int(x0 + tile_size), "y1": int(y0 + tile_size), "width": int(tile_size), "height": int(tile_size), "area": int(tile_size * tile_size)})
    cx0, cy0, cx1, cy1 = center_box(record, center_cover_frac)
    record.update({"center_x0": int(cx0), "center_y0": int(cy0), "center_x1": int(cx1), "center_y1": int(cy1)})
    return record


def center_coverage_for(windows: list[dict], shape: tuple[int, int]) -> np.ndarray:
    coverage = np.zeros(shape, dtype=np.uint16)
    for window in windows:
        coverage[window["center_y0"] : window["center_y1"], window["center_x0"] : window["center_x1"]] += 1
    return coverage


def make_windows(
    *,
    shape: tuple[int, int],
    tile_size: int,
    downsample: int,
    target: np.ndarray,
    invalid: np.ndarray,
    center_cover_frac: float,
    candidate_step_frac: float,
    min_inside_ratio: float,
    min_target_ratio: float,
    min_overlap_ratio: float,
    max_center_offset_frac: float,
    min_new_target_pixels: int,
    tie_break: str,
    tie_new_pixels_bin: int,
    candidate_offsets_per_axis: int,
) -> tuple[list[dict], dict, np.ndarray, np.ndarray]:
    target_small = downsample_mask(target, downsample)
    invalid_small = downsample_mask(invalid, downsample)
    tile_small = int(round(tile_size / downsample))
    if tile_small <= 2:
        raise ValueError("downsample is too large for the configured tile size")
    step_small = max(1, int(round(tile_small * candidate_step_frac)))
    max_center_offset_small = max(1, int(round(tile_size * max_center_offset_frac / downsample)))
    candidates, candidate_meta = make_candidate_pool(
        target_small=target_small,
        tile_small=tile_small,
        step_small=step_small,
        center_cover_frac=center_cover_frac,
        min_inside_ratio=min_inside_ratio,
        min_target_ratio=min_target_ratio,
        candidate_offsets_per_axis=candidate_offsets_per_axis,
    )
    if not candidates:
        raise RuntimeError("no DFS candidates were generated")
    selected_small, selection_meta, remaining_small = select_dfs_windows(
        target_small=target_small,
        candidates=candidates,
        tile_small=tile_small,
        center_cover_frac=center_cover_frac,
        min_overlap_ratio=min_overlap_ratio,
        max_center_offset_small=max_center_offset_small,
        min_new_pixels=max(1, int(round(min_new_target_pixels / max(1, downsample * downsample)))),
        tie_break=tie_break,
        tie_new_pixels_bin=tie_new_pixels_bin,
    )
    windows = []
    for item in selected_small:
        projected = project_window_to_highres(item, downsample, shape, tile_size, center_cover_frac)
        stats = window_stats(x0=projected["x0"], y0=projected["y0"], tile_size=tile_size, shape=shape, invalid=invalid, inside=target)
        projected.update(stats)
        projected["window_index"] = int(len(windows))
        projected["center_target_pixels"] = int(target[projected["center_y0"] : projected["center_y1"], projected["center_x0"] : projected["center_x1"]].sum())
        projected["center_invalid_pixels"] = int(invalid[projected["center_y0"] : projected["center_y1"], projected["center_x0"] : projected["center_x1"]].sum())
        windows.append(projected)

    center_coverage = center_coverage_for(windows, shape)
    full_coverage = coverage_for(windows, shape)
    missing_target = target & (center_coverage == 0)
    missing_target_outside_full_windows = missing_target & (full_coverage == 0)
    meta = {
        **candidate_meta,
        **selection_meta,
        "downsample": int(downsample),
        "target_small_hw": [int(target_small.shape[0]), int(target_small.shape[1])],
        "target_pixels_small": int(target_small.sum()),
        "invalid_pixels_small": int(invalid_small.sum()),
        "tile_small": int(tile_small),
        "step_small": int(step_small),
        "candidate_offsets_per_axis": int(max(1, candidate_offsets_per_axis)),
        "center_cover_frac": float(center_cover_frac),
        "center_tile_small": int(round(tile_small * center_cover_frac)),
        "max_center_offset_small": int(max_center_offset_small),
        "tie_break": str(tie_break),
        "tie_new_pixels_bin": int(max(1, tie_new_pixels_bin)),
        "missing_target_pixels_after_projection": int(missing_target.sum()),
        "missing_target_pixels_outside_full_windows_after_projection": int(missing_target_outside_full_windows.sum()),
    }
    return windows, meta, center_coverage, target_small


def windows_do_not_overlap(windows: list[dict]) -> bool:
    for i, left in enumerate(windows):
        for right in windows[i + 1 :]:
            if intersection_area(left, right) > 0:
                return False
    return True


def choose_parallel_batch(candidates: list[dict], remaining_invalid: np.ndarray) -> list[dict]:
    # Greedy maximal independent set. The native plan has too many windows for
    # brute-force subset enumeration.
    ranked = sorted(
        candidates,
        key=lambda w: (
            -int(remaining_invalid[w["y0"] : w["y1"], w["x0"] : w["x1"]].sum()),
            -w["inside_ratio"],
            w["window_index"],
        ),
    )
    chosen: list[dict] = []
    for cand in ranked:
        if all(intersection_area(cand, prev) == 0 for prev in chosen):
            chosen.append(cand)
    return sorted(chosen, key=lambda w: w["window_index"])


def plan_parallel_batches(windows: list[dict], invalid: np.ndarray) -> tuple[list[dict], np.ndarray]:
    remaining = invalid.copy()
    batches = []
    batch_index = 0
    while int(remaining.sum()) > 0:
        candidates = []
        for window in windows:
            covered = int(remaining[window["y0"] : window["y1"], window["x0"] : window["x1"]].sum())
            if covered > 0:
                cand = dict(window)
                cand["remaining_pixels_before_batch"] = covered
                candidates.append(cand)
        if not candidates:
            break
        selected = choose_parallel_batch(candidates, remaining)
        if not selected:
            selected = [max(candidates, key=lambda w: w["remaining_pixels_before_batch"])]
        written = 0
        batch_windows = []
        for window in selected:
            y0, y1, x0, x1 = window["y0"], window["y1"], window["x0"], window["x1"]
            covered_now = int(remaining[y0:y1, x0:x1].sum())
            remaining[y0:y1, x0:x1] = False
            rec = dict(window)
            rec["batch_index"] = batch_index
            rec["covered_now"] = covered_now
            batch_windows.append(rec)
            written += covered_now
        batches.append(
            {
                "batch_index": batch_index,
                "parallel_window_count": len(batch_windows),
                "covered_invalid_pixels": int(written),
                "remaining_invalid_pixels_after": int(remaining.sum()),
                "windows": batch_windows,
            }
        )
        batch_index += 1
    return batches, remaining


def preview_arrays(rgb: np.ndarray, invalid: np.ndarray, inside: np.ndarray, max_side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    height, width = invalid.shape
    scale = min(float(max_side) / max(height, width), 1.0)
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    rgb_p = np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BOX)).copy()
    invalid_p = np.asarray(Image.fromarray(invalid.astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST)) > 127
    inside_p = np.asarray(Image.fromarray(inside.astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST)) > 127
    return rgb_p, invalid_p, inside_p, scale


def scale_window(window: dict, scale: float) -> tuple[int, int, int, int]:
    return (
        int(round(window["x0"] * scale)),
        int(round(window["y0"] * scale)),
        int(round(window["x1"] * scale)),
        int(round(window["y1"] * scale)),
    )


def draw_plan_overlay(rgb: np.ndarray, invalid: np.ndarray, inside: np.ndarray, windows: list[dict], scale: float, out_path: Path) -> None:
    out = rgb.astype(np.float32).copy()
    out[~inside] = out[~inside] * 0.45 + np.array([45, 80, 110], dtype=np.float32) * 0.55
    out[invalid] = out[invalid] * 0.50 + np.array([255, 64, 64], dtype=np.float32) * 0.50
    image = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for window in windows:
        x0, y0, x1, y1 = scale_window(window, scale)
        color = (255, 232, 0) if window["inside_ratio"] >= 0.4 else (255, 120, 0)
        draw.rectangle([x0, y0, max(x0, x1 - 1), max(y0, y1 - 1)], outline=color, width=2)
        if window["window_index"] % 5 == 0 or window["inside_ratio"] < 0.4:
            draw.text((x0 + 3, y0 + 3), str(window["window_index"]), fill=color)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)


def draw_batch_overlay(rgb: np.ndarray, invalid: np.ndarray, inside: np.ndarray, batches: list[dict], scale: float, out_path: Path) -> None:
    palette = [(255, 232, 0), (0, 224, 255), (255, 96, 255), (80, 255, 120), (255, 160, 64), (120, 150, 255)]
    out = rgb.astype(np.float32).copy()
    out[~inside] = out[~inside] * 0.45 + np.array([45, 80, 110], dtype=np.float32) * 0.55
    out[invalid] = out[invalid] * 0.50 + np.array([255, 64, 64], dtype=np.float32) * 0.50
    image = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for batch in batches:
        color = palette[batch["batch_index"] % len(palette)]
        for window in batch["windows"]:
            x0, y0, x1, y1 = scale_window(window, scale)
            draw.rectangle([x0, y0, max(x0, x1 - 1), max(y0, y1 - 1)], outline=color, width=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)


def draw_coverage_overlay(rgb: np.ndarray, invalid: np.ndarray, coverage: np.ndarray, out_path: Path) -> None:
    max_count = max(1, int(coverage.max()))
    cov_img = (np.clip(coverage.astype(np.float32) / max_count * 255, 0, 255)).astype(np.uint8)
    heat = np.zeros((*coverage.shape, 3), dtype=np.float32)
    heat[..., 0] = cov_img
    heat[..., 1] = 180 - cov_img * 0.4
    heat[..., 2] = 35
    out = rgb.astype(np.float32).copy()
    mask = coverage > 0
    out[mask] = out[mask] * 0.55 + heat[mask] * 0.45
    out[invalid] = out[invalid] * 0.55 + np.array([255, 64, 64], dtype=np.float32) * 0.45
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(out_path)


def draw_contact_sheet(
    rgb: np.ndarray,
    invalid: np.ndarray,
    inside: np.ndarray,
    windows: list[dict],
    out_path: Path,
    thumb: int = 220,
    columns: int = 5,
) -> None:
    tiles = []
    header = 42
    for window in windows:
        y0, y1, x0, x1 = window["y0"], window["y1"], window["x0"], window["x1"]
        crop = rgb[y0:y1, x0:x1].astype(np.float32).copy()
        inv = invalid[y0:y1, x0:x1]
        ins = inside[y0:y1, x0:x1]
        crop[~ins] = crop[~ins] * 0.45 + np.array([45, 80, 110], dtype=np.float32) * 0.55
        crop[inv] = crop[inv] * 0.50 + np.array([255, 64, 64], dtype=np.float32) * 0.50
        image = Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8))
        image.thumbnail((thumb, thumb), Image.Resampling.BOX)
        tile = Image.new("RGB", (thumb, thumb + header), "white")
        draw = ImageDraw.Draw(tile)
        draw.text((6, 6), f"W{window['window_index']} in {window['inside_ratio']:.0%}", fill=(0, 0, 0))
        draw.text((6, 22), f"inv {window['invalid_pixels']}", fill=(0, 0, 0))
        tile.paste(image, ((thumb - image.width) // 2, header + (thumb - image.height) // 2))
        tiles.append(tile)
    rows = max(1, math.ceil(len(tiles) / columns))
    sheet = Image.new("RGB", (columns * thumb, rows * (thumb + header)), "white")
    for idx, tile in enumerate(tiles):
        sheet.paste(tile, ((idx % columns) * thumb, (idx // columns) * (thumb + header)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main() -> int:
    args = parse_args()
    city = str(args.city).strip()
    image_path = Path(args.image).resolve() if args.image else default_image(city).resolve()
    invalid_path = Path(args.invalid_mask).resolve() if args.invalid_mask else default_invalid_mask(city).resolve()
    inside_path = Path(args.inside_mask).resolve() if args.inside_mask else default_inside_mask(city).resolve()
    outdir = ensure_dir(Path(args.outdir).resolve() if args.outdir else default_outdir(city).resolve())

    rgb = load_rgb(image_path)
    invalid = load_mask(invalid_path)
    inside = load_mask(inside_path)
    if rgb.shape[:2] != invalid.shape or inside.shape != invalid.shape:
        raise ValueError(f"shape mismatch: rgb={rgb.shape[:2]} invalid={invalid.shape} inside={inside.shape}")
    if np.any(invalid & ~inside):
        raise ValueError("remaining invalid contains pixels outside inside-boundary mask")

    target = inside
    windows, plan_meta, center_coverage, target_small = make_windows(
        shape=invalid.shape,
        tile_size=int(args.tile_size),
        downsample=int(args.downsample),
        target=target,
        invalid=invalid,
        center_cover_frac=float(args.center_cover_frac),
        candidate_step_frac=float(args.candidate_step_frac),
        candidate_offsets_per_axis=int(args.candidate_offsets_per_axis),
        min_inside_ratio=float(args.min_inside_ratio),
        min_target_ratio=float(args.min_target_ratio),
        min_overlap_ratio=float(args.min_overlap_ratio),
        max_center_offset_frac=float(args.max_center_offset_frac),
        min_new_target_pixels=int(args.min_new_target_pixels),
        tie_break=str(args.tie_break),
        tie_new_pixels_bin=int(args.tie_new_pixels_bin),
    )
    coverage = coverage_for(windows, invalid.shape)
    missing_target = target & (center_coverage == 0)
    missing_target_outside_windows = missing_target & (coverage == 0)
    if np.any(missing_target_outside_windows):
        raise RuntimeError(
            f"planned windows miss {int(missing_target_outside_windows.sum())} target pixels outside full-window coverage"
        )
    missing_invalid = invalid & (coverage == 0)
    if np.any(missing_invalid):
        raise RuntimeError(f"planned windows miss {int(missing_invalid.sum())} invalid pixels")

    batches, remaining_after_batches = plan_parallel_batches(windows, invalid)
    low_context = [w for w in windows if w["inside_ratio"] < float(args.min_inside_ratio)]

    review_dir = ensure_dir(outdir / "review")
    table_dir = ensure_dir(outdir / "tables")
    mask_dir = ensure_dir(outdir / "mask")
    rgb_p, invalid_p, inside_p, scale = preview_arrays(rgb, invalid, inside, int(args.preview_max_side))
    coverage_p = np.asarray(Image.fromarray(np.clip(center_coverage / max(1, int(center_coverage.max())) * 255, 0, 255).astype(np.uint8)).resize(
        (rgb_p.shape[1], rgb_p.shape[0]), Image.Resampling.NEAREST
    ))

    plan_overlay = review_dir / "window_plan_overlay_max2400.png"
    batch_overlay = review_dir / "parallel_batch_plan_overlay_max2400.png"
    coverage_overlay = review_dir / "window_coverage_overlay_max2400.png"
    contact_sheet = review_dir / "window_contact_sheet.png"
    draw_plan_overlay(rgb_p, invalid_p, inside_p, windows, scale, plan_overlay)
    draw_batch_overlay(rgb_p, invalid_p, inside_p, batches, scale, batch_overlay)
    draw_coverage_overlay(rgb_p, invalid_p, coverage_p, coverage_overlay)
    draw_contact_sheet(rgb, invalid, inside, windows, contact_sheet)

    save_mask(invalid, mask_dir / "remaining_invalid_mask.png")
    save_mask(target, mask_dir / "dfs_target_inside_boundary_mask.png")
    save_mask(inside, mask_dir / "inside_boundary_mask.png")
    Image.fromarray(np.clip(center_coverage / max(1, int(center_coverage.max())) * 255, 0, 255).astype(np.uint8), mode="L").save(
        mask_dir / "center_window_coverage_count_scaled.png"
    )
    save_csv(table_dir / "windows.csv", windows)
    save_json(table_dir / "windows.json", windows)

    ys, xs = np.where(target)
    invalid_ys, invalid_xs = np.where(invalid)
    overlaps = []
    for i, left in enumerate(windows):
        for right in windows[i + 1 :]:
            area = intersection_area(left, right)
            if area > 0:
                overlaps.append(area)

    summary = {
        "script": str(Path(__file__).resolve()),
        "inputs": {
            "image": str(image_path),
            "invalid_mask": str(invalid_path),
            "inside_boundary_mask": str(inside_path),
        },
        "settings": {
            "tile_size": int(args.tile_size),
            "downsample": int(args.downsample),
            "candidate_step_frac": float(args.candidate_step_frac),
            "candidate_offsets_per_axis": int(max(1, args.candidate_offsets_per_axis)),
            "center_cover_frac": float(args.center_cover_frac),
            "min_inside_ratio": float(args.min_inside_ratio),
            "min_target_ratio": float(args.min_target_ratio),
            "min_new_target_pixels": int(args.min_new_target_pixels),
            "min_overlap_ratio": float(args.min_overlap_ratio),
            "min_overlap_pixels": int(round(args.tile_size * args.min_overlap_ratio)),
            "max_center_offset_frac": float(args.max_center_offset_frac),
            "tie_break": str(args.tie_break),
            "tie_new_pixels_bin": int(max(1, args.tie_new_pixels_bin)),
            "scale": "native/original block pixel scale",
            "planning_method": "downsampled DFS over all non-outside-boundary target pixels; only the center half of each selected window marks target pixels covered; candidate grids can use multiple phase offsets while preserving the configured step; selected boxes are projected back to native padded coordinates; tie-break is configurable after equal or binned-equal center-half new coverage",
        },
        "counts": {
            "image_hw": [int(invalid.shape[0]), int(invalid.shape[1])],
            "target_inside_boundary_pixels": int(target.sum()),
            "target_inside_boundary_bbox_yx": [int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1],
            "remaining_invalid_pixels": int(invalid.sum()),
            "remaining_invalid_bbox_yx": [int(invalid_ys.min()), int(invalid_ys.max()) + 1, int(invalid_xs.min()), int(invalid_xs.max()) + 1],
            "inside_boundary_pixels": int(inside.sum()),
            "window_count": int(len(windows)),
            "parallel_batch_count": int(len(batches)),
            "covered_invalid_pixels": int((invalid & (coverage > 0)).sum()),
            "missing_invalid_pixels": int(missing_invalid.sum()),
            "center_covered_target_pixels": int((target & (center_coverage > 0)).sum()),
            "missing_target_pixels": int(missing_target.sum()),
            "remaining_invalid_pixels_after_planned_batches": int(remaining_after_batches.sum()),
            "candidate_count": int(plan_meta["candidate_count"]),
            "candidate_grid_rows": int(plan_meta["candidate_grid_rows"]),
            "candidate_grid_cols": int(plan_meta["candidate_grid_cols"]),
            "branch_count": int(plan_meta["branch_count"]),
            "downsampled_target_pixels": int(plan_meta["target_pixels_small"]),
            "downsampled_remaining_target_pixels_after": int(plan_meta["remaining_target_pixels_small_after"]),
            "tile_small": int(plan_meta["tile_small"]),
            "step_small": int(plan_meta["step_small"]),
            "min_window_inside_ratio": float(min(w["inside_ratio"] for w in windows)),
            "mean_window_inside_ratio": float(np.mean([w["inside_ratio"] for w in windows])),
            "low_context_window_count": int(len(low_context)),
            "min_pairwise_overlap_pixels": int(min(overlaps) if overlaps else 0),
        },
        "dfs_layout": plan_meta,
        "windows": windows,
        "low_context_windows": low_context,
        "parallel_batches": batches,
        "outputs": {
            "remaining_invalid_mask": str((mask_dir / "remaining_invalid_mask.png").resolve()),
            "dfs_target_inside_boundary_mask": str((mask_dir / "dfs_target_inside_boundary_mask.png").resolve()),
            "inside_boundary_mask": str((mask_dir / "inside_boundary_mask.png").resolve()),
            "center_window_coverage_count_scaled": str((mask_dir / "center_window_coverage_count_scaled.png").resolve()),
            "window_plan_overlay": str(plan_overlay.resolve()),
            "parallel_batch_plan_overlay": str(batch_overlay.resolve()),
            "window_coverage_overlay": str(coverage_overlay.resolve()),
            "window_contact_sheet": str(contact_sheet.resolve()),
            "windows_csv": str((table_dir / "windows.csv").resolve()),
            "windows_json": str((table_dir / "windows.json").resolve()),
        },
    }
    save_json(outdir / "summary.json", summary)
    print(json.dumps({"counts": summary["counts"], "outputs": summary["outputs"]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
