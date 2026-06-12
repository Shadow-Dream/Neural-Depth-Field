#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path


WORKSPACE = Path("/file/share/data_jyz/uav/generation_workspace")
DEFAULT_LABELS = WORKSPACE / "outputs/birmingham/stage2/develop/batch9_all_closed_loop_input_v1/tables/window_tile_type_labels.json"
DEFAULT_OUTDIR = WORKSPACE / "outputs/birmingham/stage2/develop/typed_window_batch"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select a maximum-cardinality non-overlapping batch from already-labeled 1K windows by tile_type."
    )
    parser.add_argument("--labels-json", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--tile-type", choices=("land", "river", "sea", "estuary"), required=True)
    parser.add_argument("--exclude-summary", action="append", type=Path, default=[])
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--name", default=None, help="Optional basename for the selected_batch.json parent directory.")
    parser.add_argument("--max-count", type=int, default=0, help="Optional hard cap after non-overlap selection; 0 means no cap.")
    parser.add_argument("--outer-bfs-scale", type=int, default=16, help="Downsample factor for sea outer-layer BFS; 0 disables BFS.")
    parser.add_argument(
        "--candidate-window-indices-json",
        type=Path,
        default=None,
        help="Optional frozen candidate layer. If set, selection is restricted to these window indices and BFS is not recomputed.",
    )
    return parser.parse_args()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def overlaps(a: dict, b: dict) -> bool:
    return not (a["x1"] <= b["x0"] or b["x1"] <= a["x0"] or a["y1"] <= b["y0"] or b["y1"] <= a["y0"])


def select_max_nonoverlap(rows: list[dict]) -> list[dict]:
    # Exact search is fine for the small river/estuary residual sets we handled
    # before, but explodes for large sea/land pools. Fall back to a stable
    # greedy maximal non-overlap batch for larger sets so the selector remains
    # usable in the restored type-aware mainline.
    if len(rows) > 20:
        selected: list[dict] = []
        for row in sorted(rows, key=lambda item: int(item["window_index"])):
            if all(not overlaps(row, prev) for prev in selected):
                selected.append(row)
        return selected

    best: list[dict] = []
    n = len(rows)
    for mask in range(1 << n):
        subset = [rows[i] for i in range(n) if (mask >> i) & 1]
        ok = True
        for i in range(len(subset)):
            for j in range(i + 1, len(subset)):
                if overlaps(subset[i], subset[j]):
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        if len(subset) > len(best):
            best = subset
        elif len(subset) == len(best):
            cur = sorted(int(r["window_index"]) for r in subset)
            prev = sorted(int(r["window_index"]) for r in best)
            if cur < prev:
                best = subset
    return sorted(best, key=lambda r: int(r["window_index"]))


def selection_criterion_text(row_count: int) -> str:
    if row_count > 20:
        return "stable greedy maximal non-overlapping subset over full 1K boxes; no invalid-pixel threshold filtering"
    return "maximum-cardinality subset with pairwise non-overlapping full 1K boxes; no invalid-pixel threshold filtering"


def find_outer_windows_by_bfs(target_rows: list[dict], blocker_rows: list[dict], map_rows: list[dict], scale: int) -> tuple[set[int], dict]:
    if not target_rows:
        return set(), {"enabled": True, "scale": scale, "outer_window_indices": []}
    scale = max(1, int(scale))
    target_indices = {int(row["window_index"]) for row in target_rows}
    max_x = max(int(r["x1"]) for r in map_rows)
    max_y = max(int(r["y1"]) for r in map_rows)
    grid_w = int(math.ceil(max_x / scale)) + 2
    grid_h = int(math.ceil(max_y / scale)) + 2
    blocked = [[set() for _ in range(grid_w)] for _ in range(grid_h)]
    for row in blocker_rows:
        idx = int(row["window_index"])
        gx0 = max(1, int(int(row["x0"]) // scale) + 1)
        gy0 = max(1, int(int(row["y0"]) // scale) + 1)
        gx1 = min(grid_w - 1, int(math.ceil(int(row["x1"]) / scale)) + 1)
        gy1 = min(grid_h - 1, int(math.ceil(int(row["y1"]) / scale)) + 1)
        for gy in range(gy0, gy1):
            for gx in range(gx0, gx1):
                blocked[gy][gx].add(idx)

    visited = [[False] * grid_w for _ in range(grid_h)]
    q: deque[tuple[int, int]] = deque()
    for x in range(grid_w):
        for y in (0, grid_h - 1):
            if not visited[y][x] and not blocked[y][x]:
                visited[y][x] = True
                q.append((x, y))
    for y in range(grid_h):
        for x in (0, grid_w - 1):
            if not visited[y][x] and not blocked[y][x]:
                visited[y][x] = True
                q.append((x, y))

    outer: set[int] = set()
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1))
    while q:
        x, y = q.popleft()
        for dx, dy in dirs:
            nx, ny = x + dx, y + dy
            if nx < 0 or ny < 0 or nx >= grid_w or ny >= grid_h:
                continue
            if blocked[ny][nx]:
                outer.update(blocked[ny][nx] & target_indices)
                continue
            if not visited[ny][nx]:
                visited[ny][nx] = True
                q.append((nx, ny))

    if not outer:
        # Degenerate case: if blocking covers the padded border due a bad scale,
        # keep progress deterministic instead of returning an empty batch.
        outer = set(target_indices)
    return outer, {
        "enabled": True,
        "scale": scale,
        "grid_width": grid_w,
        "grid_height": grid_h,
        "target_window_indices": sorted(target_indices),
        "target_window_count": len(target_indices),
        "blocker_window_indices": sorted(int(row["window_index"]) for row in blocker_rows),
        "blocker_window_count": len(blocker_rows),
        "blocker_policy": "target tile_type windows plus estuary windows; estuary blocks inlet passages so outside BFS cannot leak into interior land/river corridors",
        "outer_window_indices": sorted(outer),
        "outer_window_count": len(outer),
    }


def completed_window_indices(paths: list[Path]) -> set[int]:
    completed: set[int] = set()
    for path in paths:
        if not path.exists():
            continue
        data = load_json(path)
        for item in data.get("applied_windows", []):
            completed.add(int(item["window_index"]))
    return completed


def load_candidate_window_indices(path: Path) -> set[int]:
    data = load_json(path)
    if isinstance(data, list):
        return {int(item) for item in data}
    for key in ("window_indices", "active_layer_indices", "candidate_window_indices", "outer_window_indices"):
        if key in data:
            return {int(item) for item in data[key]}
    raise SystemExit(f"candidate window json does not contain a supported index list: {path}")


def main() -> int:
    args = parse_args()
    labels_data = load_json(args.labels_json)
    all_labels = labels_data["labels"] if isinstance(labels_data, dict) and "labels" in labels_data else labels_data
    labels = [row for row in all_labels if str(row.get("tile_type", "")).lower() == args.tile_type]

    completed = completed_window_indices(list(args.exclude_summary))
    # Historical summaries only prove that the exact window_index was already
    # applied. Overlap is a within-batch scheduling constraint, not a reason to
    # skip a future batch window.
    remaining = [row for row in labels if int(row["window_index"]) not in completed]
    outer_info = {"enabled": False}
    candidate_pool = remaining
    if args.candidate_window_indices_json is not None:
        frozen_indices = load_candidate_window_indices(args.candidate_window_indices_json)
        candidate_pool = [row for row in remaining if int(row["window_index"]) in frozen_indices]
        outer_info = {
            "enabled": False,
            "frozen_layer": True,
            "source": str(args.candidate_window_indices_json.resolve()),
            "frozen_layer_window_indices": sorted(frozen_indices),
            "frozen_layer_window_count": len(frozen_indices),
            "candidate_window_indices_after_excluding_completed": [int(row["window_index"]) for row in candidate_pool],
            "candidate_window_count_after_excluding_completed": len(candidate_pool),
            "policy": "BFS was computed only when the layer was created; this batch is restricted to the frozen layer until that layer is fully successful.",
        }
    elif args.tile_type == "sea" and int(args.outer_bfs_scale) > 0:
        estuary_blockers = [row for row in all_labels if str(row.get("tile_type", "")).lower() == "estuary"]
        blocker_rows = remaining + estuary_blockers
        outer_indices, outer_info = find_outer_windows_by_bfs(remaining, blocker_rows, all_labels, int(args.outer_bfs_scale))
        candidate_pool = [row for row in remaining if int(row["window_index"]) in outer_indices]

    selected = select_max_nonoverlap(candidate_pool)
    if int(args.max_count) > 0:
        selected = selected[: int(args.max_count)]
    selected_indices = {int(r["window_index"]) for r in selected}
    deferred = [int(row["window_index"]) for row in remaining if int(row["window_index"]) not in selected_indices]
    deferred_outer = [int(row["window_index"]) for row in candidate_pool if int(row["window_index"]) not in selected_indices]

    name = args.name or f"{args.tile_type}_window_batch_v1"
    out = args.outdir / name / "tables" / "selected_batch.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_labels": str(args.labels_json.resolve()),
        "tile_type": args.tile_type,
        "excluded_successful_windows": sorted(completed),
        "deferred_not_selected_windows": sorted(deferred),
        "deferred_current_batch_overlap_windows": sorted(deferred),
        "deferred_outer_layer_overlap_windows": sorted(deferred_outer),
        "remaining_candidate_window_indices": [int(r["window_index"]) for r in remaining],
        "candidate_pool_window_indices": [int(r["window_index"]) for r in candidate_pool],
        "selected_batch_window_indices": [int(r["window_index"]) for r in selected],
        "selected_batch_size": len(selected),
        "criterion": (
            "frozen outer layer, then " + selection_criterion_text(len(candidate_pool))
            if outer_info.get("frozen_layer")
            else "outer-layer BFS from outside map, then " + selection_criterion_text(len(candidate_pool))
            if outer_info.get("enabled")
            else selection_criterion_text(len(remaining))
        ),
        "outer_layer_bfs": outer_info,
        "max_count_applied": int(args.max_count),
        "windows": [
            {
                "batch_order": order,
                "window_index": int(row["window_index"]),
                "x0": int(row["x0"]),
                "y0": int(row["y0"]),
                "x1": int(row["x1"]),
                "y1": int(row["y1"]),
                "center_x0": int(row["x0"] + row["center_xyxy_local"][0]),
                "center_y0": int(row["y0"] + row["center_xyxy_local"][1]),
                "center_x1": int(row["x0"] + row["center_xyxy_local"][2]),
                "center_y1": int(row["y0"] + row["center_xyxy_local"][3]),
                "center_river_pixels": int(row.get("center_river_pixels", 0)),
                "is_estuary": bool(row.get("tile_type") == "estuary"),
            }
            for order, row in enumerate(selected)
        ],
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected_batch": str(out.resolve()), "tile_type": args.tile_type, "selected_count": len(selected)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
