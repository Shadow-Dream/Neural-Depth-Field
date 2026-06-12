#!/usr/bin/env python3
from __future__ import annotations

import argparse
import colorsys
import csv
import json
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


Image.MAX_IMAGE_PIXELS = None

ROOT = Path("/file/share/data_jyz/uav")
WORKSPACE = ROOT / "generation_workspace"
STAGE1 = WORKSPACE / "outputs/birmingham/stage1/03_water_height_aligned_manual_river_v1"
STAGE2 = WORKSPACE / "outputs/birmingham/stage2"
RGB_PATH = STAGE1 / "rgb/stage1_rgb_canvas.png"
SEA_PATH = STAGE1 / "mask/boundary_outside_mask.png"
RIVER_PATH = STAGE1 / "mask/river_mask_hole_filled.png"
WINDOWS_PATH = STAGE2 / "02_nb2_rgb_1k_dfs_window_plan_v1/tables/windows.json"
DEFAULT_OUTDIR = STAGE2 / "04_estuary_bfs_clusters_v1"

TILE_SIZE = 1024
CENTER_EXPAND_PX = 8
CHECK_PAD_PX = 128
CONTACT_RADIUS_PX = 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze river-center Stage 2 windows, build estuary adjacency clusters, and visualize BFS roots/paths."
    )
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--overview-width", type=int, default=2600)
    parser.add_argument(
        "--estuary-contact-threshold",
        type=int,
        default=1,
        help="Minimum estuary contact score to classify a river-center tile as estuary.",
    )
    parser.add_argument(
        "--require-contact",
        action="store_true",
        help="If set, require estuary_contact_score >= threshold in addition to shared sea/river check-region presence.",
    )
    return parser.parse_args()


def load_windows(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return list(data.get("windows", data.get("items", [])))
    return list(data)


def write_csv(path: Path, rows: list[dict]) -> None:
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


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def local_center_xyxy(window: dict) -> tuple[int, int, int, int]:
    x0 = int(window["x0"])
    y0 = int(window["y0"])
    cx0 = int(window.get("center_x0", x0 + TILE_SIZE // 4)) - x0
    cy0 = int(window.get("center_y0", y0 + TILE_SIZE // 4)) - y0
    cx1 = int(window.get("center_x1", x0 + TILE_SIZE * 3 // 4)) - x0
    cy1 = int(window.get("center_y1", y0 + TILE_SIZE * 3 // 4)) - y0
    return max(0, cx0), max(0, cy0), min(TILE_SIZE, cx1), min(TILE_SIZE, cy1)


def expand_xyxy(
    xyxy: tuple[int, int, int, int],
    pad: int,
    *,
    width: int = TILE_SIZE,
    height: int = TILE_SIZE,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = xyxy
    return max(0, x0 - pad), max(0, y0 - pad), min(width, x1 + pad), min(height, y1 + pad)


def infer_grid_step(values: list[int]) -> int:
    uniq = sorted(set(values))
    diffs = [b - a for a, b in zip(uniq, uniq[1:]) if b > a]
    if not diffs:
        raise RuntimeError("cannot infer window lattice step from a single coordinate")
    step = diffs[0]
    for diff in diffs[1:]:
        step = int(np.gcd(step, diff))
    if step <= 0:
        raise RuntimeError(f"invalid inferred lattice step {step}")
    return step


def dilate_square_local(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    height, width = mask.shape
    integral = np.pad(mask.astype(np.uint32), ((1, 0), (1, 0)), mode="constant")
    integral = integral.cumsum(axis=0, dtype=np.uint32).cumsum(axis=1, dtype=np.uint32)
    y = np.arange(height)
    x = np.arange(width)
    y0 = np.maximum(y - radius, 0)
    y1 = np.minimum(y + radius + 1, height)
    x0 = np.maximum(x - radius, 0)
    x1 = np.minimum(x + radius + 1, width)
    sums = (
        integral[y1[:, None], x1[None, :]]
        - integral[y0[:, None], x1[None, :]]
        - integral[y1[:, None], x0[None, :]]
        + integral[y0[:, None], x0[None, :]]
    )
    return sums > 0


def center_of(record: dict) -> tuple[float, float]:
    return ((record["x0"] + record["x1"]) * 0.5, (record["y0"] + record["y1"]) * 0.5)


def bfs(start: int, adjacency: dict[int, list[int]], allowed: set[int]) -> tuple[dict[int, int], dict[int, int | None], list[int]]:
    queue: deque[int] = deque([start])
    dist: dict[int, int] = {start: 0}
    parent: dict[int, int | None] = {start: None}
    order: list[int] = [start]
    while queue:
        node = queue.popleft()
        for nbr in adjacency.get(node, []):
            if nbr not in allowed or nbr in dist:
                continue
            dist[nbr] = dist[node] + 1
            parent[nbr] = node
            order.append(nbr)
            queue.append(nbr)
    return dist, parent, order


def gradient_color(frac: float, hue: float) -> tuple[int, int, int]:
    frac = min(max(frac, 0.0), 1.0)
    sat = 0.85 - 0.20 * frac
    val = 0.95 - 0.10 * frac
    r, g, b = colorsys.hsv_to_rgb(hue % 1.0, sat, val)
    return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))


def build_records(
    windows: list[dict],
    sea_mask: np.ndarray,
    river_mask: np.ndarray,
    *,
    estuary_contact_threshold: int,
    require_contact: bool,
) -> list[dict]:
    records: list[dict] = []
    for window in windows:
        x0, y0, x1, y1 = map(int, (window["x0"], window["y0"], window["x1"], window["y1"]))
        if x1 - x0 != TILE_SIZE or y1 - y0 != TILE_SIZE:
            continue
        center_xyxy = local_center_xyxy(window)
        cx0, cy0, cx1, cy1 = center_xyxy
        sea_local = sea_mask[y0:y1, x0:x1]
        river_local = river_mask[y0:y1, x0:x1]
        center_river = river_local[cy0:cy1, cx0:cx1]
        center_river_pixels = int(center_river.sum())

        center_expanded = expand_xyxy(center_xyxy, CENTER_EXPAND_PX)
        check_xyxy = expand_xyxy(center_expanded, CHECK_PAD_PX)
        sx0, sy0, sx1, sy1 = check_xyxy
        sea_check = sea_local[sy0:sy1, sx0:sx1]
        river_check = river_local[sy0:sy1, sx0:sx1]
        sea_pixels_in_check_region = int(sea_check.sum())
        river_pixels_in_check_region = int(river_check.sum())
        coast_related = sea_pixels_in_check_region > 0
        river_related = river_pixels_in_check_region > 0

        estuary_contact_score = 0
        is_estuary = coast_related and river_related
        if coast_related and river_related:
            sea_dilated = dilate_square_local(sea_check, CONTACT_RADIUS_PX)
            river_dilated = dilate_square_local(river_check, CONTACT_RADIUS_PX)
            estuary_contact_score = int((sea_check & river_dilated).sum() + (river_check & sea_dilated).sum())
            if require_contact:
                is_estuary = estuary_contact_score >= estuary_contact_threshold

        records.append(
            {
                "window_index": int(window["window_index"]),
                "candidate_id": int(window.get("candidate_id", -1)),
                "branch_id": int(window.get("branch_id", -1)),
                "parent_window_index": None
                if window.get("parent_window_index") in (None, "")
                else int(window["parent_window_index"]),
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "center_x0": x0 + cx0,
                "center_y0": y0 + cy0,
                "center_x1": x0 + cx1,
                "center_y1": y0 + cy1,
                "center_xyxy_local": [cx0, cy0, cx1, cy1],
                "check_xyxy_local": [sx0, sy0, sx1, sy1],
                "center_river_pixels": center_river_pixels,
                "is_center_river_window": center_river_pixels > 0,
                "sea_pixels_in_check_region": sea_pixels_in_check_region,
                "river_pixels_in_check_region": river_pixels_in_check_region,
                "coast_related": coast_related,
                "river_related": river_related,
                "estuary_contact_score": estuary_contact_score,
                "is_estuary": is_estuary,
            }
        )
    records.sort(key=lambda row: row["window_index"])
    return records


def boxes_overlap_or_touch(
    ax0: int,
    ay0: int,
    ax1: int,
    ay1: int,
    bx0: int,
    by0: int,
    bx1: int,
    by1: int,
) -> bool:
    return not (
        ax1 < bx0
        or bx1 < ax0
        or ay1 < by0
        or by1 < ay0
    )


def center_boxes_overlap_or_touch(left: dict, right: dict) -> bool:
    return not (
        left["center_x1"] < right["center_x0"]
        or right["center_x1"] < left["center_x0"]
        or left["center_y1"] < right["center_y0"]
        or right["center_y1"] < left["center_y0"]
    )


def build_adjacency(records: list[dict]) -> tuple[dict[int, list[int]], list[dict]]:
    adjacency: dict[int, list[int]] = {}
    edges: list[dict] = []
    for row in records:
        adjacency[row["window_index"]] = []
    for idx, left in enumerate(records):
        for right in records[idx + 1 :]:
            if not center_boxes_overlap_or_touch(left, right):
                continue
            src = left["window_index"]
            dst = right["window_index"]
            adjacency[src].append(dst)
            adjacency[dst].append(src)
            edges.append(
                {
                    "src_window_index": src,
                    "dst_window_index": dst,
                    "src_x0": left["x0"],
                    "src_y0": left["y0"],
                    "dst_x0": right["x0"],
                    "dst_y0": right["y0"],
                    "src_xyxy": [left["x0"], left["y0"], left["x1"], left["y1"]],
                    "dst_xyxy": [right["x0"], right["y0"], right["x1"], right["y1"]],
                }
            )
    for window_index, neighbors in adjacency.items():
        adjacency[window_index] = sorted(neighbors)
    edges.sort(key=lambda row: (row["src_window_index"], row["dst_window_index"]))
    return adjacency, edges


def find_estuary_clusters(records: list[dict], adjacency: dict[int, list[int]]) -> list[list[int]]:
    estuary_nodes = {row["window_index"] for row in records if row["is_estuary"]}
    clusters: list[list[int]] = []
    seen: set[int] = set()
    for start in sorted(estuary_nodes):
        if start in seen:
            continue
        queue: deque[int] = deque([start])
        seen.add(start)
        cluster: list[int] = []
        while queue:
            node = queue.popleft()
            cluster.append(node)
            for nbr in adjacency.get(node, []):
                if nbr in estuary_nodes and nbr not in seen:
                    seen.add(nbr)
                    queue.append(nbr)
        clusters.append(sorted(cluster))
    clusters.sort(key=lambda nodes: (nodes[0], len(nodes)))
    return clusters


def connected_component(start: int, adjacency: dict[int, list[int]]) -> list[int]:
    queue: deque[int] = deque([start])
    seen = {start}
    nodes: list[int] = []
    while queue:
        node = queue.popleft()
        nodes.append(node)
        for nbr in adjacency.get(node, []):
            if nbr not in seen:
                seen.add(nbr)
                queue.append(nbr)
    return sorted(nodes)


def choose_cluster_root(
    cluster_nodes: list[int],
    adjacency: dict[int, list[int]],
    estuary_nodes_all: set[int],
) -> dict:
    component_nodes = connected_component(cluster_nodes[0], adjacency)
    allowed = set(component_nodes)
    component_estuary_nodes = {node for node in component_nodes if node in estuary_nodes_all}
    best_root = cluster_nodes[0]
    best_depth = -1
    best_dist: dict[int, int] = {}
    best_parent: dict[int, int | None] = {}
    best_order: list[int] = []
    for root in cluster_nodes:
        dist, parent, order = bfs(root, adjacency, allowed)
        depth = max(dist.values()) if dist else 0
        if depth > best_depth or (depth == best_depth and root < best_root):
            best_root = root
            best_depth = depth
            best_dist = dist
            best_parent = parent
            best_order = order
    deepest_candidates = [node for node, depth in best_dist.items() if depth == best_depth]
    preferred_deepest = [node for node in deepest_candidates if node in component_estuary_nodes]
    deepest = min(preferred_deepest or deepest_candidates)
    path: list[int] = []
    cursor: int | None = deepest
    while cursor is not None:
        path.append(cursor)
        cursor = best_parent[cursor]
    path.reverse()
    return {
        "root_window_index": best_root,
        "max_depth": best_depth,
        "deepest_window_index": deepest,
        "bfs_order": best_order,
        "distances": best_dist,
        "parents": best_parent,
        "deepest_path": path,
        "component_window_indices": component_nodes,
    }


def draw_overview(
    rgb_path: Path,
    records_by_window: dict[int, dict],
    clusters: list[dict],
    out_path: Path,
    *,
    overview_width: int,
) -> None:
    rgb = Image.open(rgb_path).convert("RGB")
    width = min(int(overview_width), rgb.width)
    scale = width / rgb.width
    overview = rgb.resize((width, round(rgb.height * scale)), Image.Resampling.LANCZOS).convert("RGBA")
    draw = ImageDraw.Draw(overview, "RGBA")
    label_font = font(18 if width < 2200 else 24)

    base_outline = (255, 255, 255, 92)
    for row in records_by_window.values():
        box = [round(row[key] * scale) for key in ("x0", "y0", "x1", "y1")]
        draw.rectangle(box, outline=base_outline, width=1)

    for cluster_idx, cluster in enumerate(clusters):
        nodes = cluster["bfs"]["component_window_indices"]
        estuary_nodes = set(cluster["cluster_window_indices"])
        dist = {int(k): int(v) for k, v in cluster["bfs"]["distances"].items()}
        parents = {int(k): (None if v is None else int(v)) for k, v in cluster["bfs"]["parents"].items()}
        path_nodes = set(int(node) for node in cluster["bfs"]["deepest_path"])
        max_depth = max(dist.values()) if dist else 0
        hue = (0.12 + 0.23 * cluster_idx) % 1.0

        for node in nodes:
            parent = parents.get(node)
            if parent is None:
                continue
            x0, y0 = center_of(records_by_window[parent])
            x1, y1 = center_of(records_by_window[node])
            color = gradient_color(0.0 if max_depth == 0 else dist[node] / max_depth, hue)
            alpha = 160 if node in path_nodes and parent in path_nodes else 90
            width_px = 5 if node in path_nodes and parent in path_nodes else 2
            draw.line(
                [(round(x0 * scale), round(y0 * scale)), (round(x1 * scale), round(y1 * scale))],
                fill=(*color, alpha),
                width=width_px,
            )

        for node in nodes:
            row = records_by_window[node]
            frac = 0.0 if max_depth == 0 else dist[node] / max_depth
            color = gradient_color(frac, hue)
            box = [round(row[key] * scale) for key in ("x0", "y0", "x1", "y1")]
            width_px = 7 if node in path_nodes else (5 if node in estuary_nodes else 2)
            alpha = 255 if node in path_nodes else (215 if node in estuary_nodes else 120)
            draw.rectangle(box, outline=(*color, alpha), width=width_px)

        root = cluster["bfs"]["root_window_index"]
        deepest = cluster["bfs"]["deepest_window_index"]
        root_row = records_by_window[root]
        deepest_row = records_by_window[deepest]
        root_box = [round(root_row[key] * scale) for key in ("x0", "y0", "x1", "y1")]
        deepest_box = [round(deepest_row[key] * scale) for key in ("x0", "y0", "x1", "y1")]
        draw.rectangle(root_box, outline=(255, 235, 0, 255), width=8)
        draw.rectangle(deepest_box, outline=(255, 80, 80, 255), width=8)
        draw.text((root_box[0] + 8, root_box[1] + 8), f"C{cluster_idx} S", fill=(255, 235, 0, 255), font=label_font)
        draw.text(
            (deepest_box[0] + 8, deepest_box[1] + 34),
            f"C{cluster_idx} D{cluster['bfs']['max_depth']}",
            fill=(255, 120, 120, 255),
            font=label_font,
        )

    overview.convert("RGB").save(out_path)


def draw_center_river_overview(
    rgb_path: Path,
    center_river_rows: list[dict],
    out_path: Path,
    *,
    overview_width: int,
) -> None:
    rgb = Image.open(rgb_path).convert("RGB")
    width = min(int(overview_width), rgb.width)
    scale = width / rgb.width
    overview = rgb.resize((width, round(rgb.height * scale)), Image.Resampling.LANCZOS).convert("RGBA")
    draw = ImageDraw.Draw(overview, "RGBA")
    label_font = font(18 if width < 2200 else 22)

    center_river_rows = sorted(center_river_rows, key=lambda row: (row["y0"], row["x0"], row["window_index"]))
    for order, row in enumerate(center_river_rows):
        hue = (0.58 + 0.33 * (order / max(len(center_river_rows), 1))) % 1.0
        win_color = gradient_color(order / max(len(center_river_rows) - 1, 1), hue)
        cx0 = round(row["center_x0"] * scale)
        cy0 = round(row["center_y0"] * scale)
        cx1 = round(row["center_x1"] * scale)
        cy1 = round(row["center_y1"] * scale)
        wx0 = round(row["x0"] * scale)
        wy0 = round(row["y0"] * scale)
        wx1 = round(row["x1"] * scale)
        wy1 = round(row["y1"] * scale)

        # Window box: translucent larger context box.
        draw.rectangle([wx0, wy0, wx1, wy1], outline=(*win_color, 205), width=4)
        draw.rectangle([wx0, wy0, wx1, wy1], fill=(*win_color, 18))

        # Center box: strong highlight for the actual overlap test region.
        draw.rectangle([cx0, cy0, cx1, cy1], outline=(255, 240, 0, 255), width=6)
        draw.rectangle([cx0, cy0, cx1, cy1], fill=(255, 240, 0, 28))

        label = f"W{row['window_index']}"
        draw.text((wx0 + 6, wy0 + 6), label, fill=(255, 255, 255, 255), font=label_font)
        draw.text((wx0 + 6, wy0 + 30), f"R{row['center_river_pixels']}", fill=(255, 240, 0, 255), font=label_font)

    overview.convert("RGB").save(out_path)


def main() -> None:
    args = parse_args()
    outdir = args.outdir.resolve()
    tables_dir = outdir / "tables"
    review_dir = outdir / "review"
    tables_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(parents=True, exist_ok=True)
    for stale in (
        tables_dir / "river_center_adjacency_edges.csv",
        tables_dir / "river_center_windows.csv",
        tables_dir / "river_center_windows.json",
    ):
        if stale.exists():
            stale.unlink()

    windows = load_windows(WINDOWS_PATH)
    sea_mask = load_mask(SEA_PATH)
    river_mask = load_mask(RIVER_PATH)

    records = build_records(
        windows,
        sea_mask,
        river_mask,
        estuary_contact_threshold=args.estuary_contact_threshold,
        require_contact=args.require_contact,
    )
    step_x = infer_grid_step([int(row["x0"]) for row in windows])
    step_y = infer_grid_step([int(row["y0"]) for row in windows])
    center_river_base_rows = [row for row in records if row["is_center_river_window"]]
    estuary_base_rows = [row for row in center_river_base_rows if row["is_estuary"]]
    adjacency, edges = build_adjacency(center_river_base_rows)
    clusters_raw = find_estuary_clusters(estuary_base_rows, adjacency)
    records_by_window = {row["window_index"]: row for row in center_river_base_rows}
    estuary_node_set = {row["window_index"] for row in estuary_base_rows}

    clusters: list[dict] = []
    for cluster_id, nodes in enumerate(clusters_raw):
        bfs_info = choose_cluster_root(nodes, adjacency, estuary_node_set)
        clusters.append(
            {
                "cluster_id": cluster_id,
                "cluster_window_indices": nodes,
                "cluster_size": len(nodes),
                "bbox_xyxy": [
                    min(records_by_window[node]["x0"] for node in nodes),
                    min(records_by_window[node]["y0"] for node in nodes),
                    max(records_by_window[node]["x1"] for node in nodes),
                    max(records_by_window[node]["y1"] for node in nodes),
                ],
                "bfs": {
                    "root_window_index": bfs_info["root_window_index"],
                    "max_depth": bfs_info["max_depth"],
                    "deepest_window_index": bfs_info["deepest_window_index"],
                    "deepest_path": bfs_info["deepest_path"],
                    "bfs_order": bfs_info["bfs_order"],
                    "distances": bfs_info["distances"],
                    "parents": bfs_info["parents"],
                    "component_window_indices": bfs_info["component_window_indices"],
                },
            }
        )

    overview_path = review_dir / "global_estuary_bfs_overview.png"
    center_river_overview_path = review_dir / "global_center_river_windows_overview.png"
    draw_overview(
        RGB_PATH,
        records_by_window,
        clusters,
        overview_path,
        overview_width=args.overview_width,
    )

    node_rows: list[dict] = []
    estuary_set = {node for cluster in clusters for node in cluster["cluster_window_indices"]}
    cluster_of: dict[int, int] = {}
    depth_of: dict[int, int] = {}
    root_of: dict[int, int] = {}
    path_member: set[int] = set()
    for cluster in clusters:
        cluster_id = int(cluster["cluster_id"])
        root = int(cluster["bfs"]["root_window_index"])
        for node in cluster["bfs"]["component_window_indices"]:
            cluster_of[int(node)] = cluster_id
            root_of[int(node)] = root
            depth_of[int(node)] = int(cluster["bfs"]["distances"][node])
        for node in cluster["bfs"]["deepest_path"]:
            path_member.add(int(node))
    for row in records:
        node_rows.append(
            {
                **row,
                "adjacent_window_indices": adjacency.get(row["window_index"], []),
                "is_estuary_cluster_member": row["window_index"] in estuary_set,
                "cluster_id": cluster_of.get(row["window_index"]),
                "bfs_root_window_index": root_of.get(row["window_index"]),
                "bfs_depth_from_root": depth_of.get(row["window_index"]),
                "is_on_deepest_path": row["window_index"] in path_member,
            }
        )

    center_river_rows = [row for row in node_rows if row["is_center_river_window"]]
    draw_center_river_overview(
        RGB_PATH,
        center_river_rows,
        center_river_overview_path,
        overview_width=args.overview_width,
    )

    write_csv(tables_dir / "window_analysis.csv", node_rows)
    write_csv(tables_dir / "center_river_windows.csv", center_river_rows)
    write_csv(tables_dir / "window_adjacency_edges.csv", edges)
    (tables_dir / "window_analysis.json").write_text(json.dumps(node_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (tables_dir / "center_river_windows.json").write_text(
        json.dumps(center_river_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (tables_dir / "estuary_clusters.json").write_text(json.dumps({"clusters": clusters}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "method": (
            "Filter 1K planner windows whose center-half overlaps Stage 1 river pixels, build a center-river graph using center-box adjacency, "
            "classify estuary windows from shared coast/river check regions, cluster adjacent estuary windows, and choose one BFS root "
            "per cluster by maximizing BFS tree depth over the containing center-river connected component."
        ),
        "sources": {
            "rgb": str(RGB_PATH.resolve()),
            "sea_mask": str(SEA_PATH.resolve()),
            "river_mask": str(RIVER_PATH.resolve()),
            "windows": str(WINDOWS_PATH.resolve()),
        },
        "rules": {
            "river_center_tile": "center 512x512 region overlaps Stage 1 river mask",
            "center_expand_px": CENTER_EXPAND_PX,
            "check_pad_px": CHECK_PAD_PX,
            "contact_radius_px": CONTACT_RADIUS_PX,
            "estuary_contact_threshold": args.estuary_contact_threshold,
            "require_contact": args.require_contact,
            "estuary_rule": (
                "coast_related && river_related"
                if not args.require_contact
                else "coast_related && river_related && estuary_contact_score >= threshold"
            ),
            "adjacency": "center-river windows whose center 512x512 boxes overlap or touch",
        },
        "grid": {
            "step_x": step_x,
            "step_y": step_y,
            "tile_size": TILE_SIZE,
        },
        "summary": {
            "total_windows": len(windows),
            "analyzed_windows": len(records),
            "river_center_windows": len(center_river_rows),
            "estuary_windows": len(estuary_base_rows),
            "estuary_cluster_count": len(clusters),
            "largest_cluster_size": max((cluster["cluster_size"] for cluster in clusters), default=0),
        },
        "outputs": {
            "window_analysis_csv": str((tables_dir / "window_analysis.csv").resolve()),
            "center_river_windows_csv": str((tables_dir / "center_river_windows.csv").resolve()),
            "adjacency_edges_csv": str((tables_dir / "window_adjacency_edges.csv").resolve()),
            "estuary_clusters_json": str((tables_dir / "estuary_clusters.json").resolve()),
            "global_overview": str(overview_path.resolve()),
            "global_center_river_overview": str(center_river_overview_path.resolve()),
        },
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "outdir": str(outdir),
                "analyzed_windows": len(records),
                "river_center_windows": len(center_river_rows),
                "estuary_windows": len(estuary_base_rows),
                "estuary_cluster_count": len(clusters),
                "largest_cluster_size": max((cluster["cluster_size"] for cluster in clusters), default=0),
                "global_overview": str(overview_path.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
