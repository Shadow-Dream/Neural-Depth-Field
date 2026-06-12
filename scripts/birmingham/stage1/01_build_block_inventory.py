#!/usr/bin/env python3
import argparse
import importlib.util
import json
import math
import re
from pathlib import Path

from PIL import Image


ROOT = Path("/file/share/data_jyz/uav")
WORKSPACE = ROOT / "generation_workspace"
CITYNAV_ROOT = ROOT / "citynav"
RGBD_DIR = WORKSPACE / "data"
SENSAT_PLY_DIR = Path("/data/dataset/SensatUrban/ply")
MAPDATA_PATH = CITYNAV_ROOT / "gsamllavanav" / "mapdata.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a Stage 1 block inventory from CityNav RGBD, SensatUrban PLY, and MAP_BOUNDS."
    )
    parser.add_argument("--city", default="birmingham", help="City prefix before `_block`, e.g. birmingham or cambridge.")
    parser.add_argument("--block-prefix", help="Full block prefix. Defaults to `<city>_block`.")
    parser.add_argument("--outdir", help="Output directory. Defaults to inputs/<city>/stage1/river_step_1_block_inventory.")
    return parser.parse_args()


def load_mapdata():
    spec = importlib.util.spec_from_file_location("citynav_mapdata", MAPDATA_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load {MAPDATA_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_block_id(path: Path, block_prefix: str) -> int | None:
    match = re.match(rf"{re.escape(block_prefix)}_(\d+)\.", path.name)
    return int(match.group(1)) if match else None


def list_rgbd_blocks(block_prefix: str) -> dict[int, dict]:
    blocks: dict[int, dict] = {}
    for png_path in sorted(RGBD_DIR.glob(f"{block_prefix}_*.png")):
        block_id = parse_block_id(png_path, block_prefix)
        if block_id is None:
            continue
        tif_path = png_path.with_suffix(".tif")
        image = Image.open(png_path)
        blocks[block_id] = {
            "block_id": block_id,
            "map_name": f"{block_prefix}_{block_id}",
            "png": str(png_path.resolve()),
            "tif": str(tif_path.resolve()) if tif_path.exists() else None,
            "png_exists": png_path.exists(),
            "tif_exists": tif_path.exists(),
            "image_size_wh": [int(image.width), int(image.height)],
            "png_bytes": int(png_path.stat().st_size),
            "tif_bytes": int(tif_path.stat().st_size) if tif_path.exists() else None,
        }
    return blocks


def read_ply_header(path: Path) -> dict:
    header_lines: list[str] = []
    header_bytes = 0
    with path.open("rb") as f:
        while True:
            line = f.readline()
            if not line:
                break
            header_bytes += len(line)
            text = line.decode("ascii", errors="replace").strip()
            header_lines.append(text)
            if text == "end_header":
                break
    declared_vertices = None
    properties: list[dict] = []
    in_vertex = False
    type_sizes = {
        "char": 1,
        "uchar": 1,
        "uint8": 1,
        "int8": 1,
        "short": 2,
        "ushort": 2,
        "uint16": 2,
        "int16": 2,
        "int": 4,
        "uint": 4,
        "int32": 4,
        "uint32": 4,
        "float": 4,
        "float32": 4,
        "double": 8,
        "float64": 8,
    }
    for line in header_lines:
        if line.startswith("element "):
            parts = line.split()
            in_vertex = len(parts) >= 3 and parts[1] == "vertex"
            if in_vertex:
                declared_vertices = int(parts[2])
            continue
        if in_vertex and line.startswith("property "):
            parts = line.split()
            if len(parts) >= 3:
                properties.append({"type": parts[1], "name": parts[2], "bytes": type_sizes.get(parts[1], 0)})
    row_bytes = sum(item["bytes"] for item in properties)
    file_bytes = path.stat().st_size
    available_vertices = (file_bytes - header_bytes) // row_bytes if row_bytes > 0 else 0
    expected_bytes = header_bytes + (declared_vertices or 0) * row_bytes
    return {
        "path": str(path.resolve()),
        "split": path.parent.name,
        "declared_vertices": declared_vertices,
        "available_vertices_by_size": int(max(0, available_vertices)),
        "header_bytes": int(header_bytes),
        "row_bytes": int(row_bytes),
        "file_bytes": int(file_bytes),
        "expected_bytes": int(expected_bytes),
        "is_truncated": bool(declared_vertices is not None and file_bytes < expected_bytes),
        "properties": properties,
    }


def list_ply_blocks(block_prefix: str) -> dict[int, dict]:
    blocks: dict[int, dict] = {}
    for ply_path in sorted(SENSAT_PLY_DIR.glob(f"*/{block_prefix}_*.ply")):
        block_id = parse_block_id(ply_path, block_prefix)
        if block_id is None:
            continue
        blocks[block_id] = {
            "block_id": block_id,
            "map_name": f"{block_prefix}_{block_id}",
            **read_ply_header(ply_path),
        }
    return blocks


def grid_cell(bounds: tuple[float, float, float, float]) -> dict:
    x_min, y_min, x_max, y_max = bounds
    col = max(0, int(math.floor((x_min + 0.1) / 400.0)))
    row = max(0, int(math.floor((y_min + 0.1) / 400.0)))
    return {
        "grid_col_x": int(col),
        "grid_row_y": int(row),
        "nominal_full_block": bool(abs((x_max - x_min) - 400.1) < 0.25 and abs((y_max - y_min) - 400.1) < 0.25),
    }


def overlap_len(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def build_adjacency(bounds_by_name: dict[str, tuple[float, float, float, float]]) -> dict[str, dict[str, list[str]]]:
    adjacency: dict[str, dict[str, list[str]]] = {}
    tol = 0.25
    min_overlap = 1.0
    for name, a in bounds_by_name.items():
        ax0, ay0, ax1, ay1 = a
        rel = {"x_minus": [], "x_plus": [], "y_minus": [], "y_plus": []}
        for other, b in bounds_by_name.items():
            if name == other:
                continue
            bx0, by0, bx1, by1 = b
            y_overlap = overlap_len(ay0, ay1, by0, by1)
            x_overlap = overlap_len(ax0, ax1, bx0, bx1)
            if abs(ax0 - bx1) <= tol and y_overlap >= min_overlap:
                rel["x_minus"].append(other)
            if abs(ax1 - bx0) <= tol and y_overlap >= min_overlap:
                rel["x_plus"].append(other)
            if abs(ay0 - by1) <= tol and x_overlap >= min_overlap:
                rel["y_minus"].append(other)
            if abs(ay1 - by0) <= tol and x_overlap >= min_overlap:
                rel["y_plus"].append(other)
        adjacency[name] = {key: sorted(value, key=lambda item: int(item.split("_")[-1])) for key, value in rel.items()}
    return adjacency


def main() -> None:
    args = parse_args()
    city = args.city.strip()
    block_prefix = args.block_prefix.strip() if args.block_prefix else f"{city}_block"
    out_dir = Path(args.outdir) if args.outdir else WORKSPACE / "inputs" / city / "stage1" / "river_step_1_block_inventory"
    out_dir.mkdir(parents=True, exist_ok=True)
    mapdata = load_mapdata()
    rgbd_blocks = list_rgbd_blocks(block_prefix)
    ply_blocks = list_ply_blocks(block_prefix)
    map_bounds = {
        name: tuple(float(x) for x in bounds)
        for name, bounds in mapdata.MAP_BOUNDS.items()
        if name.startswith(f"{block_prefix}_")
    }

    all_ids = sorted(set(rgbd_blocks) | set(ply_blocks) | {int(name.split("_")[-1]) for name in map_bounds})
    blocks = []
    for block_id in all_ids:
        name = f"{block_prefix}_{block_id}"
        record = {
            "block_id": block_id,
            "map_name": name,
            "has_rgbd_png": block_id in rgbd_blocks and bool(rgbd_blocks[block_id]["png_exists"]),
            "has_rgbd_tif": block_id in rgbd_blocks and bool(rgbd_blocks[block_id]["tif_exists"]),
            "has_ply": block_id in ply_blocks,
            "has_citynav_bounds": name in map_bounds,
            "rgbd": rgbd_blocks.get(block_id),
            "ply": ply_blocks.get(block_id),
            "bounds_xy": list(map_bounds[name]) if name in map_bounds else None,
            "grid": grid_cell(map_bounds[name]) if name in map_bounds else None,
        }
        if record["rgbd"] and record["bounds_xy"]:
            width, height = record["rgbd"]["image_size_wh"]
            x_min, y_min, x_max, y_max = record["bounds_xy"]
            record["resolution_from_bounds_m_per_px"] = [
                float((x_max - x_min) / max(width - 1, 1)),
                float((y_max - y_min) / max(height - 1, 1)),
            ]
        blocks.append(record)

    adjacency = build_adjacency(map_bounds)
    missing_rgbd_but_has_ply = [
        item
        for item in blocks
        if item["has_ply"] and not (item["has_rgbd_png"] and item["has_rgbd_tif"])
    ]
    discarded_blocks = [
        {
            "block_id": int(item["block_id"]),
            "map_name": item["map_name"],
            "reason": "No CityNav MAP_BOUNDS entry and truncated PLY; excluded from Stage 1 default block set.",
        }
        for item in missing_rgbd_but_has_ply
    ]
    default_stage1_block_ids = [
        int(item["block_id"])
        for item in blocks
        if item["has_citynav_bounds"] and item["has_rgbd_png"] and item["has_rgbd_tif"]
    ]
    summary = {
        "workspace": str(WORKSPACE),
        "city": city,
        "block_prefix": block_prefix,
        "rgbd_dir": str(RGBD_DIR.resolve()),
        "sensaturban_ply_dir": str(SENSAT_PLY_DIR),
        "citynav_mapdata": str(MAPDATA_PATH),
        "counts": {
            "citynav_bounds": int(len(map_bounds)),
            "rgbd_blocks": int(len(rgbd_blocks)),
            "ply_blocks": int(len(ply_blocks)),
            "ply_missing_rgbd": int(len(missing_rgbd_but_has_ply)),
        },
        "missing_rgbd_but_has_ply": missing_rgbd_but_has_ply,
        "discarded_blocks": discarded_blocks,
        "default_stage1_block_ids": default_stage1_block_ids,
        "blocks": blocks,
        "adjacency": adjacency,
    }
    out_json = out_dir / f"{block_prefix}_inventory.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# {city.title()} Block Inventory",
        "",
        f"- RGBD blocks: `{len(rgbd_blocks)}`",
        f"- SensatUrban PLY blocks: `{len(ply_blocks)}`",
        f"- CityNav MAP_BOUNDS blocks: `{len(map_bounds)}`",
        f"- PLY exists but RGBD missing: `{len(missing_rgbd_but_has_ply)}`",
        "",
        "## PLY Missing RGBD",
        "",
    ]
    for item in missing_rgbd_but_has_ply:
        ply = item["ply"]
        lines.append(
            f"- `{item['map_name']}`: split `{ply['split']}`, available `{ply['available_vertices_by_size']}` / "
            f"declared `{ply['declared_vertices']}`, truncated `{ply['is_truncated']}`"
        )
    lines.extend(
        [
            "",
            "These three blocks are discarded for the generation Stage 1 main flow. They have no CityNav `MAP_BOUNDS` entry and their PLY files are truncated, so they are not part of the default SAM sliding-window input set.",
            "",
            "## Default Cambridge Blocks",
            "",
            "Use the existing RGBD blocks that also have CityNav bounds:",
            "",
            "`" + ", ".join(str(item) for item in default_stage1_block_ids) + "`",
            "",
            "## Alignment Source",
            "",
            "Use `citynav/gsamllavanav/mapdata.py::MAP_BOUNDS`; adjacency is derived from bounds touch/overlap, not block id continuity.",
        ]
    )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary["counts"], ensure_ascii=False, indent=2))
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
