#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path(__file__).resolve().parents[4]
OUTDIR_DEFAULT = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/depth_benchmark_round00"

INPUTS = {
    "win0000": WORKSPACE
    / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/crops/round_next_00_win0000_r00512_01536_c04864_05888_rgb.png",
    "win0002": WORKSPACE
    / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/crops/round_next_01_win0002_r00512_01536_c05888_06912_rgb.png",
    "win0007": WORKSPACE
    / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/crops/round_next_02_win0007_r01024_02048_c06912_07936_rgb.png",
    "win0009": WORKSPACE
    / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/crops/round_next_03_win0009_r01024_02048_c07936_08960_rgb.png",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize DA3 and InfiniDepth round00 depth maps in one robust depth/color space.")
    parser.add_argument("--outdir", type=Path, default=OUTDIR_DEFAULT)
    parser.add_argument("--lo-percentile", type=float, default=2.0)
    parser.add_argument("--hi-percentile", type=float, default=98.0)
    return parser.parse_args()


def load_depth(path: Path) -> np.ndarray:
    arr = np.load(path)
    arr = np.asarray(arr, dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D depth after squeeze, got {arr.shape}: {path}")
    return arr


def valid_mask(arr: np.ndarray) -> np.ndarray:
    return np.isfinite(arr)


def resize_depth_for_vis(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    img = Image.fromarray(arr.astype(np.float32), mode="F")
    return np.asarray(img.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)


def colorize(arr: np.ndarray, lo: float, hi: float) -> Image.Image:
    valid = valid_mask(arr)
    norm = np.zeros(arr.shape, dtype=np.float32)
    norm[valid] = np.clip((arr[valid] - lo) / max(hi - lo, 1.0e-6), 0.0, 1.0)
    rgb = (matplotlib.colormaps["turbo"](norm)[..., :3] * 255.0).astype(np.uint8)
    rgb[~valid] = np.array([255, 0, 255], dtype=np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def label(img: Image.Image, text: str) -> Image.Image:
    img = img.convert("RGB")
    header = 34
    out = Image.new("RGB", (img.width, img.height + header), "white")
    out.paste(img, (0, header))
    ImageDraw.Draw(out).text((8, 10), text, fill="black")
    return out


def find_depths(root: Path) -> dict[str, dict[str, Path]]:
    methods = {}
    for method in ("da3", "infinidepth"):
        method_dir = root / method
        found: dict[str, Path] = {}
        if method_dir.exists():
            for path in sorted(method_dir.rglob("*.npy")):
                lower = path.name.lower()
                if "depth" not in lower:
                    continue
                for win in INPUTS:
                    if win in lower:
                        found[win] = path
        methods[method] = found
    return methods


def stats(arr: np.ndarray) -> dict:
    valid = valid_mask(arr)
    vals = arr[valid]
    return {
        "shape": list(arr.shape),
        "valid_pixels": int(valid.sum()),
        "min": float(vals.min()) if vals.size else None,
        "max": float(vals.max()) if vals.size else None,
        "p02": float(np.percentile(vals, 2)) if vals.size else None,
        "p50": float(np.percentile(vals, 50)) if vals.size else None,
        "p98": float(np.percentile(vals, 98)) if vals.size else None,
    }


def save_sheet(panels: list[Image.Image], path: Path) -> None:
    gap = 8
    w = sum(p.width for p in panels) + gap * (len(panels) - 1)
    h = max(p.height for p in panels)
    sheet = Image.new("RGB", (w, h), "white")
    x = 0
    for panel in panels:
        sheet.paste(panel, (x, 0))
        x += panel.width + gap
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> int:
    args = parse_args()
    root = args.outdir.resolve()
    vis_dir = root / "unified_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    paths_by_method = find_depths(root)
    loaded: dict[tuple[str, str], dict] = {}
    all_vals = []
    for method, by_win in paths_by_method.items():
        for win, path in by_win.items():
            arr = load_depth(path)
            loaded[(method, win)] = {"path": path, "depth": arr}
            vals = arr[valid_mask(arr)]
            if vals.size:
                all_vals.append(vals.astype(np.float32))

    if not all_vals:
        raise SystemExit(f"No depth .npy files found under {root}/{{da3,infinidepth}}")
    concat = np.concatenate(all_vals)
    lo = float(np.percentile(concat, args.lo_percentile))
    hi = float(np.percentile(concat, args.hi_percentile))

    summary = {
        "outdir": str(root),
        "visualization": {
            "colormap": "matplotlib turbo",
            "normalization": "single robust global range across all loaded methods and windows",
            "lo_percentile": args.lo_percentile,
            "hi_percentile": args.hi_percentile,
            "lo": lo,
            "hi": hi,
        },
        "inputs": {win: str(path) for win, path in INPUTS.items()},
        "methods": {},
        "sheets": {},
    }

    for method, by_win in paths_by_method.items():
        summary["methods"][method] = {}
        for win, path in by_win.items():
            arr = loaded[(method, win)]["depth"]
            rgb = Image.open(INPUTS[win]).convert("RGB")
            arr_vis = arr if arr.shape == (rgb.height, rgb.width) else resize_depth_for_vis(arr, rgb.size)
            vis = colorize(arr_vis, lo, hi)
            out_path = vis_dir / f"{method}_{win}_depth_unified_turbo.png"
            vis.save(out_path)
            summary["methods"][method][win] = {
                "raw_depth": str(path),
                "unified_visual": str(out_path),
                "stats": stats(arr),
                "visualized_shape": [int(arr_vis.shape[0]), int(arr_vis.shape[1])],
            }

    for win, input_path in INPUTS.items():
        panels = [label(Image.open(input_path).convert("RGB"), f"{win} input")]
        for method in ("da3", "infinidepth"):
            item = summary["methods"].get(method, {}).get(win)
            if item:
                panels.append(label(Image.open(item["unified_visual"]).convert("RGB"), f"{method} unified depth"))
        if len(panels) > 1:
            sheet_path = vis_dir / f"{win}_comparison_unified_turbo.png"
            save_sheet(panels, sheet_path)
            summary["sheets"][win] = str(sheet_path)

    summary_path = root / "unified_visualization_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(summary_path), "sheets": summary["sheets"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
