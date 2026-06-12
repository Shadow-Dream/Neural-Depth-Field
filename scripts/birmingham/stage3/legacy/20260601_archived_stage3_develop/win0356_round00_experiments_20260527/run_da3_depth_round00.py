#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_REPO = Path("/file/share/data_jyz/uav/spmem/Depth-Anything-3")
DEFAULT_OUTPUT = Path("outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/depth_benchmark_round00/da3")
INPUTS = [
    Path(
        "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/"
        "crops/round_next_00_win0000_r00512_01536_c04864_05888_rgb.png"
    ),
    Path(
        "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/"
        "crops/round_next_01_win0002_r00512_01536_c05888_06912_rgb.png"
    ),
    Path(
        "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/"
        "crops/round_next_02_win0007_r01024_02048_c06912_07936_rgb.png"
    ),
    Path(
        "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/"
        "crops/round_next_03_win0009_r01024_02048_c07936_08960_rgb.png"
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DA3 monocular depth for round00 crops.")
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-id", default="depth-anything/DA3MONO-LARGE")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--process-res", type=int, default=1024)
    parser.add_argument("--process-res-method", default="upper_bound_resize")
    parser.add_argument("--save-native", action="store_true")
    parser.add_argument("--skip-vis", action="store_true")
    return parser.parse_args()


def win_id(path: Path) -> str:
    match = re.search(r"(win\d{4})", path.name)
    if not match:
        raise ValueError(f"Cannot parse window id from {path}")
    return match.group(1)


def resize_depth_to_input(depth: np.ndarray, input_hw: tuple[int, int]) -> np.ndarray:
    if depth.shape == input_hw:
        return depth.astype(np.float32, copy=False)
    import cv2

    h, w = input_hw
    return cv2.resize(depth.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def save_depth_vis(depth: np.ndarray, out_path: Path) -> None:
    finite = np.isfinite(depth)
    if not finite.any():
        vis = np.zeros(depth.shape, dtype=np.uint8)
    else:
        lo, hi = np.percentile(depth[finite], [2.0, 98.0])
        if hi <= lo:
            vis = np.zeros(depth.shape, dtype=np.uint8)
        else:
            norm = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
            vis = (norm * 255.0).astype(np.uint8)
    Image.fromarray(vis).save(out_path)


def model_tag(model_id: str) -> str:
    name = Path(model_id).name.lower()
    name = re.sub(r"[^a-z0-9]+", "", name)
    return name or "da3"


def main() -> None:
    args = parse_args()
    src_dir = args.repo / "src"
    if not src_dir.exists():
        raise FileNotFoundError(f"DA3 src directory not found: {src_dir}")
    sys.path.insert(0, str(src_dir))

    import torch
    from depth_anything_3.api import DepthAnything3

    raw_dir = args.output_dir / "raw"
    vis_dir = args.output_dir / "vis"
    raw_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = DepthAnything3.from_pretrained(args.model_id).to(device)
    model.eval()

    metadata = {
        "repo": str(args.repo),
        "model_id": args.model_id,
        "model_tag": model_tag(args.model_id),
        "device": str(device),
        "process_res": args.process_res,
        "process_res_method": args.process_res_method,
        "outputs": [],
    }
    tag = metadata["model_tag"]

    for image_path in INPUTS:
        if not image_path.exists():
            raise FileNotFoundError(image_path)

        wid = win_id(image_path)
        with Image.open(image_path) as im:
            input_w, input_h = im.size

        with torch.inference_mode():
            pred = model.inference(
                [str(image_path)],
                process_res=args.process_res,
                process_res_method=args.process_res_method,
                export_dir=None,
            )

        native_depth = np.asarray(pred.depth[0], dtype=np.float32)
        aligned_depth = resize_depth_to_input(native_depth, (input_h, input_w))

        raw_path = raw_dir / f"{wid}_{tag}_depth.npy"
        np.save(raw_path, aligned_depth.astype(np.float32, copy=False))

        native_path = None
        if args.save_native and native_depth.shape != aligned_depth.shape:
            native_path = raw_dir / f"{wid}_{tag}_depth_native.npy"
            np.save(native_path, native_depth)

        vis_path = None
        if not args.skip_vis:
            vis_path = vis_dir / f"{wid}_{tag}_depth_vis.png"
            save_depth_vis(aligned_depth, vis_path)

        item = {
            "window": wid,
            "input": str(image_path),
            "input_shape_hw": [input_h, input_w],
            "native_depth_shape_hw": list(native_depth.shape),
            "saved_depth_shape_hw": list(aligned_depth.shape),
            "resampled_to_input": list(native_depth.shape) != [input_h, input_w],
            "depth_npy": str(raw_path),
            "native_depth_npy": str(native_path) if native_path else None,
            "vis_png": str(vis_path) if vis_path else None,
            "depth_min": float(np.nanmin(aligned_depth)),
            "depth_max": float(np.nanmax(aligned_depth)),
            "depth_mean": float(np.nanmean(aligned_depth)),
            "finite_fraction": float(np.isfinite(aligned_depth).mean()),
        }
        metadata["outputs"].append(item)
        print(json.dumps(item, ensure_ascii=False))

    meta_path = args.output_dir / f"metadata_{tag}_round00.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(f"metadata={meta_path}")


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
