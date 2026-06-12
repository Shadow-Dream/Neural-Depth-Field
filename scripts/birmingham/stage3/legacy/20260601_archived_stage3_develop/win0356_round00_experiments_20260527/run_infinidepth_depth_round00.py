#!/usr/bin/env python3
"""Run RGB-only/no-prompt InfiniDepth depth inference for round00 crops."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch


WORKSPACE = Path("/file/share/data_jyz/uav/generation_workspace")
REPO = Path("/file/share/data_jyz/uav/third_party/InfiniDepth")
OUT_DIR = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527/depth_benchmark_round00/infinidepth"

INPUTS = (
    (
        "win0000",
        WORKSPACE
        / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/crops/round_next_00_win0000_r00512_01536_c04864_05888_rgb.png",
    ),
    (
        "win0002",
        WORKSPACE
        / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/crops/round_next_01_win0002_r00512_01536_c05888_06912_rgb.png",
    ),
    (
        "win0007",
        WORKSPACE
        / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/crops/round_next_02_win0007_r01024_02048_c06912_07936_rgb.png",
    ),
    (
        "win0009",
        WORKSPACE
        / "outputs/birmingham/stage2/develop/land_completion_mainline_v1_round00_inputs/crops/round_next_03_win0009_r01024_02048_c07936_08960_rgb.png",
    ),
)


class Mode(NamedTuple):
    model_type: str
    checkpoint: Path
    note: str


def _valid_checkpoint(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 100_000_000


def resolve_mode() -> Mode:
    rgb_ckpt_candidates = (
        REPO / "checkpoints/depth/infinidepth.ckpt",
        Path("/tmp/huggingface/infinidepth/infinidepth.ckpt"),
    )

    for ckpt in rgb_ckpt_candidates:
        if _valid_checkpoint(ckpt):
            return Mode(
                model_type="InfiniDepth",
                checkpoint=ckpt,
                note="RGB-only no-prompt InfiniDepth checkpoint.",
            )
    raise FileNotFoundError(
        "No valid InfiniDepth RGB-only/no-prompt checkpoint found. Required: "
        f"{rgb_ckpt_candidates[0]} or {rgb_ckpt_candidates[1]}. "
        "DepthSensor checkpoint is intentionally forbidden for this benchmark."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-height", type=int, default=768)
    parser.add_argument("--input-width", type=int, default=1024)
    parser.add_argument("--output-height", type=int, default=1024)
    parser.add_argument("--output-width", type=int, default=1024)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-vis", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or args.device != "cuda":
        raise RuntimeError("InfiniDepth inference requires CUDA in this repository.")

    sys.path.insert(0, str(REPO))
    from InfiniDepth.utils.io_utils import load_image, plot_depth
    from InfiniDepth.utils.model_utils import build_model
    from InfiniDepth.utils.sampling_utils import SAMPLING_METHODS

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = resolve_mode()
    print(f"mode={mode.model_type}")
    print(f"checkpoint={mode.checkpoint}")
    print(mode.note)

    model = build_model(mode.model_type, model_path=str(mode.checkpoint))
    query = SAMPLING_METHODS["2d_uniform"]((args.output_height, args.output_width)).unsqueeze(0).cuda()

    records = []
    for win_id, image_path in INPUTS:
        if not image_path.exists():
            raise FileNotFoundError(image_path)

        org_img, image, (org_h, org_w) = load_image(str(image_path), (args.input_height, args.input_width))
        image = image.cuda()

        pred_depth, pred_disparity = model.inference(
            image=image,
            query_coord=query,
            gt_depth=None,
            gt_depth_mask=None,
            prompt_depth=None,
            prompt_mask=None,
        )
        prompt_kind = "none"

        pred_map = pred_depth.permute(0, 2, 1).reshape(1, 1, args.output_height, args.output_width)
        depth_np = pred_map.squeeze().detach().cpu().numpy().astype(np.float32)
        if depth_np.shape != (args.output_height, args.output_width):
            raise RuntimeError(f"Unexpected depth shape for {win_id}: {depth_np.shape}")
        if not np.isfinite(depth_np).all():
            raise RuntimeError(f"Non-finite depth values for {win_id}")

        raw_path = OUT_DIR / f"infinidepth_{mode.model_type}_{win_id}_raw_depth.npy"
        np.save(raw_path, depth_np)

        vis_path = None
        if args.save_vis:
            vis_path = OUT_DIR / f"infinidepth_{mode.model_type}_{win_id}_depth_vis.png"
            plot_depth(org_img, pred_map, str(vis_path))

        record = {
            "win_id": win_id,
            "input_image": str(image_path),
            "raw_depth": str(raw_path),
            "vis": None if vis_path is None else str(vis_path),
            "input_original_hw": [org_h, org_w],
            "model_input_hw": [args.input_height, args.input_width],
            "output_depth_hw": list(depth_np.shape),
            "dtype": str(depth_np.dtype),
            "min": float(np.min(depth_np)),
            "max": float(np.max(depth_np)),
            "mean": float(np.mean(depth_np)),
            "model_type": mode.model_type,
            "checkpoint": str(mode.checkpoint),
            "prompt_kind": prompt_kind,
        }
        records.append(record)
        print(json.dumps(record, ensure_ascii=False))

    meta = {
        "repo": str(REPO),
        "output_dir": str(OUT_DIR),
        "mode": {
            "model_type": mode.model_type,
            "checkpoint": str(mode.checkpoint),
            "note": mode.note,
        },
        "records": records,
    }
    meta_path = OUT_DIR / "infinidepth_round00_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"metadata={meta_path}")


if __name__ == "__main__":
    main()
