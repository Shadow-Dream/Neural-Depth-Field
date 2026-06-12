#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path("/file/share/data_jyz/uav")
INFINI_SCRIPT = (
    ROOT
    / "pipeline_workspace/step01_satellite_completion_infinidepth/code/original_scripts/run_infini_pred_fill_completion.py"
)
SOURCE_TILE_DIR = (
    ROOT
    / "generation_workspace/outputs/birmingham/stage2/21_infinidepth_manual_sequential_tiles_v1"
    / "triptych_b00_j000_win0003_r00660_01988_c06636_07964/knn03_erode03"
    / "step04_complete_right_and_down_after_top_left/tile_runs/tile_r01_c00_x0000_y0256"
)
PROMPT_REVIEW_DIR = (
    ROOT
    / "generation_workspace/outputs/birmingham/stage2/22_prompt_depth_sampling_review_v1"
    / "triptych_b00_j000_win0003_r00660_01988_c06636_07964/knn03_erode03/tile_r01_c00_x0000_y0256"
)
OUTDIR = (
    ROOT
    / "generation_workspace/outputs/birmingham/stage2/23_prompt_depth_sampling_infinidepth_v1"
    / "triptych_b00_j000_win0003_r00660_01988_c06636_07964/knn03_erode03/tile_r01_c00_x0000_y0256"
)


STRATEGIES = [
    "baseline_random1500",
    "exp_overlap750_below750_tau64",
    "boundary_y511_512pts_below1000",
    "boundary_band64_750_lowerfar750",
    "multiband_upper850_below650",
]


def read_camera_height() -> float:
    summary = json.loads((SOURCE_TILE_DIR / "summary.json").read_text(encoding="utf-8"))
    value = summary.get("camera_height_if_from_elevation")
    if value is None:
        raise ValueError("Source summary does not contain camera_height_if_from_elevation.")
    return float(value)


def make_review(strategy_dir: Path) -> None:
    paths = [
        strategy_dir / "00_input_rgb.png",
        strategy_dir / "05_loaded_prompt_depth_vis.png",
        strategy_dir / "11_pred_disparity_raw_vis.png",
        strategy_dir / "18_completed_elevation_vis.png",
    ]
    labels = ["RGB", "prompt depth", "raw pred disparity", "completed elevation"]
    imgs = [Image.open(p).convert("RGB") for p in paths]
    w = max(i.width for i in imgs)
    h = max(i.height for i in imgs)
    header = 42
    gap = 12
    canvas = Image.new("RGB", (2 * w + gap, 2 * (h + header) + gap), "white")
    draw = ImageDraw.Draw(canvas)
    for idx, (img, label) in enumerate(zip(imgs, labels)):
        x = (idx % 2) * (w + gap)
        y = (idx // 2) * (h + header + gap)
        draw.text((x + 8, y + 10), label, fill="black")
        canvas.paste(img, (x, y + header))
    canvas.save(strategy_dir / "prompt_sampling_infinidepth_review.png")


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    camera_height = read_camera_height()
    env_base = os.environ.copy()
    env_base["PYTHONPATH"] = str(ROOT / "third_party/InfiniDepth")
    if "CUDA_VISIBLE_DEVICES" not in env_base:
        env_base["CUDA_VISIBLE_DEVICES"] = "1"

    records = []
    for strategy in STRATEGIES:
        strategy_out = OUTDIR / strategy
        strategy_out.mkdir(parents=True, exist_ok=True)
        prompt_depth = PROMPT_REVIEW_DIR / strategy / "prompt_depth.npy"
        if not prompt_depth.exists():
            raise FileNotFoundError(prompt_depth)
        prompt_points = int(((np.load(prompt_depth).astype(np.float32) > 1.0e-6)).sum())
        done = strategy_out / "18_completed_elevation.npy"
        if not done.exists():
            cmd = [
                sys.executable,
                str(INFINI_SCRIPT),
                "--rgb",
                str(SOURCE_TILE_DIR / "tile_r01_c00_x0000_y0256_nano_completed_rgb.png"),
                "--depth",
                str(SOURCE_TILE_DIR / "tile_r01_c00_x0000_y0256_height_sparse_from_current_prior.npy"),
                "--prompt-depth",
                str(prompt_depth),
                "--outdir",
                str(strategy_out),
                "--depth-semantics",
                "elevation",
                "--camera-height-m",
                str(camera_height),
                "--camera-margin-m",
                "5.0",
                "--input-height",
                "768",
                "--input-width",
                "1024",
                "--batch-forward-size",
                "1000",
            ]
            print("RUN", strategy)
            with (strategy_out / "run.log").open("w", encoding="utf-8") as log:
                proc = subprocess.run(
                    cmd,
                    cwd=str(ROOT),
                    env=env_base,
                    text=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if proc.returncode != 0:
                raise RuntimeError(f"{strategy} failed with exit code {proc.returncode}; see {strategy_out / 'run.log'}")
        make_review(strategy_out)
        summary = json.loads((strategy_out / "summary.json").read_text(encoding="utf-8"))
        records.append(
            {
                "strategy": strategy,
                "outdir": str(strategy_out),
                "review": str(strategy_out / "prompt_sampling_infinidepth_review.png"),
                "completed_elevation": str(strategy_out / "18_completed_elevation.npy"),
                "prompt_points": prompt_points,
                "completed_depth_valid_ratio": summary.get("completed_depth_valid_ratio"),
                "reference_meta_median": summary.get("reference_meta_median"),
                "camera_height_if_from_elevation": summary.get("camera_height_if_from_elevation"),
            }
        )
        print("DONE", strategy)

    global_summary = {
        "source_tile_dir": str(SOURCE_TILE_DIR),
        "prompt_review_dir": str(PROMPT_REVIEW_DIR),
        "outdir": str(OUTDIR),
        "cuda_visible_devices": env_base.get("CUDA_VISIBLE_DEVICES"),
        "records": records,
    }
    (OUTDIR / "summary.json").write_text(json.dumps(global_summary, indent=2), encoding="utf-8")
    print(json.dumps(global_summary, indent=2))


if __name__ == "__main__":
    main()
