#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path(__file__).resolve().parents[4]
STAGE3 = WORKSPACE / "outputs/birmingham/stage3/develop/win0356_round00_experiments_20260527"
DEFAULT_TILES_ROOT = STAGE3 / "05_prompt_depth_experiments_win0356_v1/tiles"
DEFAULT_OUT_ROOT = STAGE3 / "infinidepth_depthsensor_finetune_probe_v1/birmingham_ft_dataset"
EPS = 1.0e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare sparse Birmingham RGB/depth tiles as an InfiniDepth DepthSensor fine-tune dataset."
    )
    parser.add_argument("--tiles-root", type=Path, default=DEFAULT_TILES_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--repeat", type=int, default=128, help="Repeat tile rows in train.txt to make a tiny set trainable.")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def valid_depth(depth: np.ndarray) -> np.ndarray:
    return np.isfinite(depth) & (depth > EPS)


def read_mask(path: Path | None, shape: tuple[int, int]) -> np.ndarray:
    if path is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(Image.open(path).convert("L")) > 0
    if mask.shape != shape:
        raise ValueError(f"Mask shape mismatch for {path}: {mask.shape} vs {shape}")
    return mask


def stats(depth: np.ndarray, valid: np.ndarray) -> dict:
    vals = depth[valid]
    disp = np.zeros_like(depth, dtype=np.float32)
    disp[valid] = 1.0 / depth[valid]
    dvals = disp[valid]
    return {
        "shape": list(depth.shape),
        "valid_pixels": int(valid.sum()),
        "invalid_pixels": int((~valid).sum()),
        "valid_ratio": float(valid.mean()),
        "depth_min": float(vals.min()) if vals.size else None,
        "depth_p50": float(np.percentile(vals, 50)) if vals.size else None,
        "depth_max": float(vals.max()) if vals.size else None,
        "disparity_min": float(dvals.min()) if dvals.size else None,
        "disparity_p50": float(np.percentile(dvals, 50)) if dvals.size else None,
        "disparity_max": float(dvals.max()) if dvals.size else None,
    }


def save_valid_overlay(rgb_path: Path, valid: np.ndarray, out_path: Path) -> None:
    rgb = Image.open(rgb_path).convert("RGBA")
    overlay = np.zeros((valid.shape[0], valid.shape[1], 4), dtype=np.uint8)
    overlay[~valid] = np.array([255, 0, 255, 128], dtype=np.uint8)
    Image.alpha_composite(rgb, Image.fromarray(overlay, mode="RGBA")).convert("RGB").save(out_path)


def label(img: Image.Image, text: str) -> Image.Image:
    header = 34
    canvas = Image.new("RGB", (img.width, img.height + header), "white")
    canvas.paste(img.convert("RGB"), (0, header))
    ImageDraw.Draw(canvas).text((8, 10), text, fill="black")
    return canvas


def make_contact_sheet(records: list[dict], out_path: Path) -> None:
    thumbs = []
    for record in records:
        overlay = Image.open(record["overlay_path"]).convert("RGB")
        overlay.thumbnail((384, 288))
        thumbs.append(label(overlay, f'{record["tile_id"]} valid={record["stats"]["valid_ratio"]:.1%}'))
    if not thumbs:
        return
    cols = min(2, len(thumbs))
    rows = int(np.ceil(len(thumbs) / cols))
    cell_w = max(img.width for img in thumbs)
    cell_h = max(img.height for img in thumbs)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    for idx, img in enumerate(thumbs):
        x = (idx % cols) * cell_w
        y = (idx // cols) * cell_h
        sheet.paste(img, (x, y))
    sheet.save(out_path)


def find_input(tile_dir: Path, suffix: str) -> Path:
    matches = sorted((tile_dir / "inputs").glob(f"*{suffix}"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one *{suffix} in {tile_dir / 'inputs'}, got {len(matches)}")
    return matches[0]


def prepare_dataset(args: argparse.Namespace) -> dict:
    if args.out_root.exists() and args.force:
        shutil.rmtree(args.out_root)
    args.out_root.mkdir(parents=True, exist_ok=True)

    image_dir = args.out_root / "images"
    depth_dir = args.out_root / "depths"
    mask_dir = args.out_root / "masks"
    preview_dir = args.out_root / "previews"
    meta_dir = args.out_root / "meta"
    for path in (image_dir, depth_dir, mask_dir, preview_dir, meta_dir):
        path.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for tile_dir in sorted(args.tiles_root.glob("tile_*")):
        inputs = tile_dir / "inputs"
        if not inputs.exists():
            continue
        rgb_src = find_input(tile_dir, "_rgb_nb2_4k.png")
        depth_src = find_input(tile_dir, "_camera_depth_for_prompts.npy")
        valid_mask_srcs = sorted(inputs.glob("*_valid_after_preprocess.png"))
        valid_mask_src = valid_mask_srcs[0] if valid_mask_srcs else None

        tile_id = tile_dir.name
        rgb_dst = image_dir / f"{tile_id}.png"
        depth_dst = depth_dir / f"{tile_id}_depth_meters_sparse.npy"
        mask_dst = mask_dir / f"{tile_id}_valid_mask.png"
        overlay_dst = preview_dir / f"{tile_id}_invalid_overlay.png"

        shutil.copy2(rgb_src, rgb_dst)
        depth = np.load(depth_src).astype(np.float32)
        valid = valid_depth(depth) & read_mask(valid_mask_src, depth.shape)
        sparse_depth = np.where(valid, depth, 0.0).astype(np.float32)
        np.save(depth_dst, sparse_depth)
        Image.fromarray(valid.astype(np.uint8) * 255, mode="L").save(mask_dst)
        save_valid_overlay(rgb_dst, valid, overlay_dst)

        row = f"images/{rgb_dst.name} depths/{depth_dst.name}"
        records.append(
            {
                "tile_id": tile_id,
                "source_rgb": str(rgb_src),
                "source_depth": str(depth_src),
                "source_valid_mask": str(valid_mask_src) if valid_mask_src else None,
                "rgb_path": str(rgb_dst),
                "depth_path": str(depth_dst),
                "mask_path": str(mask_dst),
                "overlay_path": str(overlay_dst),
                "meta_row": row,
                "stats": stats(sparse_depth, valid),
            }
        )

    if not records:
        raise RuntimeError(f"No prepared tile inputs found under {args.tiles_root}")

    train_rows = []
    for _ in range(max(args.repeat, 1)):
        train_rows.extend(record["meta_row"] for record in records)
    train_path = meta_dir / "train.txt"
    val_path = meta_dir / "val.txt"
    train_path.write_text("\n".join(train_rows) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(record["meta_row"] for record in records) + "\n", encoding="utf-8")
    make_contact_sheet(records, preview_dir / "dataset_contact_sheet.png")

    summary = {
        "format": "InfiniDepth depth_estimation_dataset two-column meta; prompt depth is reused from target depth",
        "data_root": str(args.out_root),
        "train_meta": str(train_path),
        "val_meta": str(val_path),
        "repeat": int(args.repeat),
        "num_unique_tiles": len(records),
        "num_train_rows": len(train_rows),
        "invalid_depth_encoding": "0.0 meters",
        "depth_units": "meters, positive camera/ray depth as used by existing Stage3 DepthSensor prompt experiments",
        "records": records,
    }
    write_json(args.out_root / "summary.json", summary)
    return summary


def main() -> None:
    args = parse_args()
    summary = prepare_dataset(args)
    print(json.dumps(
        {
            "data_root": summary["data_root"],
            "train_meta": summary["train_meta"],
            "val_meta": summary["val_meta"],
            "num_unique_tiles": summary["num_unique_tiles"],
            "num_train_rows": summary["num_train_rows"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
