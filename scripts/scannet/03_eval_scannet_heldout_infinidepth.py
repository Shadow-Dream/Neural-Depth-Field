#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.utils.data._utils.collate import default_collate


ROOT = Path("/data/data_jyz/uav/generation_workspace")
INF = Path("/data/data_jyz/uav/third_party/InfiniDepth")
DEFAULT_COMMON = ROOT / "outputs/birmingham/stage3/infinidepth_depthsensor_finetune_probe_v1/commonspace"
DEFAULT_FRAMES = ROOT / "outputs/scannet/ndf_generalization_v1/manifests/frames_s100_step20_maxf100.jsonl"
DEFAULT_HELDOUT = ROOT / "outputs/scannet/ndf_generalization_v1/masks_3d/heldout3d_s5_f50_candidate_v1/summary.json"
DEFAULT_OUT = ROOT / "outputs/scannet/ndf_generalization_v1/eval_heldout_v1"


def process_cfg_file(cfg):
    def process_value(value):
        if isinstance(value, str) and value.startswith("CFG:"):
            return merge_cfg(INF / value.split(":")[-1], OmegaConf.create())
        return value

    if isinstance(cfg, (int, float)):
        return cfg
    if isinstance(cfg, str):
        return process_value(cfg)
    if isinstance(cfg, (list, ListConfig)):
        return ListConfig([process_cfg_file(item) for item in cfg])
    if isinstance(cfg, (dict, DictConfig)):
        container = OmegaConf.to_container(DictConfig(cfg), resolve=False)
        for key, value in container.items():
            container[key] = process_cfg_file(value)
        return DictConfig(container)
    raise ValueError(f"Unsupported cfg value type: {type(cfg)}")


def merge_cfg(cfg_file: Path, cfg):
    current = OmegaConf.load(cfg_file)
    current = process_cfg_file(current)
    if "__include__" in current:
        for included in current.__include__:
            cfg = merge_cfg(INF / included, cfg)
        del current.__include__
    return OmegaConf.merge(cfg, current)


def load_pipeline_cfg(args: argparse.Namespace):
    OmegaConf.clear_resolvers()
    OmegaConf.register_new_resolver("multiply", lambda x, y: x * y)
    cfg = merge_cfg(INF / "training/exp_configs/exps/infinidepth_depthsensor.yaml", OmegaConf.create())
    cfg.model.pipeline.config.prompt_consistency_query_limit = 0
    cfg.model.pipeline.config.overlap_consistency_weight = 0.0
    OmegaConf.resolve(cfg)
    return cfg.model.pipeline


def load_checkpoint_into_pipeline(pipeline, ckpt_path: Path) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    stripped = {}
    for key, value in state.items():
        if key.startswith("pipeline."):
            stripped[key[len("pipeline."):]] = value
        else:
            stripped[key] = value
    missing, unexpected = pipeline.load_state_dict(stripped, strict=False)
    print(f"[INFO] loaded {ckpt_path} missing={len(missing)} unexpected={len(unexpected)}", flush=True)


def move_to_device(value: Any, device: torch.device):
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [move_to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(v, device) for v in value)
    return value


def metric_row(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict[str, float] | None:
    valid = mask & np.isfinite(pred) & np.isfinite(gt) & (gt > 1e-3) & (pred > 1e-3)
    count = int(valid.sum())
    if count <= 0:
        return None
    p = pred[valid].astype(np.float64)
    g = gt[valid].astype(np.float64)
    abs_err = np.abs(p - g)
    ratio = np.maximum(p / g, g / p)
    return {
        "pixels": count,
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
        "absrel": float((abs_err / g).mean()),
        "inv_mae": float(np.abs((1.0 / p) - (1.0 / g)).mean()),
        "delta_1p05": float((ratio < 1.05).mean()),
        "delta_1p10": float((ratio < 1.10).mean()),
        "delta_1p25": float((ratio < 1.25).mean()),
    }


def aggregate(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {}
    out = {"frames": len(rows), "pixels": int(sum(int(r["pixels"]) for r in rows))}
    for key in ("mae", "rmse", "absrel", "inv_mae", "delta_1p05", "delta_1p10", "delta_1p25"):
        weights = np.asarray([r["pixels"] for r in rows], dtype=np.float64)
        vals = np.asarray([r[key] for r in rows], dtype=np.float64)
        out[key] = float((vals * weights).sum() / max(weights.sum(), 1.0))
        out[f"{key}_frame_mean"] = float(vals.mean())
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate InfiniDepth checkpoints on ScanNet heldout or observed masks.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--frames-jsonl", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--heldout-summary", type=Path, default=DEFAULT_HELDOUT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--commonspace", type=Path, default=DEFAULT_COMMON)
    parser.add_argument("--scene-ids", nargs="*", default=None)
    parser.add_argument("--max-scenes", type=int, default=1)
    parser.add_argument("--max-frames-per-scene", type=int, default=10)
    parser.add_argument("--max-eval-frames", type=int, default=2)
    parser.add_argument("--valid-floor", type=float, default=0.70)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--prompt-points", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=20260612)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--metric-mask",
        choices=("heldout", "observed", "valid"),
        default="heldout",
        help="Region used for metrics: heldout mask, non-heldout observed target mask, or native valid depth mask.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.ckpt = args.ckpt if args.ckpt.is_absolute() else (ROOT / args.ckpt).resolve()
    args.frames_jsonl = args.frames_jsonl if args.frames_jsonl.is_absolute() else (ROOT / args.frames_jsonl).resolve()
    args.heldout_summary = args.heldout_summary if args.heldout_summary.is_absolute() else (ROOT / args.heldout_summary).resolve()
    args.outdir = args.outdir if args.outdir.is_absolute() else (ROOT / args.outdir).resolve()
    args.commonspace = args.commonspace if args.commonspace.is_absolute() else (ROOT / args.commonspace).resolve()
    sys.path.insert(0, str(INF))
    os.environ.setdefault("workspace", str(args.outdir / "workspace"))
    os.environ.setdefault("commonspace", str(args.commonspace))
    os.environ.setdefault("PYTHONPATH", str(INF))
    os.chdir(INF)

    from training.dataset.depth_estimation.scannet_ndf import Dataset

    args.outdir.mkdir(parents=True, exist_ok=True)
    run_dir = args.outdir / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    pipeline_cfg = load_pipeline_cfg(args)
    print("[INFO] instantiating pipeline", flush=True)
    pipeline = hydra.utils.instantiate(pipeline_cfg, _recursive_=False)
    load_checkpoint_into_pipeline(pipeline, args.ckpt)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    pipeline.to(device)
    pipeline.eval()

    scene_ids = args.scene_ids
    if scene_ids is None:
        summary = json.loads(args.heldout_summary.read_text(encoding="utf-8"))
        scene_ids = [scene["scene_id"] for scene in summary.get("scenes", [])[: args.max_scenes]]

    dataset = Dataset(
        dataset_name="scannet_ndf_eval",
        split="val",
        num_files=0,
        frames_jsonl=str(args.frames_jsonl),
        heldout_summary_path=str(args.heldout_summary),
        scene_ids=scene_ids,
        max_frames_per_scene=args.max_frames_per_scene,
        valid_floor=args.valid_floor,
        heldout_exclude_from_prompt=True,
        heldout_exclude_from_target=True,
        mask_transfer_enabled=False,
        seed=args.seed,
        transforms=[
            {
                "_target_": "training.dataset.depth_estimation.transform.Crop_Resize",
                "height": args.height,
                "width": args.width,
                "resize_prompt": True,
                "resize_target": True,
            },
            {
                "_target_": "training.dataset.depth_estimation.transform.RapidSampleQueryPairs",
                "sample_q": None,
                "geometry_type": "disparity",
                "split": "val",
            },
            {"_target_": "training.dataset.depth_estimation.transform.PrepareForNet"},
            {
                "_target_": "training.dataset.depth_estimation.transform.RandomSample",
                "pts_num": args.prompt_points,
                "deterministic": True,
                "seed": args.seed,
            },
        ],
    )

    rows = []
    checked = 0
    for idx in range(len(dataset)):
        if checked >= args.max_eval_frames:
            break
        sample = dataset[idx]
        heldout = np.squeeze(sample["heldout_mask"]).astype(bool)
        if args.metric_mask == "heldout" and int(heldout.sum()) <= 0:
            continue
        batch = default_collate([sample])
        batch = move_to_device(batch, device)
        with torch.no_grad(), torch.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
            output = pipeline.forward_test(batch)
        pred = output["depth"][0, 0].float().detach().cpu().numpy()
        gt = batch["depth"][0, 0].float().detach().cpu().numpy()
        hmask = batch["heldout_mask"][0, 0].detach().cpu().numpy().astype(bool)
        if args.metric_mask == "heldout":
            eval_mask = hmask
        elif args.metric_mask == "observed":
            eval_mask = batch["mask"][0, 0].detach().cpu().numpy().astype(bool)
        else:
            eval_mask = batch["source_mask"][0, 0].detach().cpu().numpy().astype(bool)
        row = metric_row(pred, gt, eval_mask)
        if row is None:
            continue
        row.update(
            {
                "index": idx,
                "scene_id": sample["scene_id"],
                "frame_id": int(sample["frame_id"][0]),
                "heldout_pixels": int(hmask.sum()),
                "metric_mask": args.metric_mask,
                "metric_pixels": int(eval_mask.sum()),
            }
        )
        rows.append(row)
        checked += 1
        print(
            f"[INFO] {row['scene_id']} frame={row['frame_id']} pixels={row['pixels']} mae={row['mae']:.4f} absrel={row['absrel']:.4f}",
            flush=True,
        )

    csv_path = run_dir / "per_frame_metrics.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        "name": args.name,
        "checkpoint": str(args.ckpt),
        "frames_jsonl": str(args.frames_jsonl),
        "heldout_summary": str(args.heldout_summary),
        "scene_ids": scene_ids,
        "max_eval_frames": args.max_eval_frames,
        "metric_mask": args.metric_mask,
        "per_frame_csv": str(csv_path),
        "aggregate": aggregate(rows),
        "rows": rows,
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary["aggregate"], indent=2, sort_keys=True), flush=True)
    print(f"[INFO] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
