#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


REPO = Path("/data/data_jyz/uav/third_party/InfiniDepth")
WORKSPACE = Path(
    "/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/"
    "infinidepth_depthsensor_finetune_probe_v1/workspace"
)
COMMONSPACE = Path(
    "/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/"
    "infinidepth_depthsensor_finetune_probe_v1/commonspace"
)
PYTHON = Path("/data/clawdex-cityrepair/envs/infinidepth-py310/bin/python")
PRETRAINED_CKPT = Path("/data/data_jyz/uav/third_party/InfiniDepth/checkpoints/depth/infinidepth_depthsensor.ckpt")
CFG = "training/exp_configs/exps/infinidepth_depthsensor.yaml"
DATA_CFG = "training/exp_configs/components/data/train/infinidepth_train_birmingham_stage2_heldout_ft.yaml"
TASK = "infinidepth_depthsensor"
SWEEP_ROOT = Path(
    "/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/"
    "19_infinidepth_ft_bold_sweep_v1"
)


RUNS = [
    {
        "name": "head_lr1e4_hid5_prompt10_s300",
        "steps": 300,
        "default_lr": "0.0001",
        "pretrained_lr": "0",
        "hidden_weight": "5",
        "visible_weight": "1",
        "prompt_weight": "10",
        "prompt_queries": "2500",
        "mask_swap_prob": "0.9",
    },
    {
        "name": "head_lr3e4_hid10_prompt30_s300",
        "steps": 300,
        "default_lr": "0.0003",
        "pretrained_lr": "0",
        "hidden_weight": "10",
        "visible_weight": "0.5",
        "prompt_weight": "30",
        "prompt_queries": "2500",
        "mask_swap_prob": "1.0",
    },
    {
        "name": "all_lr1e4_dino1e6_hid8_prompt20_s500",
        "steps": 500,
        "default_lr": "0.0001",
        "pretrained_lr": "0.000001",
        "hidden_weight": "8",
        "visible_weight": "0.5",
        "prompt_weight": "20",
        "prompt_queries": "2500",
        "mask_swap_prob": "1.0",
    },
    {
        "name": "head_lr5e5_hid12_prompt30_s700",
        "steps": 700,
        "default_lr": "0.00005",
        "pretrained_lr": "0",
        "hidden_weight": "12",
        "visible_weight": "0.25",
        "prompt_weight": "30",
        "prompt_queries": "2500",
        "mask_swap_prob": "1.0",
    },
    {
        "name": "all_lr5e5_dino5e6_unweighted_s500",
        "steps": 500,
        "default_lr": "0.00005",
        "pretrained_lr": "0.000005",
        "hidden_weight": "1",
        "visible_weight": "1",
        "prompt_weight": "1",
        "prompt_queries": "0",
        "mask_swap_prob": "0.75",
    },
    {
        "name": "head_lr2e5_hid2_no_promptq_s700",
        "steps": 700,
        "default_lr": "0.00002",
        "pretrained_lr": "0",
        "hidden_weight": "2",
        "visible_weight": "1",
        "prompt_weight": "1",
        "prompt_queries": "0",
        "mask_swap_prob": "0.75",
    },
    {
        "name": "all_lr2e5_dino1e6_hid2_no_promptq_s1000",
        "steps": 1000,
        "default_lr": "0.00002",
        "pretrained_lr": "0.000001",
        "hidden_weight": "2",
        "visible_weight": "1",
        "prompt_weight": "1",
        "prompt_queries": "0",
        "mask_swap_prob": "0.75",
    },
]


def run_cmd(cmd: list[str], gpu: str, dry_run: bool = False) -> None:
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("CONDA_PREFIX", None)
    env.pop("CONDA_DEFAULT_ENV", None)
    env["workspace"] = str(WORKSPACE)
    env["commonspace"] = str(COMMONSPACE)
    env["PYTHONPATH"] = str(REPO)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print(" ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=REPO, env=env, check=True)


def output_dir(exp_name: str) -> Path:
    return WORKSPACE / "outputs" / TASK / exp_name


def train_exp_name(run: dict) -> str:
    return f"birmingham_bold_{run['name']}"


def eval_exp_name(name: str) -> str:
    return f"birmingham_bold_eval_{name}"


def base_args(exp_name: str, ckpt_path: Path, entry: str | None = None) -> list[str]:
    args = [
        str(PYTHON),
        "main.py",
    ]
    if entry is not None:
        args.extend(["--entry", entry])
    args.extend([
        "--cfg_file",
        CFG,
        "--include",
        DATA_CFG,
        f"exp_name={exp_name}",
        f"ckpt_path={ckpt_path}",
        "resume_training=false",
        "confirm_delete_previous_dir=true",
        "finetune_only=true",
        "pl_trainer.devices=1",
        "pl_trainer.strategy=auto",
        "model.save_vis_depth=false",
        "model.compute_abs_metric=true",
        "model.compute_rel_metric=false",
    ])
    return args


def train_args(run: dict) -> list[str]:
    exp = train_exp_name(run)
    return [
        *base_args(exp, PRETRAINED_CKPT),
        "pl_trainer.max_epochs=1",
        f"pl_trainer.limit_train_batches={run['steps']}",
        "pl_trainer.limit_val_batches=8",
        "pl_trainer.log_every_n_steps=10",
        "callbacks.model_checkpoint.every_n_epochs=1",
        "callbacks.model_checkpoint.save_last=true",
        "model.save_orig_pred=false",
        "model.save_metrics=true",
        "model.scheduler_cfg=null",
        f"model.lr_table.default_lr={run['default_lr']}",
        f"model.lr_table.else_table.pretrained={run['pretrained_lr']}",
        f"model.pipeline.config.loss_cfg.hidden_weight={run['hidden_weight']}",
        f"model.pipeline.config.loss_cfg.visible_weight={run['visible_weight']}",
        f"model.pipeline.config.loss_cfg.prompt_weight={run['prompt_weight']}",
        f"model.pipeline.config.prompt_consistency_query_limit={run['prompt_queries']}",
    ]


def val_args(eval_name: str, ckpt_path: Path) -> list[str]:
    return [
        *base_args(eval_name, ckpt_path, entry="val"),
        "pl_trainer.limit_val_batches=32",
        "model.save_orig_pred=true",
        "model.save_metrics=true",
    ]


def ensure_baseline(gpu: str, dry_run: bool) -> None:
    exp = eval_exp_name("pretrained_fixed")
    marker = output_dir(exp) / "results" / "default" / "metrics" / "metrics.json"
    if marker.exists():
        print(f"skip baseline eval: {marker}", flush=True)
        return
    run_cmd(val_args(exp, PRETRAINED_CKPT), gpu=gpu, dry_run=dry_run)


def ensure_run(run: dict, gpu: str, dry_run: bool) -> None:
    train_exp = train_exp_name(run)
    ckpt = output_dir(train_exp) / "checkpoints" / "last.ckpt"
    if not ckpt.exists():
        run_cmd(train_args(run), gpu=gpu, dry_run=dry_run)
    else:
        print(f"skip train: {ckpt}", flush=True)
    eval_exp = eval_exp_name(run["name"])
    marker = output_dir(eval_exp) / "results" / "default" / "metrics" / "metrics.json"
    if not marker.exists():
        run_cmd(val_args(eval_exp, ckpt), gpu=gpu, dry_run=dry_run)
    else:
        print(f"skip eval: {marker}", flush=True)


def _squeeze_mask(z, key: str) -> np.ndarray:
    arr = np.asarray(z[key])
    return np.squeeze(arr) > 0


def _metrics(gt: np.ndarray, pred: np.ndarray, region: np.ndarray) -> dict:
    region = region & np.isfinite(gt) & np.isfinite(pred) & (gt > 0)
    n = int(region.sum())
    if n == 0:
        return {"n": 0, "mae": math.nan, "rmse": math.nan, "absrel": math.nan, "bias": math.nan}
    err = pred[region].astype(np.float64) - gt[region].astype(np.float64)
    ae = np.abs(err)
    return {
        "n": n,
        "mae": float(ae.mean()),
        "rmse": float(np.sqrt((err * err).mean())),
        "absrel": float((ae / gt[region].astype(np.float64)).mean()),
        "bias": float(err.mean()),
    }


def summarize_eval(eval_name: str) -> dict:
    npz_dir = output_dir(eval_name) / "results" / "default" / "orig_npz"
    files = sorted(npz_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no npz files under {npz_dir}")
    regions = {
        "all": lambda z, valid: valid,
        "visible": lambda z, valid: valid & _squeeze_mask(z, "prompt_visible_mask"),
        "hidden": lambda z, valid: valid & _squeeze_mask(z, "prompt_hidden_mask"),
        "sparse_prompt": lambda z, valid: valid & _squeeze_mask(z, "prompt_mask"),
    }
    acc = {name: {"n": 0, "ae": 0.0, "se": 0.0, "absrel": 0.0, "bias": 0.0} for name in regions}
    for path in files:
        z = np.load(path)
        gt = z["ground_truth"]
        pred = z["pred_depth"]
        valid = _squeeze_mask(z, "mask") & (gt > 0) & np.isfinite(gt) & np.isfinite(pred)
        for name, fn in regions.items():
            mask = fn(z, valid)
            m = _metrics(gt, pred, mask)
            if m["n"] == 0:
                continue
            err = pred[mask].astype(np.float64) - gt[mask].astype(np.float64)
            ae = np.abs(err)
            item = acc[name]
            item["n"] += int(mask.sum())
            item["ae"] += float(ae.sum())
            item["se"] += float((err * err).sum())
            item["absrel"] += float((ae / gt[mask].astype(np.float64)).sum())
            item["bias"] += float(err.sum())
    out = {}
    for name, item in acc.items():
        n = item["n"]
        out[name] = {
            "n": n,
            "mae": item["ae"] / n if n else math.nan,
            "rmse": math.sqrt(item["se"] / n) if n else math.nan,
            "absrel": item["absrel"] / n if n else math.nan,
            "bias": item["bias"] / n if n else math.nan,
        }
    return out


def summarize(runs: list[dict]) -> None:
    SWEEP_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    evals = [("pretrained_fixed", None)] + [(run["name"], run) for run in runs]
    for name, run in evals:
        eval_name = eval_exp_name(name)
        summary = summarize_eval(eval_name)
        row = {"name": name, "eval_exp": eval_name}
        if run:
            row.update(run)
        for region, vals in summary.items():
            for metric, value in vals.items():
                row[f"{region}_{metric}"] = value
        rows.append(row)
    with open(SWEEP_ROOT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    fieldnames = sorted({k for row in rows for k in row})
    with open(SWEEP_ROOT / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2), flush=True)
    print(f"saved {SWEEP_ROOT / 'summary.csv'}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="2")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-runs", type=int, default=len(RUNS))
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    runs = RUNS[: args.max_runs]
    if not args.summarize_only:
        ensure_baseline(args.gpu, args.dry_run)
        for run in runs:
            ensure_run(run, args.gpu, args.dry_run)
    if not args.dry_run:
        summarize(runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
