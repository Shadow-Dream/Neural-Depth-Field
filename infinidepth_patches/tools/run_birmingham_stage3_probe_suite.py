#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path


REPO = Path("/data/data_jyz/uav/third_party/InfiniDepth")
ROOT = Path("/data/data_jyz/uav/generation_workspace")
PYTHON = Path("/data/clawdex-cityrepair/envs/infinidepth-py310/bin/python")
PRETRAINED_CKPT = REPO / "checkpoints/depth/infinidepth_depthsensor.ckpt"
CFG = "training/exp_configs/exps/infinidepth_depthsensor.yaml"
FIXED_CONSISTENCY_CFG = (
    "training/exp_configs/components/data/train/"
    "infinidepth_train_birmingham_stage3_fixed_consistency_overfit_ft.yaml"
)
HELDOUT_CFG = (
    "training/exp_configs/components/data/train/"
    "infinidepth_train_birmingham_stage2_heldout_ft.yaml"
)
TASK = "infinidepth_depthsensor"
PROBE_ROOT = ROOT / "outputs/birmingham/stage3/29_infinidepth_fixed_overfit_and_trick_smoke_v1"
WORKSPACE = PROBE_ROOT / "workspace"
COMMONSPACE = ROOT / "outputs/birmingham/stage3/infinidepth_depthsensor_finetune_probe_v1/commonspace"


TRICKS = {
    "full_finetune": {
        "description": "Baseline full fine-tune using the config's default LR table.",
        "overrides": [],
    },
    "head_only": {
        "description": "Freeze DINO backbone; train implicit head, prompt model, and basic encoder.",
        "overrides": [
            "model.lr_table.default_lr=0.0001",
            "model.lr_table.else_table.pretrained=0",
        ],
    },
    "prompt_only": {
        "description": "Train only DepthSensor prompt_model; freeze DINO, basic encoder, and implicit head.",
        "overrides": [
            "model.lr_table.default_lr=0",
            "model.lr_table.prefix_table.prompt_model=0.0001",
            "model.lr_table.else_table.pretrained=0",
        ],
    },
    "head_basic_only": {
        "description": "Train implicit head plus basic encoder; freeze DINO and prompt_model.",
        "overrides": [
            "model.lr_table.default_lr=0",
            "model.lr_table.prefix_table.depth_implicit_head=0.0001",
            "model.lr_table.prefix_table.basic_encoder=0.0001",
            "model.lr_table.else_table.pretrained=0",
        ],
    },
    "dino_last2_head": {
        "description": "Train head/basic/prompt plus the last two DINO blocks with explicit trainable substrings.",
        "overrides": [
            "model.lr_table.default_lr=0.00005",
            "model.parameter_strategy.freeze_all=true",
            "model.parameter_strategy.trainable_substrings=[depth_implicit_head,basic_encoder,prompt_model,pretrained.blocks.22,pretrained.blocks.23]",
        ],
    },
    "lora_qkv_smoke": {
        "description": "Inject LoRA into the first matched DINO qkv Linear modules; train only LoRA weights.",
        "overrides": [
            "model.lr_table.default_lr=0.0002",
            "model.parameter_strategy.freeze_all=true",
            "model.parameter_strategy.lora.enabled=true",
            "model.parameter_strategy.lora.rank=4",
            "model.parameter_strategy.lora.alpha=8",
            "model.parameter_strategy.lora.dropout=0.0",
            "model.parameter_strategy.lora.freeze_base=true",
            "model.parameter_strategy.lora.train_only_lora=true",
            "model.parameter_strategy.lora.max_modules=2",
            "model.parameter_strategy.lora.target_substrings=[pretrained.blocks.22.attn.qkv,pretrained.blocks.23.attn.qkv]",
        ],
    },
}


def run_cmd(cmd: list[str], *, gpu: str, dry_run: bool = False) -> None:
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


def base_args(exp_name: str, data_cfg: str, ckpt_path: Path, *, entry: str | None = None) -> list[str]:
    args = [str(PYTHON), "main.py"]
    if entry is not None:
        args.extend(["--entry", entry])
    args.extend(
        [
            "--cfg_file",
            CFG,
            "--include",
            data_cfg,
            f"exp_name={exp_name}",
            f"ckpt_path={ckpt_path}",
            "resume_training=false",
            "confirm_delete_previous_dir=true",
            "finetune_only=true",
            "pl_trainer.devices=1",
            "pl_trainer.strategy=auto",
            "pl_trainer.num_sanity_val_steps=0",
            "model.save_vis_depth=false",
            "model.compute_abs_metric=true",
            "model.compute_rel_metric=false",
            "model.save_metrics=true",
            "model.save_orig_pred=false",
        ]
    )
    return args


def val_args(exp_name: str, data_cfg: str, ckpt_path: Path, *, batches: int) -> list[str]:
    return [
        *base_args(exp_name, data_cfg, ckpt_path, entry="val"),
        f"pl_trainer.limit_val_batches={int(batches)}",
    ]


def train_args(exp_name: str, data_cfg: str, *, steps: int, val_batches: int, extra: list[str]) -> list[str]:
    return [
        *base_args(exp_name, data_cfg, PRETRAINED_CKPT),
        "pl_trainer.max_epochs=1",
        f"pl_trainer.limit_train_batches={int(steps)}",
        f"pl_trainer.limit_val_batches={int(val_batches)}",
        "pl_trainer.log_every_n_steps=1",
        "callbacks.model_checkpoint.every_n_epochs=1",
        "callbacks.model_checkpoint.save_last=true",
        "model.scheduler_cfg=null",
        *extra,
    ]


def read_metrics(exp_name: str) -> dict:
    path = output_dir(exp_name) / "results/default/metrics/metrics.json"
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open() as f:
        return json.load(f)


def fixed_lr_tag(lr: float) -> str:
    if abs(float(lr) - 0.0001) < 1e-12:
        return ""
    return "_lr" + f"{float(lr):.0e}".replace("+", "")


def fixed_consistency_extra(lr: float) -> list[str]:
    return [
        f"model.lr_table.default_lr={float(lr):.8g}",
        "model.lr_table.else_table.pretrained=0",
        "model.pipeline.config.loss_cfg.hidden_weight=1",
        "model.pipeline.config.loss_cfg.visible_weight=1",
        "model.pipeline.config.loss_cfg.prompt_weight=1",
        "model.pipeline.config.prompt_consistency_query_limit=0",
    ]


def ensure_fixed_consistency(args: argparse.Namespace) -> dict:
    baseline_exp = "fixed_consistency_pretrained_prompt1500_v1"
    tag = fixed_lr_tag(args.fixed_lr)
    train_exp = f"fixed_consistency_overfit_prompt1500_s{args.overfit_steps}{tag}_v1"
    eval_exp = f"fixed_consistency_overfit_prompt1500_s{args.overfit_steps}{tag}_eval_v1"

    baseline_metrics = output_dir(baseline_exp) / "results/default/metrics/metrics.json"
    if not baseline_metrics.exists():
        run_cmd(
            val_args(baseline_exp, FIXED_CONSISTENCY_CFG, PRETRAINED_CKPT, batches=args.eval_batches),
            gpu=args.gpu,
            dry_run=args.dry_run,
        )

    ckpt = output_dir(train_exp) / "checkpoints/last.ckpt"
    if not ckpt.exists():
        run_cmd(
            train_args(
                train_exp,
                FIXED_CONSISTENCY_CFG,
                steps=args.overfit_steps,
                val_batches=args.eval_batches,
                extra=fixed_consistency_extra(args.fixed_lr),
            ),
            gpu=args.gpu,
            dry_run=args.dry_run,
        )

    if not args.dry_run and ckpt.exists():
        eval_metrics = output_dir(eval_exp) / "results/default/metrics/metrics.json"
        if not eval_metrics.exists():
            run_cmd(
                val_args(eval_exp, FIXED_CONSISTENCY_CFG, ckpt, batches=args.eval_batches),
                gpu=args.gpu,
                dry_run=False,
            )

    if args.dry_run:
        return {"mode": "fixed_consistency", "dry_run": True}
    return {
        "mode": "fixed_consistency",
        "name": "prompt1500_single",
        "fixed_lr": float(args.fixed_lr),
        "baseline_exp": baseline_exp,
        "train_exp": train_exp,
        "eval_exp": eval_exp,
        "baseline": read_metrics(baseline_exp),
        "after": read_metrics(eval_exp),
    }


def ensure_fixed_consistency_curve(args: argparse.Namespace) -> dict:
    steps_list = sorted({int(step) for step in args.fixed_curve_steps if int(step) > 0})
    eval_batches = int(args.eval_batches)
    baseline_exp = f"fixed_consistency_curve_pretrained_prompt1500_e{eval_batches}_v1"
    tag = fixed_lr_tag(args.fixed_lr)
    baseline_metrics = output_dir(baseline_exp) / "results/default/metrics/metrics.json"
    if not baseline_metrics.exists():
        run_cmd(
            val_args(baseline_exp, FIXED_CONSISTENCY_CFG, PRETRAINED_CKPT, batches=eval_batches),
            gpu=args.gpu,
            dry_run=args.dry_run,
        )

    points = []
    if not args.dry_run:
        points.append({"steps": 0, "exp": baseline_exp, "metrics": read_metrics(baseline_exp)})

    for steps in steps_list:
        train_exp = f"fixed_consistency_curve_prompt1500_s{steps}_e{eval_batches}{tag}_v1"
        eval_exp = f"fixed_consistency_curve_prompt1500_s{steps}_e{eval_batches}{tag}_eval_v1"
        ckpt = output_dir(train_exp) / "checkpoints/last.ckpt"
        if not ckpt.exists():
            run_cmd(
                train_args(
                    train_exp,
                    FIXED_CONSISTENCY_CFG,
                    steps=steps,
                    val_batches=eval_batches,
                    extra=fixed_consistency_extra(args.fixed_lr),
                ),
                gpu=args.gpu,
                dry_run=args.dry_run,
            )
        if not args.dry_run and ckpt.exists():
            eval_metrics = output_dir(eval_exp) / "results/default/metrics/metrics.json"
            if not eval_metrics.exists():
                run_cmd(
                    val_args(eval_exp, FIXED_CONSISTENCY_CFG, ckpt, batches=eval_batches),
                    gpu=args.gpu,
                    dry_run=False,
                )
            points.append({"steps": steps, "train_exp": train_exp, "eval_exp": eval_exp, "metrics": read_metrics(eval_exp)})

    if args.dry_run:
        return {"mode": "fixed_consistency_curve", "name": "prompt1500_all_fixed_windows", "dry_run": True}
    return {
        "mode": "fixed_consistency_curve",
        "name": "prompt1500_all_fixed_windows",
        "eval_batches": eval_batches,
        "fixed_windows": 381,
        "fixed_lr": float(args.fixed_lr),
        "points": points,
    }


def ensure_trick_smoke(args: argparse.Namespace, name: str) -> dict:
    if name not in TRICKS:
        raise ValueError(f"Unknown trick {name}; options: {sorted(TRICKS)}")
    cfg = TRICKS[name]
    exp = f"trick_smoke_{name}_s{args.smoke_steps}_v1"
    ckpt = output_dir(exp) / "checkpoints/last.ckpt"
    if not ckpt.exists():
        run_cmd(
            train_args(
                exp,
                HELDOUT_CFG,
                steps=args.smoke_steps,
                val_batches=args.smoke_val_batches,
                extra=[
                    "model.pipeline.config.loss_cfg.hidden_weight=2",
                    "model.pipeline.config.loss_cfg.visible_weight=1",
                    "model.pipeline.config.loss_cfg.prompt_weight=1",
                    "model.pipeline.config.prompt_consistency_query_limit=0",
                    *cfg["overrides"],
                ],
            ),
            gpu=args.gpu,
            dry_run=args.dry_run,
        )
    if args.dry_run:
        return {"mode": "trick_smoke", "name": name, "dry_run": True, "description": cfg["description"]}
    metrics = read_metrics(exp)
    return {"mode": "trick_smoke", "name": name, "exp": exp, "description": cfg["description"], "metrics": metrics}


def write_summary(rows: list[dict]) -> None:
    PROBE_ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = PROBE_ROOT / "summary.json"
    def summary_key(row: dict) -> tuple:
        return (
            row.get("mode"),
            row.get("name") or row.get("train_exp") or row.get("baseline_exp"),
            row.get("fixed_lr"),
            row.get("exp") or row.get("eval_exp") or row.get("baseline_exp"),
        )
    if summary_path.exists():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        merged = {
            summary_key(row): row
            for row in existing
        }
        for row in rows:
            merged[summary_key(row)] = row
        rows = list(merged.values())
    with (PROBE_ROOT / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    flat_rows = []
    for row in rows:
        flat = {k: v for k, v in row.items() if not isinstance(v, dict)}
        for section in ("baseline", "after", "metrics"):
            if section in row:
                for key, value in row[section].items():
                    flat[f"{section}.{key}"] = value
        flat_rows.append(flat)
    keys = sorted({k for row in flat_rows for k in row})
    with (PROBE_ROOT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(flat_rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="3")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-fixed-consistency", action="store_true")
    parser.add_argument("--tricks", nargs="*", default=["head_only", "prompt_only", "head_basic_only", "lora_qkv_smoke"])
    parser.add_argument("--overfit-steps", type=int, default=20)
    parser.add_argument("--fixed-curve-steps", nargs="*", type=int, default=None)
    parser.add_argument("--fixed-lr", type=float, default=0.0001)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--smoke-steps", type=int, default=2)
    parser.add_argument("--smoke-val-batches", type=int, default=1)
    args = parser.parse_args()

    rows = []
    if not args.skip_fixed_consistency:
        if args.fixed_curve_steps is None:
            rows.append(ensure_fixed_consistency(args))
        else:
            rows.append(ensure_fixed_consistency_curve(args))
    for trick in args.tricks:
        rows.append(ensure_trick_smoke(args, trick))
    if not args.dry_run:
        write_summary(rows)
        print(json.dumps(rows, indent=2), flush=True)
        print(f"summary={PROBE_ROOT / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
