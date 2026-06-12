#!/usr/bin/env python3
"""Prepare the Neural Depth Field paper-release tree.

The GitHub tree contains code, docs, manifests, and small result artifacts.
The Birmingham checkpoint is staged separately for the Hugging Face model
repository; ScanNet checkpoints are omitted from the public artifact upload.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
GITHUB_DIR = ROOT / "release" / "Neural-Depth-Field"
HF_DIR = ROOT / "release" / "NeuralDepthField_hf"


def copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def link_or_copy(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sha256_file(path: Path, block_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def copy_tree_filtered(src: Path, dst: Path, suffixes: tuple[str, ...]) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    for file in sorted(src.rglob("*")):
        if file.is_file() and file.suffix in suffixes and "__pycache__" not in file.parts:
            copy_file(file, dst / file.relative_to(src))


def read_table_md(name: str) -> str:
    path = ROOT / "outputs/scannet/ndf_generalization_v1/paper_tables_20260612" / name
    return path.read_text()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build_github_tree() -> None:
    keep_git = GITHUB_DIR / ".git"
    tmp_git = GITHUB_DIR.parent / ".tmp_neural_depth_field_git"
    if keep_git.exists():
        if tmp_git.exists():
            shutil.rmtree(tmp_git)
        shutil.move(str(keep_git), str(tmp_git))
    reset_dir(GITHUB_DIR)
    if tmp_git.exists():
        shutil.move(str(tmp_git), str(keep_git))

    write_text(
        GITHUB_DIR / ".gitignore",
        "\n".join(
            [
                "__pycache__/",
                "*.pyc",
                ".ipynb_checkpoints/",
                ".DS_Store",
                "outputs/",
                "workspace/",
                "checkpoints/",
                "*.ckpt",
                "*.pt",
                "*.pth",
                "*.npy",
                "*.npz",
                "*.ply",
                "*.las",
                "*.laz",
                "",
            ]
        ),
    )

    copy_tree_filtered(ROOT / "scripts/scannet", GITHUB_DIR / "scripts/scannet", (".py", ".sh", ".md"))
    copy_tree_filtered(ROOT / "scripts/stage1", GITHUB_DIR / "scripts/birmingham/stage1", (".py", ".sh", ".md"))
    copy_tree_filtered(ROOT / "scripts/stage2", GITHUB_DIR / "scripts/birmingham/stage2", (".py", ".sh", ".md"))
    copy_tree_filtered(ROOT / "scripts/stage3", GITHUB_DIR / "scripts/birmingham/stage3", (".py", ".sh", ".md"))
    copy_tree_filtered(ROOT / "scripts/report", GITHUB_DIR / "scripts/report", (".py", ".sh", ".md"))

    docs = [
        "docs/current_mainline.md",
        "docs/CURRENT_RESULTS_INDEX.md",
        "docs/scannet_generalization_plan_20260612.md",
        "docs/scannet_training_evaluation_scheme_20260612.md",
        "docs/scannet_experiment_progress_20260612.md",
        "docs/scannet_experiment_runtime_status_20260612.md",
        "docs/scannet_paper_ready_summary_20260612.md",
        "docs/scannet_completion_audit_20260612.md",
        "method.tex",
    ]
    for doc in docs:
        src = ROOT / doc
        if src.exists():
            copy_file(src, GITHUB_DIR / doc)

    patch_files = [
        "training/dataset/depth_estimation/birmingham_stage2.py",
        "training/dataset/depth_estimation/scannet_ndf.py",
        "training/dataset/depth_estimation/depth_estimation_dataset.py",
        "training/model/depth_estimation/depth_estimation_model.py",
        "training/entrys/train_net.py",
        "training/entrys/validation.py",
        "training/exp_configs/default.yaml",
        "training/exp_configs/exps/infinidepth_depthsensor.yaml",
        "training/utils/callbacks/epoch_checkpoint.py",
        "tools/run_birmingham_ft_sweep.py",
        "tools/run_birmingham_stage3_probe_suite.py",
    ]
    infini_root = Path("/data/data_jyz/uav/third_party/InfiniDepth")
    for file in patch_files:
        src = infini_root / file
        if src.exists():
            copy_file(src, GITHUB_DIR / "infinidepth_patches" / file)

    result_root = ROOT / "outputs/scannet/ndf_generalization_v1"
    copy_tree_filtered(
        result_root / "paper_tables_20260612",
        GITHUB_DIR / "results/scannet/paper_tables_20260612",
        (".csv", ".md", ".tex"),
    )
    copy_tree_filtered(
        result_root / "artifact_manifest_20260612",
        GITHUB_DIR / "results/scannet/artifact_manifest_20260612",
        (".json", ".md"),
    )
    for name in [
        "scene_matched_s20_clean_m2frames_compare",
        "scene_matched_partial2d_s20_m2frames_compare",
        "scene_matched_observed_partial2d_s20_m2frames_compare",
        "scene_matched_s20_consistency_w005_compare",
    ]:
        src = result_root / "eval_heldout_v1" / name / "summary.csv"
        if src.exists():
            copy_file(src, GITHUB_DIR / "results/scannet/eval_summaries" / f"{name}.csv")

    bham_figures = [
        "outputs/birmingham/report_figures/stage2_report_artifacts_v1/figures/01_global_raw_vs_completed.png",
        "outputs/birmingham/report_figures/sliding_vs_hard_2048_v1/crops/sliding_completed/sample00_srcwin0327_r09216_11264_c08448_10496_sliding_completed_2048.png",
        "outputs/birmingham/report_figures/sliding_vs_hard_2048_v1/crops/original/sample00_srcwin0327_r09216_11264_c08448_10496_original_raw_2048.png",
        "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/review/completed_height_preview_1_8.png",
        "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/summary.json",
    ]
    for item in bham_figures:
        src = ROOT / item
        if src.exists():
            copy_file(src, GITHUB_DIR / "results/birmingham" / Path(item).name)

    write_text(
        GITHUB_DIR / "requirements-release.txt",
        "\n".join(
            [
                "torch>=2.5",
                "torchvision",
                "pytorch-lightning>=2.6",
                "hydra-core>=1.3",
                "omegaconf>=2.3",
                "numpy>=1.26",
                "opencv-python>=4.11",
                "pillow>=12.0",
                "scikit-learn>=1.8",
                "tqdm",
                "huggingface_hub",
                "",
            ]
        ),
    )

    write_text(GITHUB_DIR / "README.md", github_readme())


def selected_scannet_checkpoints() -> list[tuple[str, Path]]:
    runs = [
        (
            "scannet/masked_only_all_view_s20_e2",
            ROOT / "outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_clean_v1/workspace/outputs/infinidepth_depthsensor",
        ),
        (
            "scannet/partial_view_s20_e2",
            ROOT / "outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_partial2d_s20_e2_v1/workspace/outputs/infinidepth_depthsensor",
        ),
        (
            "scannet/consistency_w005_all_view_s20_e2",
            ROOT / "outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_consistency_s20_e2_w005_clean_v1/workspace/outputs/infinidepth_depthsensor",
        ),
    ]
    out: list[tuple[str, Path]] = []
    for prefix, root in runs:
        for ckpt in sorted(root.glob("M2_scene*/checkpoints/last.ckpt")):
            scene = ckpt.parts[-3]
            out.append((f"checkpoints/{prefix}/{scene}_last.ckpt", ckpt))
    return out


def build_hf_tree() -> None:
    reset_dir(HF_DIR)

    hf_items: list[tuple[str, Path, bool]] = [
        (
            "checkpoints/birmingham/d2_overlap_consistency_epoch015.ckpt",
            ROOT
            / "outputs/birmingham/stage3/model_d2_overlap_consistency_checkpoint_v1/workspace/outputs/infinidepth_depthsensor/D2_b1_epoch035_overlap_consistency_w005_e15/selected_epoch_checkpoints/epoch015.ckpt",
            True,
        ),
        (
            "results/birmingham/completed_depth/stage3_d2_fixed_window_completed_depth_m.npy",
            ROOT
            / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/depth/stage3_d2_fixed_window_completed_depth_m.npy",
            True,
        ),
        (
            "results/birmingham/completed_height/stage3_d2_fixed_window_completed_height_m.npy",
            ROOT
            / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/height/stage3_d2_fixed_window_completed_height_m.npy",
            True,
        ),
        (
            "results/birmingham/completed_rgb/rgb_canvas.png",
            ROOT / "outputs/birmingham/stage2/develop/final_center_only_mainline_complete_v1/canvas/rgb_canvas.png",
            True,
        ),
        (
            "results/birmingham/summary/stage3_d2_completion_summary.json",
            ROOT / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/summary.json",
            False,
        ),
        (
            "results/birmingham/previews/completed_height_preview_1_8.png",
            ROOT
            / "outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/review/completed_height_preview_1_8.png",
            False,
        ),
    ]
    for dst_rel, src in selected_scannet_checkpoints():
        hf_items.append((dst_rel, src, True))

    manifest = []
    for dst_rel, src, checksum in hf_items:
        dst = HF_DIR / dst_rel
        link_or_copy(src, dst)
        entry = {
            "path": dst_rel,
            "source": rel(src),
            "bytes": src.stat().st_size,
        }
        if checksum:
            entry["sha256"] = sha256_file(src)
        manifest.append(entry)

    small_dirs = [
        (
            ROOT / "outputs/scannet/ndf_generalization_v1/paper_tables_20260612",
            HF_DIR / "results/scannet/paper_tables_20260612",
            (".csv", ".md", ".tex"),
        ),
        (
            ROOT / "outputs/scannet/ndf_generalization_v1/artifact_manifest_20260612",
            HF_DIR / "results/scannet/artifact_manifest_20260612",
            (".json", ".md"),
        ),
        (
            ROOT / "outputs/scannet/ndf_generalization_v1/masks_3d/heldout3d_s20_f50_candidate_v1",
            HF_DIR / "data/scannet/masks_3d/heldout3d_s20_f50_candidate_v1",
            (".json", ".png"),
        ),
        (
            ROOT / "outputs/scannet/ndf_generalization_v1/masks_partial2d/partial2d_s20_f50_candidate_v1",
            HF_DIR / "data/scannet/masks_partial2d/partial2d_s20_f50_candidate_v1",
            (".json", ".png"),
        ),
    ]
    for src_dir, dst_dir, suffixes in small_dirs:
        if src_dir.exists():
            copy_tree_filtered(src_dir, dst_dir, suffixes)

    write_text(HF_DIR / "release_manifest.json", json.dumps(manifest, indent=2))
    write_text(HF_DIR / "README.md", hf_readme(manifest))


def github_readme() -> str:
    table1 = read_table_md("table1_all_view_3d_heldout_main.md")
    table2 = read_table_md("table2_partial_view_2d_heldout.md")
    table4 = read_table_md("table4_consistency_ablation.md")
    return f"""# Depth Estimators Are Implicit Neural Fields for 3D Scene Geometry Inpainting and Reconstruction

Code release for **Depth Estimators Are Implicit Neural Fields for 3D Scene Geometry Inpainting and Reconstruction**.

This repository contains the paper-release scripts for:

- Birmingham satellite RGB-D inpainting and InfiniDepth finetuning;
- ScanNet cross-dataset generalization with all-view 3D heldout masks and partial-view 2D heldout masks;
- evaluation tables, manifests, and lightweight result previews.

The Birmingham finetuned checkpoint is hosted on Hugging Face:

```bash
huggingface-cli download Behavia/NeuralDepthField \
  checkpoints/birmingham/d2_overlap_consistency_epoch015.ckpt \
  --local-dir checkpoints_and_results
```

ScanNet checkpoints are intentionally not uploaded because the per-scene finetunes are tens of GB even for a single protocol. The release keeps the ScanNet preprocessing, training, evaluation scripts, and paper tables in GitHub.

## Repository Layout

```text
scripts/birmingham/       Birmingham stage-1/2/3 preprocessing, completion, and export scripts
scripts/scannet/          ScanNet manifest, mask, evaluation, table, and artifact scripts
scripts/report/           Figure/table helper scripts
infinidepth_patches/      Files to overlay onto the InfiniDepth codebase
docs/                     Experiment design, runtime notes, and paper-ready summaries
results/                  Small tables, summaries, and preview figures
```

## Environment

The experiments use InfiniDepth plus the release overlay in this repository.

```bash
git clone https://github.com/Shadow-Dream/Neural-Depth-Field.git
cd Neural-Depth-Field

# Clone or place the InfiniDepth codebase next to this repo.
git clone <INFINIDEPTH_REPO_URL> third_party/InfiniDepth
rsync -a infinidepth_patches/ third_party/InfiniDepth/

conda create -n ndf python=3.12 -y
conda activate ndf

# Use a CUDA build that matches your machine. The Pro 6000 runs used cu128.
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
pip install -r third_party/InfiniDepth/requirements.txt
pip install -r requirements-release.txt

export INFINIDEPTH_ROOT=$PWD/third_party/InfiniDepth
export PYTHONPATH=$INFINIDEPTH_ROOT:$PWD
```

Validated training environments:

- Local smoke machine: Python `/data/clawdex-cityrepair/envs/infinidepth-py310/bin/python`, PyTorch `2.5.1+cu121`, RTX 4090.
- Pro 6000 training machine: Python `/data/data_jyz/uav/envs/infinidepth-py312-cu128/bin/python`, PyTorch `2.11.0+cu128`, RTX PRO 6000 Blackwell.

The Pro 6000 environment is the canonical environment for the Birmingham checkpoint and ScanNet finetuning runs. Prefer independent single-GPU jobs on available GPUs when collecting per-scene ScanNet experiments.

## Birmingham Result

The Birmingham release checkpoint is:

```text
checkpoints/birmingham/d2_overlap_consistency_epoch015.ckpt
```

It is the InfiniDepth depth-sensor model finetuned on Birmingham satellite RGB-D windows with overlap consistency. The key Birmingham depth-completion results are height MAE in meters; lower is better.

| Evaluation protocol | Baseline MAE | Released checkpoint MAE | Reduction |
| --- | ---: | ---: | ---: |
| Structured missing-region masks | 0.5842 | 0.3111 | 46.7% |
| Realistic invalid-mask transfer | 0.3347 | 0.2226 | 33.5% |
| Paired-window overlap consistency | 0.2398 | 0.0880 | 63.3% |

The overlap-consistency continuation also improves the strongest finetuned baseline from 0.3208 to 0.3111 on structured masks, from 0.2249 to 0.2226 on realistic hole-transfer masks, and from 0.1085 to 0.0880 on the paired-window consistency benchmark.

Preview artifacts included in this repository:

- `results/birmingham/01_global_raw_vs_completed.png`
- `results/birmingham/completed_height_preview_1_8.png`
- `results/birmingham/sample00_srcwin0327_r09216_11264_c08448_10496_original_raw_2048.png`
- `results/birmingham/sample00_srcwin0327_r09216_11264_c08448_10496_sliding_completed_2048.png`

The dense full-resolution Birmingham RGB-D arrays are not committed to GitHub. The release scripts record the exact local output paths used to generate them.

## ScanNet Workflow

ScanNet uses the 2D ScanNet layout:

```text
scannet_2d/
  scene0000_00/
    color/*.jpg
    depth/*.png      # uint16 millimeters
    pose/*.txt
    intrinsic/*.txt
```

Depth is converted as:

```python
depth_m = depth_png.astype("float32") / 1000.0
disparity = 1.0 / depth_m
```

RGB is resized/aligned to depth resolution before InfiniDepth training/evaluation.

```bash
python scripts/scannet/01_build_scannet_frame_manifest.py
python scripts/scannet/02_generate_scannet_3d_heldout_masks.py
python scripts/scannet/05_generate_scannet_partial_view_masks.py

# Training launch template for Pro 6000.
bash scripts/scannet/04_launch_pro6000_scannet_parallel.sh

python scripts/scannet/03_eval_scannet_heldout_infinidepth.py --help
python scripts/scannet/06_make_paper_tables.py
python scripts/scannet/07_make_artifact_manifest.py
```

The ScanNet comparison reports the original InfiniDepth checkpoint and per-scene ScanNet finetuning. Birmingham-finetuned weights are not used as a ScanNet baseline because that cross-domain checkpoint is not a meaningful comparison for indoor RGB-D scans.

## Main Results

### ScanNet All-View 3D Heldout

{table1}

### ScanNet Partial-View Fixed 2D Heldout

{table2}

### ScanNet Consistency Ablation

{table4}

The current consistency loss is a mixed ablation: it slightly improves RMSE/AbsRel but is not uniformly better on MAE and delta metrics.

## Citation

This release is prepared for the paper draft above. Add the final BibTeX entry here after paper metadata is fixed.
"""


def hf_readme(manifest: list[dict[str, object]]) -> str:
    total = sum(int(item["bytes"]) for item in manifest)
    rows = []
    for item in manifest:
        rows.append(
            {
                "path": item["path"],
                "gb": f"{int(item['bytes']) / (1024**3):.2f}",
            }
        )
    table = "\n".join(f"| `{row['path']}` | {row['gb']} |" for row in rows[:80])
    if len(rows) > 80:
        table += f"\n| ... {len(rows) - 80} more files in `release_manifest.json` | |"
    return f"""---
license: other
tags:
- depth-estimation
- rgb-d
- inpainting
- scannet
- satellite
---

# NeuralDepthField Checkpoints and Results

Large artifacts for the Neural Depth Field paper release.

Total staged large-file payload: **{total / (1024**3):.2f} GiB**.

## Contents

| Path | Size GiB |
| --- | ---: |
{table}

See `release_manifest.json` for source paths, byte sizes, and SHA256 checksums for the large checkpoint/result files.

## Download

```bash
huggingface-cli download Behavia/NeuralDepthField --local-dir checkpoints_and_results
```

The paired code release is hosted at:

```text
https://github.com/Shadow-Dream/Neural-Depth-Field
```
"""


def main() -> None:
    build_github_tree()
    build_hf_tree()

    github_files = sum(1 for p in GITHUB_DIR.rglob("*") if p.is_file() and ".git" not in p.parts)
    hf_files = sum(1 for p in HF_DIR.rglob("*") if p.is_file())
    print(json.dumps({"github_dir": str(GITHUB_DIR), "github_files": github_files, "hf_dir": str(HF_DIR), "hf_files": hf_files}, indent=2))


if __name__ == "__main__":
    main()
