# Neural Depth Field

Code release for **Mono-Depth Estimators Are Scene-level Implicit Fields: Case Study of RGB-D Satellite Image Inpainting**.

This repository contains the paper-release scripts for:

- Birmingham satellite RGB-D inpainting and InfiniDepth finetuning;
- ScanNet cross-dataset generalization with all-view 3D heldout masks and partial-view 2D heldout masks;
- evaluation tables, manifests, and lightweight result previews.

Large checkpoints and dense completion arrays are hosted on Hugging Face:

```bash
huggingface-cli download Behavia/NeuralDepthField --local-dir checkpoints_and_results
```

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

The Pro 6000 environment is the canonical environment for the released ScanNet finetunes. Prefer independent single-GPU jobs on available GPUs and run scene/ablation variants in parallel when memory and I/O allow it.

## Data

Birmingham artifacts are released as generated completion arrays and previews on Hugging Face. ScanNet uses the 2D ScanNet layout:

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

## ScanNet Workflow

```bash
python scripts/scannet/01_build_scannet_frame_manifest.py
python scripts/scannet/02_generate_scannet_3d_heldout_masks.py
python scripts/scannet/05_generate_scannet_partial_view_masks.py

# Training launch template for Pro 6000.
bash scripts/scannet/04_launch_pro6000_m2_parallel.sh

python scripts/scannet/03_eval_scannet_heldout_infinidepth.py --help
python scripts/scannet/06_make_paper_tables.py
python scripts/scannet/07_make_artifact_manifest.py
```

M0 and M1 are completed baselines. The ScanNet release focuses on M2 per-scene finetuning and the consistency-loss ablation.

## Main Results

### ScanNet All-View 3D Heldout

### ScanNet all-view 3D heldout generalization.

Source: `outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_s20_clean_m2frames_compare/summary.csv`

Note: All methods are evaluated on the same 348 frames and 2,132,435 heldout pixels.

| Method | Frames | Pixels | MAE ↓ | RMSE ↓ | AbsRel ↓ | δ<1.05 ↑ | δ<1.10 ↑ | δ<1.25 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 pretrained | 348 | 2132435 | 0.01196 | 0.04322 | 0.00757 | 0.98895 | 0.99159 | 0.99478 |
| M1 Birmingham D2 | 348 | 2132435 | 0.01265 | 0.04208 | 0.00804 | 0.98555 | 0.99053 | 0.99465 |
| M2 ScanNet adapt | 348 | 2132435 | 0.00993 | 0.03510 | 0.00609 | 0.99216 | 0.99456 | 0.99706 |


### ScanNet Partial-View Fixed 2D Heldout

### ScanNet partial-view fixed 2D heldout generalization.

Source: `outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_partial2d_s20_m2frames_compare/summary.csv`

Note: All methods are evaluated on the same 499 frames and 11,148,771 heldout pixels.

| Method | Frames | Pixels | MAE ↓ | RMSE ↓ | AbsRel ↓ | δ<1.05 ↑ | δ<1.10 ↑ | δ<1.25 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 pretrained | 499 | 11148771 | 0.02837 | 0.07186 | 0.01274 | 0.97331 | 0.98349 | 0.99131 |
| M1 Birmingham D2 | 499 | 11148771 | 0.03650 | 0.07625 | 0.01623 | 0.95094 | 0.97703 | 0.99074 |
| M2 ScanNet adapt | 499 | 11148771 | 0.02489 | 0.05982 | 0.01085 | 0.97692 | 0.98682 | 0.99428 |


### ScanNet Consistency Ablation

### ScanNet all-view 3D heldout consistency ablation.

Source: `outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_s20_consistency_w005_compare/summary.csv`

Note: Both variants use the same 348 frames and 2,132,435 heldout pixels.

| Method | Frames | Pixels | MAE ↓ | RMSE ↓ | AbsRel ↓ | δ<1.05 ↑ | δ<1.10 ↑ | δ<1.25 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2 masked-only | 348 | 2132435 | 0.00993 | 0.03510 | 0.00609 | 0.99216 | 0.99456 | 0.99706 |
| M2 + consistency | 348 | 2132435 | 0.00998 | 0.03496 | 0.00607 | 0.99181 | 0.99444 | 0.99697 |


The current consistency loss is a mixed ablation: it slightly improves RMSE/AbsRel but is not uniformly better on MAE and delta metrics.

## Birmingham Release Artifacts

The Hugging Face release includes:

- Birmingham D2 finetuned checkpoint: `checkpoints/birmingham/d2_overlap_consistency_epoch015.ckpt`
- completed full-resolution RGB: `results/birmingham/completed_rgb/rgb_canvas.png`
- completed metric depth: `results/birmingham/completed_depth/stage3_d2_fixed_window_completed_depth_m.npy`
- completed metric height: `results/birmingham/completed_height/stage3_d2_fixed_window_completed_height_m.npy`
- completion summary and preview images.

## Citation

This release is prepared for the paper draft above. Add the final BibTeX entry here after paper metadata is fixed.
