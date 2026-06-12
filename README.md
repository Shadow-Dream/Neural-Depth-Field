# Depth Estimators Are Implicit Neural Fields for 3D Scene Geometry Inpainting and Reconstruction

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

## ScanNet Results

The ScanNet comparison reports the original InfiniDepth checkpoint and per-scene ScanNet finetuning. Birmingham-finetuned weights are not used as a ScanNet baseline because that cross-domain checkpoint is not a meaningful comparison for indoor RGB-D scans.

### All-View 3D Heldout

All methods are evaluated on the same 348 frames and 2,132,435 heldout pixels.

| Method | Frames | Pixels | MAE ↓ | RMSE ↓ | AbsRel ↓ | δ<1.05 ↑ | δ<1.10 ↑ | δ<1.25 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| InfiniDepth pretrained | 348 | 2132435 | 0.01196 | 0.04322 | 0.00757 | 0.98895 | 0.99159 | 0.99478 |
| ScanNet per-scene finetuned | 348 | 2132435 | 0.00993 | 0.03510 | 0.00609 | 0.99216 | 0.99456 | 0.99706 |

### Partial-View Fixed 2D Heldout

All methods are evaluated on the same 499 frames and 11,148,771 heldout pixels.

| Method | Frames | Pixels | MAE ↓ | RMSE ↓ | AbsRel ↓ | δ<1.05 ↑ | δ<1.10 ↑ | δ<1.25 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| InfiniDepth pretrained | 499 | 11148771 | 0.02837 | 0.07186 | 0.01274 | 0.97331 | 0.98349 | 0.99131 |
| ScanNet per-scene finetuned | 499 | 11148771 | 0.02489 | 0.05982 | 0.01085 | 0.97692 | 0.98682 | 0.99428 |

### Consistency Ablation

Both variants use the same 348 frames and 2,132,435 all-view 3D heldout pixels.

| Method | Frames | Pixels | MAE ↓ | RMSE ↓ | AbsRel ↓ | δ<1.05 ↑ | δ<1.10 ↑ | δ<1.25 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ScanNet finetuned, random-mask supervision | 348 | 2132435 | 0.00993 | 0.03510 | 0.00609 | 0.99216 | 0.99456 | 0.99706 |
| ScanNet finetuned + multiview consistency | 348 | 2132435 | 0.00998 | 0.03496 | 0.00607 | 0.99181 | 0.99444 | 0.99697 |

The current consistency loss is a mixed ablation: it slightly improves RMSE and AbsRel, but is not uniformly better on MAE and delta metrics.

## Citation

This release is prepared for the paper draft above. Add the final BibTeX entry here after paper metadata is fixed.
