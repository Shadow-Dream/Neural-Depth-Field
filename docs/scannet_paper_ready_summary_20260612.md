# ScanNet Paper-Ready Experiment Summary

Date: 2026-06-12

This note condenses the completed ScanNet cross-dataset generalization
experiments into paper-facing text, table references, and claim boundaries.

## Data and Setup

We evaluate cross-dataset generalization on ScanNet RGB-D scans using the
2D data root:

```text
/data/dataset/scannet/scannet_2d
```

Each ScanNet frame provides RGB, metric depth, camera pose, and intrinsics. RGB
is resized to the depth resolution before being fed to InfiniDepth-compatible
preprocessing. Depth PNGs are `uint16` millimeters and are converted to meters
with:

```text
depth_m = depth_png / 1000.0
```

The ScanNet adapter uses disparity supervision:

```text
disparity = 1.0 / depth_m
```

on finite positive valid-depth pixels.

The final sampled manifest used for these candidate paper tables is:

```text
outputs/scannet/ndf_generalization_v1/manifests/frames_s100_step20_maxf100.jsonl
```

The selected 20-scene candidate protocols use `valid_ratio >= 0.70` for
evaluation. This threshold was audited on the 100-scene sampled manifest and
retained 6990 / 7142 frames and all 100 scenes.

## Methods Compared

The paper tables compare:

- `M0 pretrained`: the original InfiniDepth depth-sensor checkpoint without
  ScanNet adaptation.
- `M1 Birmingham D2`: the Birmingham-finetuned checkpoint.
- `M2 ScanNet adapt`: per-scene ScanNet adaptation with fixed heldout pixels
  excluded from prompt and target supervision.
- `M2 + consistency`: the same ScanNet adaptation plus the ScanNet multiview
  consistency loss with `w=0.05`.

M2 training uses the existing sampled-query MAE objective. The ScanNet dataset
controls inpainting behavior through masks:

- fixed heldout pixels are removed from `prompt_mask`;
- fixed heldout pixels are also removed from `mask` / `disparity_mask` during
  training;
- heldout ground truth is retained outside the training batch and used only for
  evaluation.

No masked-region self/prior loss is added.

## Benchmarks

### All-View 3D Heldout

This benchmark removes selected 3D boxes from all selected views. A pixel is
held out if its original valid depth backprojects into a selected 3D box.

Heldout summary:

```text
outputs/scannet/ndf_generalization_v1/masks_3d/heldout3d_s20_f50_candidate_v1/summary.json
```

Coverage:

- 20 scenes
- 60 3D boxes
- 979 selected frames
- 2937 mask PNG files
- box total-pixel median: 31797
- box visible-frame median: 13

### Partial-View Fixed 2D Heldout

This benchmark removes valid image regions only from selected views. It targets
the ScanNet-specific setting where a region may be missing in one view but
available in other views of the same scene.

Heldout summary:

```text
outputs/scannet/ndf_generalization_v1/masks_partial2d/partial2d_s20_f50_candidate_v1/summary.json
```

Coverage:

- 20 scenes
- 60 fixed image-space masks
- 1050 mask PNG files
- per-mask total-pixel median: 239475
- per-frame-mask pixel median: 13094

### Observed-Region Sanity

The observed-region sanity table evaluates the same adapted models on ordinary
non-heldout valid ScanNet pixels. It checks whether the adaptation only improves
masked regions or also preserves/improves the regular observed-depth region.

The eval script supports this through:

```text
--metric-mask observed
```

## Metrics

We report:

- MAE in meters;
- RMSE in meters;
- AbsRel;
- threshold accuracies `delta<1.05`, `delta<1.10`, and `delta<1.25`.

All reported comparison tables are strict frame-matched tables. Each method in
a table is evaluated on exactly the same frame IDs and pixels.

## Paper Tables

Generated table directory:

```text
outputs/scannet/ndf_generalization_v1/paper_tables_20260612/
```

Table files:

```text
table1_all_view_3d_heldout_main.{csv,md,tex}
table2_partial_view_2d_heldout.{csv,md,tex}
table3_observed_region_sanity.{csv,md,tex}
table4_consistency_ablation.{csv,md,tex}
```

Generation command:

```bash
python3 scripts/scannet/06_make_paper_tables.py
```

## Main Results

### All-View 3D Heldout

All methods are evaluated on the same 348 frames and 2132435 heldout pixels.

| Method | MAE | RMSE | AbsRel | delta<1.10 |
| --- | ---: | ---: | ---: | ---: |
| M0 pretrained | 0.01196 | 0.04322 | 0.00757 | 0.99159 |
| M1 Birmingham D2 | 0.01265 | 0.04208 | 0.00804 | 0.99053 |
| M2 ScanNet adapt | 0.00993 | 0.03510 | 0.00609 | 0.99456 |

M2 improves over M0 and M1 on MAE, RMSE, AbsRel, and all delta metrics. This is
the main evidence that per-scene ScanNet adaptation transfers to the all-view
missing-geometry setting.

### Partial-View Fixed 2D Heldout

All methods are evaluated on the same 499 frames and 11148771 heldout pixels.

| Method | MAE | RMSE | AbsRel | delta<1.10 |
| --- | ---: | ---: | ---: | ---: |
| M0 pretrained | 0.02837 | 0.07186 | 0.01274 | 0.98349 |
| M1 Birmingham D2 | 0.03650 | 0.07625 | 0.01623 | 0.97703 |
| M2 ScanNet adapt | 0.02489 | 0.05982 | 0.01085 | 0.98682 |

M2 also improves over M0 and M1 in the partial-view setting, where masked
regions may still have supporting geometry in other views.

### Observed-Region Sanity

All methods are evaluated on the same 979 frames and 298282115 observed valid
pixels.

| Method | MAE | RMSE | AbsRel | delta<1.10 |
| --- | ---: | ---: | ---: | ---: |
| M0 pretrained | 0.01698 | 0.06681 | 0.00803 | 0.99080 |
| M1 Birmingham D2 | 0.01920 | 0.06939 | 0.00893 | 0.98860 |
| M2 ScanNet adapt | 0.01466 | 0.05350 | 0.00666 | 0.99364 |

This sanity result suggests that ScanNet adaptation is not merely overfitting to
the heldout masks; it also improves the ordinary observed valid region.

## Consistency Ablation

The ScanNet consistency loss was evaluated on the 20-scene all-view 3D heldout
protocol using:

```text
CONSISTENCY_WEIGHT=0.05
CONSISTENCY_Q=2048
```

All methods are evaluated on the same 348 frames and 2132435 heldout pixels.

| Method | MAE | RMSE | AbsRel | delta<1.10 |
| --- | ---: | ---: | ---: | ---: |
| M2 masked-only | 0.00993 | 0.03510 | 0.00609 | 0.99456 |
| M2 + consistency | 0.00998 | 0.03496 | 0.00607 | 0.99444 |

The consistency loss gives a small gain in RMSE and AbsRel, but masked-only
remains slightly better on MAE and delta metrics. The clean conclusion is that
the current consistency implementation is a mixed ablation, not a uniformly
stronger main method.

## Claim Boundaries

Appropriate claims:

- Per-scene ScanNet adaptation improves cross-dataset RGB-D inpainting on both
  all-view 3D missing geometry and partial-view image-space missing regions.
- The improvements hold under strict frame-matched comparisons.
- Observed-region metrics also improve, so the adaptation is not only trading
  off ordinary observed-depth quality for heldout-region quality.
- The current ScanNet consistency loss is functional and slightly improves
  RMSE/AbsRel, but should be described as mixed.

Avoid overclaiming:

- Do not claim that consistency is uniformly better than masked-only adaptation.
- Do not use the contaminated `m2_scannet_maskedonly_s20_e2_v1` run as a paper
  result; it used the wrong heldout summary for part of the 20-scene protocol.
- The current protocol is a 20-scene candidate benchmark, not a full ScanNet
  exhaustive benchmark.

## Reproducibility Pointers

Runtime environment:

```text
Pro 6000:
ssh -p 6001 root@10.130.138.138
/data/data_jyz/uav/envs/infinidepth-py312-cu128/bin/python
torch 2.11.0+cu128

Local eval:
/data/clawdex-cityrepair/envs/infinidepth-py310/bin/python
torch 2.5.1+cu121
```

Core scripts:

```text
scripts/scannet/01_build_scannet_frame_manifest.py
scripts/scannet/02_generate_scannet_3d_heldout_masks.py
scripts/scannet/03_eval_scannet_heldout_infinidepth.py
scripts/scannet/04_launch_pro6000_m2_parallel.sh
scripts/scannet/05_generate_scannet_partial_view_masks.py
scripts/scannet/06_make_paper_tables.py
```

Detailed execution log:

```text
docs/scannet_experiment_progress_20260612.md
```

Artifact manifest:

```text
outputs/scannet/ndf_generalization_v1/artifact_manifest_20260612/manifest.json
outputs/scannet/ndf_generalization_v1/artifact_manifest_20260612/manifest.md
```

Completion audit:

```text
docs/scannet_completion_audit_20260612.md
```
