# ScanNet Experiment Completion Audit

Date: 2026-06-12

This audit maps the requested ScanNet cross-dataset experiment work to current
workspace evidence. It distinguishes completed core deliverables from optional
extensions that would only be needed for a broader/full-dataset paper claim.

## Scope Interpreted

The active objective was to begin and execute the ScanNet cross-dataset
generalization plan for the Mono-Depth/InfiniDepth report. The user emphasized:

- understanding ScanNet format and InfiniDepth conversion;
- planning preprocessing, training, and evaluation;
- designing metrics;
- handling all-view versus partial-view missing geometry;
- using random mask augmentation and the agreed multiview consistency loss;
- confirming Pro 6000 runtime environment;
- recording environment and parallel-experiment policy;
- executing clean ScanNet experiments suitable for a paper candidate table;
- avoiding leakage from wrong heldout summaries.

## Requirement Audit

| Requirement | Status | Evidence |
| --- | --- | --- |
| Understand `/data/dataset/scannet/scannet_2d` format, RGB/depth alignment, 3D projection, and InfiniDepth conversion | Completed | `docs/scannet_training_evaluation_scheme_20260612.md`; `docs/scannet_paper_ready_summary_20260612.md`; `training/dataset/depth_estimation/scannet_ndf.py` |
| Build data manifest and audit valid-depth thresholds | Completed for current candidate protocol | `outputs/scannet/ndf_generalization_v1/manifests/frames_s100_step20_maxf100.jsonl`; `outputs/scannet/ndf_generalization_v1/cached_stats/summary_s100_step20_maxf100.json`; 100-scene audit retained 6990 / 7142 frames at eval floor `0.70` |
| Make all-view 3D heldout benchmark | Completed | `outputs/scannet/ndf_generalization_v1/masks_3d/heldout3d_s20_f50_candidate_v1/summary.json`; 20 scenes, 60 boxes, 979 selected frames |
| Make partial-view fixed 2D heldout benchmark | Completed | `scripts/scannet/05_generate_scannet_partial_view_masks.py`; `outputs/scannet/ndf_generalization_v1/masks_partial2d/partial2d_s20_f50_candidate_v1/summary.json`; 20 scenes, 60 masks, 1050 mask PNGs |
| Implement ScanNet dataset adapter with heldout exclusion and mask-transfer augmentation | Completed | `/data/data_jyz/uav/third_party/InfiniDepth/training/dataset/depth_estimation/scannet_ndf.py`; dataset emits image/depth/mask/disparity/prompt/heldout fields and supports `mask_transfer_enabled` |
| Avoid adding invented masked self/prior losses | Completed | `docs/scannet_training_evaluation_scheme_20260612.md`; training uses existing sampled-query MAE; no masked-region prior/self loss added |
| Implement ScanNet multiview consistency path using scheme 1 | Completed and ablated | `scannet_ndf.py`; `transform.py`; `model.py`; clean run `m2_scannet_consistency_s20_e2_w005_clean_v1`; table `table4_consistency_ablation.csv` |
| Confirm Pro 6000 runtime environment | Completed | `docs/scannet_experiment_runtime_status_20260612.md`; canonical Pro 6000 Python `/data/data_jyz/uav/envs/infinidepth-py312-cu128/bin/python`; torch `2.11.0+cu128` |
| Record environment and parallel experiment policy | Completed | `docs/scannet_experiment_runtime_status_20260612.md`; `docs/scannet_experiment_progress_20260612.md` |
| Run clean M0/M1 baselines on 20-scene all-view heldout | Completed | `M0_pretrained_s20_candidate_all`; `M1_D2_s20_candidate_all`; strict matched table `scene_matched_s20_clean_m2frames_compare/summary.csv` |
| Run clean M2 masked-only all-view ScanNet adaptation | Completed | run `m2_scannet_maskedonly_s20_e2_clean_v1`; table `table1_all_view_3d_heldout_main.csv` |
| Detect and quarantine leaked/contaminated old run | Completed | `m2_scannet_maskedonly_s20_e2_v1` marked `do_not_use_contaminated` in `artifact_manifest_20260612/manifest.json` and progress docs |
| Run partial-view fixed 2D heldout baselines and M2 | Completed | table `table2_partial_view_2d_heldout.csv`; M2 improves over M0/M1 |
| Run observed-region sanity metrics | Completed | `--metric-mask observed`; table `table3_observed_region_sanity.csv`; M2 improves over M0/M1 |
| Generate paper-ready CSV/Markdown/LaTeX tables | Completed | `scripts/scannet/06_make_paper_tables.py`; `outputs/scannet/ndf_generalization_v1/paper_tables_20260612/` |
| Generate paper-facing experiment summary and claim boundaries | Completed | `docs/scannet_paper_ready_summary_20260612.md` |
| Generate artifact manifest for reproducibility | Completed | `scripts/scannet/07_make_artifact_manifest.py`; `outputs/scannet/ndf_generalization_v1/artifact_manifest_20260612/manifest.{json,md}`; missing required artifacts: 0 |

## Completed Core Results

### All-View 3D Heldout

Strict matched: 348 frames, 2132435 heldout pixels.

| Method | MAE | RMSE | AbsRel | delta<1.10 |
| --- | ---: | ---: | ---: | ---: |
| M0 pretrained | 0.01196 | 0.04322 | 0.00757 | 0.99159 |
| M1 Birmingham D2 | 0.01265 | 0.04208 | 0.00804 | 0.99053 |
| M2 ScanNet adapt | 0.00993 | 0.03510 | 0.00609 | 0.99456 |

### Partial-View Fixed 2D Heldout

Strict matched: 499 frames, 11148771 heldout pixels.

| Method | MAE | RMSE | AbsRel | delta<1.10 |
| --- | ---: | ---: | ---: | ---: |
| M0 pretrained | 0.02837 | 0.07186 | 0.01274 | 0.98349 |
| M1 Birmingham D2 | 0.03650 | 0.07625 | 0.01623 | 0.97703 |
| M2 ScanNet adapt | 0.02489 | 0.05982 | 0.01085 | 0.98682 |

### Observed-Region Sanity

Strict matched: 979 frames, 298282115 observed valid pixels.

| Method | MAE | RMSE | AbsRel | delta<1.10 |
| --- | ---: | ---: | ---: | ---: |
| M0 pretrained | 0.01698 | 0.06681 | 0.00803 | 0.99080 |
| M1 Birmingham D2 | 0.01920 | 0.06939 | 0.00893 | 0.98860 |
| M2 ScanNet adapt | 0.01466 | 0.05350 | 0.00666 | 0.99364 |

### Consistency Ablation

Strict matched: 348 frames, 2132435 heldout pixels.

| Method | MAE | RMSE | AbsRel | delta<1.10 |
| --- | ---: | ---: | ---: | ---: |
| M2 masked-only | 0.00993 | 0.03510 | 0.00609 | 0.99456 |
| M2 + consistency | 0.00998 | 0.03496 | 0.00607 | 0.99444 |

Conclusion: consistency is functional but mixed. It slightly improves
RMSE/AbsRel and slightly worsens MAE/delta metrics.

## Optional Extensions Not Required For Current Candidate Tables

These are not missing from the completed 20-scene candidate protocol, but they
would be needed for broader future claims:

- full ScanNet exhaustive benchmark across many more scenes;
- explicit data breadth/data volume sweep, such as 1 / 5 / 20 / 50 scenes or
  varying frames per scene;
- additional consistency weights such as `w=0.01` on the 20-scene protocol;
- native missing-depth benchmark using raw ScanNet invalid-depth regions;
- additional random seeds for confidence intervals.

## Completion Judgment

The requested ScanNet experiment plan has been executed to a paper-candidate
state:

- data format and preprocessing are documented;
- benchmark masks are generated;
- training/evaluation code exists and is verified;
- clean 20-scene all-view, partial-view, observed-region, and consistency
  ablation results are produced;
- paper-ready tables, summary, and artifact manifest are generated;
- the contaminated run is explicitly quarantined.

The remaining items are optional scope expansions rather than blockers for the
current candidate ScanNet paper section.
