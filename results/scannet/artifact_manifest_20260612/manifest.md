# ScanNet Artifact Manifest

Created UTC: `2026-06-12T22:20:51.852080+00:00`

Root: `outputs/scannet/ndf_generalization_v1`

Missing required artifacts: `0`

## Artifacts

| ID | Kind | Status | Exists | Path | Description |
| --- | --- | --- | ---: | --- | --- |
| `frame_manifest_s100_step20_maxf100` | manifest | `paper_candidate` | true | `outputs/scannet/ndf_generalization_v1/manifests/frames_s100_step20_maxf100.jsonl` | Sampled 100-scene ScanNet frame manifest used by the 20-scene candidate protocols. |
| `manifest_stats_s100_step20_maxf100` | statistics | `paper_candidate` | true | `outputs/scannet/ndf_generalization_v1/cached_stats/summary_s100_step20_maxf100.json` | Frame-validity and depth statistics for threshold audit. |
| `all_view_3d_heldout_s20` | heldout_summary | `paper_candidate` | true | `outputs/scannet/ndf_generalization_v1/masks_3d/heldout3d_s20_f50_candidate_v1/summary.json` | 20-scene all-view 3D box heldout benchmark. |
| `partial_view_2d_heldout_s20` | heldout_summary | `paper_candidate` | true | `outputs/scannet/ndf_generalization_v1/masks_partial2d/partial2d_s20_f50_candidate_v1/summary.json` | 20-scene partial-view fixed 2D heldout benchmark. |
| `all_view_3d_main_table` | paper_table | `paper_ready` | true | `outputs/scannet/ndf_generalization_v1/paper_tables_20260612/table1_all_view_3d_heldout_main.csv` | Main all-view 3D heldout table. |
| `partial_view_2d_table` | paper_table | `paper_ready` | true | `outputs/scannet/ndf_generalization_v1/paper_tables_20260612/table2_partial_view_2d_heldout.csv` | Partial-view fixed 2D heldout table. |
| `observed_region_sanity_table` | paper_table | `paper_ready` | true | `outputs/scannet/ndf_generalization_v1/paper_tables_20260612/table3_observed_region_sanity.csv` | Observed-region sanity metric table. |
| `consistency_ablation_table` | paper_table | `paper_ready` | true | `outputs/scannet/ndf_generalization_v1/paper_tables_20260612/table4_consistency_ablation.csv` | Consistency-loss ablation table. |
| `paper_tables_index` | paper_table_index | `paper_ready` | true | `outputs/scannet/ndf_generalization_v1/paper_tables_20260612/README.md` | Index of generated CSV/Markdown/LaTeX paper tables. |
| `paper_ready_summary` | documentation | `paper_ready` | true | `docs/scannet_paper_ready_summary_20260612.md` | Paper-facing experiment summary and claim boundaries. |
| `completion_audit` | documentation | `paper_ready` | true | `docs/scannet_completion_audit_20260612.md` | Requirement-to-evidence audit for the ScanNet experiment plan. |
| `experiment_progress_log` | documentation | `paper_candidate` | true | `docs/scannet_experiment_progress_20260612.md` | Full execution progress log. |
| `runtime_status` | documentation | `paper_candidate` | true | `docs/scannet_experiment_runtime_status_20260612.md` | Local and Pro 6000 runtime environment record. |
| `training_eval_scheme` | documentation | `paper_candidate` | true | `docs/scannet_training_evaluation_scheme_20260612.md` | Training/evaluation scheme and data contract. |
| `m2_maskedonly_s20_clean_run` | training_run | `paper_ready` | true | `outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_clean_v1/launch_manifest.jsonl` | Clean 20-scene all-view masked-only ScanNet adaptation run. |
| `m2_consistency_s20_w005_run` | training_run | `paper_ready_ablation` | true | `outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_consistency_s20_e2_w005_clean_v1/launch_manifest.jsonl` | Clean 20-scene all-view consistency ablation run. |
| `m2_partial2d_s20_run` | training_run | `paper_ready` | true | `outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_partial2d_s20_e2_v1/launch_manifest.jsonl` | Clean 20-scene partial-view fixed 2D ScanNet adaptation run. |
| `m2_maskedonly_s20_contaminated_run` | training_run | `do_not_use_contaminated` | true | `outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/launch_manifest.jsonl` | Contaminated diagnostic run; used the wrong heldout summary for part of the 20-scene protocol. |
| `m2_clean_all_view_eval_summary` | evaluation_summary | `paper_ready` | true | `outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_s20_clean_m2frames_compare/summary.csv` | Strict matched M0/M1/M2 all-view 3D heldout comparison. |
| `m2_consistency_eval_summary` | evaluation_summary | `paper_ready_ablation` | true | `outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_s20_consistency_w005_compare/summary.csv` | Strict matched consistency ablation comparison. |
| `m2_partial2d_eval_summary` | evaluation_summary | `paper_ready` | true | `outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_partial2d_s20_m2frames_compare/summary.csv` | Strict matched partial-view fixed 2D comparison. |
| `m2_observed_eval_summary` | evaluation_summary | `paper_ready` | true | `outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_observed_partial2d_s20_m2frames_compare/summary.csv` | Strict matched observed-region sanity comparison. |

## Scripts

| Script | Exists | Path |
| --- | ---: | --- |
| `01_build_scannet_frame_manifest.py` | true | `scripts/scannet/01_build_scannet_frame_manifest.py` |
| `02_generate_scannet_3d_heldout_masks.py` | true | `scripts/scannet/02_generate_scannet_3d_heldout_masks.py` |
| `03_eval_scannet_heldout_infinidepth.py` | true | `scripts/scannet/03_eval_scannet_heldout_infinidepth.py` |
| `04_launch_pro6000_m2_parallel.sh` | true | `scripts/scannet/04_launch_pro6000_m2_parallel.sh` |
| `05_generate_scannet_partial_view_masks.py` | true | `scripts/scannet/05_generate_scannet_partial_view_masks.py` |
| `06_make_paper_tables.py` | true | `scripts/scannet/06_make_paper_tables.py` |
| `07_make_artifact_manifest.py` | true | `scripts/scannet/07_make_artifact_manifest.py` |
