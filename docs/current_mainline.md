# Current Generation Mainline

Date: 2026-06-01

This file intentionally lists only the current accepted Birmingham Stage 3
global depth-completion and point-cloud cleanup path.

Result lookup entry point:

```text
generation_workspace/docs/CURRENT_RESULTS_INDEX.md
generation_workspace/docs/CURRENT_RESULTS_INDEX.json
```

Check those first before manually searching the workspace for a recent result.

## Current Rule

Unless there is an explicit user instruction, do not reference anything under:

```text
generation_workspace/legacy
generation_workspace/outputs/birmingham/stage3/legacy
generation_workspace/legacy/20260601_deprecated_pre71_archive
generation_workspace/legacy/20260602_deprecated_pre78_branches
```

Archived material there is deprecated and must not be used as current guidance,
current results, or current implementation reference.

Also, any temporary experiment explicitly labeled `develop_only` under:

```text
generation_workspace/scripts/stage3/develop
generation_workspace/outputs/birmingham/stage3/develop
```

must not be treated as the default pipeline unless there is an explicit later
user instruction.

There is now one explicit later instruction and one explicit exception:

```text
generation_workspace/scripts/stage3/21_birmingham_opengl_render_service_overlay_multiview.py
generation_workspace/outputs/birmingham/stage3/CURRENT_MULTIVIEW_OVERLAY_RENDERER.json
```

These two entries are the only accepted default for multiview, oblique, or
perspective rendering of the Birmingham overlay point cloud.

The solidification scope is narrow and intentional:

- fixed: the renderer entry point and rendering method
- not fixed by default: camera pose, camera intrinsics, azimuth, pitch, tile
  selection, sample selection, or request batching wrapper

So if a future request asks for multiview or perspective rendering, the agent
must enter through the `21_*` renderer and pointer bundle above, but may choose
or vary the camera configuration unless the user explicitly constrains it.

## Current Stage 3 Inputs

```text
generation_workspace/outputs/birmingham/stage3/01_water_sam3_masks_stage2_completed_v1
generation_workspace/outputs/birmingham/stage3/02_water_prefilled_depth_stage2_completed_v1
generation_workspace/outputs/birmingham/stage3/03_no_depth_sea_estuary_sam3_no_pure_river_v1
generation_workspace/outputs/birmingham/stage3/04_infinidepth_remaining_dfs_window_plan_v1
generation_workspace/outputs/birmingham/stage3/model_d2_overlap_consistency_checkpoint_v1
```

## Current Stage 3 Result

```text
generation_workspace/outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1
```

This is the only current accepted Stage 3 global D2 depth result.

## Current Full-City Generated Depth Source

If the question is about the current accepted Birmingham full-city generated or
current point-cloud chain, the authoritative depth source is:

```text
generation_workspace/outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1/height/stage3_d2_fixed_window_completed_height_m.npy
generation_workspace/outputs/birmingham/stage3/CURRENT_ACCEPTED_GENERATED_DEPTH_SOURCE.json
```

Use this pointer before looking anywhere under `develop` or `legacy`.

For the current accepted full-city generated/current point-cloud chain:

- `stage3/10_birmingham_full_overlay_base_v1`
- `stage3/15_birmingham_full_overlay_xyz_density_pruned_v1`
- `stage3/16_birmingham_full_overlay_xyz_density_overlap_center_pruned_v1`

the generated/current points are to be treated as coming from the accepted
dense Stage 3 depth result above.

Do not explain the current accepted generated/current point-cloud chain as a
fallback-to-base-height product.

## Current Point-Cloud Cleanup Path

The current accepted point-cloud cleanup path is:

```text
generation_workspace/outputs/birmingham/stage3/06_stage2_window_pointcloud_multiview_dense_v1
generation_workspace/outputs/birmingham/stage3/07_win0356_overlay_on_sensaturban_raw_v1
generation_workspace/outputs/birmingham/stage3/08_overlay_pointcloud_density_only_v1
```

The current accepted final point-cloud cleanup result is:

```text
generation_workspace/outputs/birmingham/stage3/08_overlay_pointcloud_density_only_v1
```

## Current Full-Scene Overlay Base

The current utility and output root for building the full-city overlay base
from:

- the Stage 3 merged water prefill mask
- the original Birmingham SensatUrban raw PLY blocks
- the promoted full-city generated RGB + height point cloud

are:

```text
generation_workspace/scripts/stage3/10_build_birmingham_full_overlay_base.py
generation_workspace/outputs/birmingham/stage3/10_birmingham_full_overlay_base_v1
```

The current accepted "overlayed Birmingham full-scene point cloud" is:

```text
generation_workspace/outputs/birmingham/stage3/10_birmingham_full_overlay_base_v1/sensaturban_raw_water_removed_plus_generated_overlay_world_rgb_binary.ply
```

This means:

- original Birmingham SensatUrban raw points inside the current Stage 3 merged
  water-prefill mask are removed first
- the promoted generated Birmingham full-scene point cloud is then appended on
  top
- this overlayed full-scene point cloud is the current starting point for any
  later full-city point-cloud processing, rendering, or export work

The generated full-scene point cloud in this overlay root is built from the
current accepted Stage 3 depth source listed above.

## Deprecated Misleading Develop Experiments

The following develop-only artifacts were moved to `develop/legacy` because
they are not the requested authoritative Birmingham full-city depth crop and
must not be reused as source-depth guidance:

```text
generation_workspace/outputs/birmingham/stage3/develop/legacy/20260603_deprecated_wrong_source_depth_and_proxy_rgbd/
generation_workspace/scripts/stage3/develop/legacy/20260603_deprecated_wrong_source_depth_and_proxy_rgbd/
```

## Current Full-Scene Rendering Utility

The current utility for rendering the promoted Birmingham full-city scene from
the accepted global RGB + height rasters is:

```text
generation_workspace/scripts/stage3/09_render_birmingham_full_pointcloud_scene.py
```

## Current Multiview Overlay Renderer

The current and only accepted default method for Birmingham overlay point-cloud
multiview rendering is:

```text
generation_workspace/scripts/stage3/21_birmingham_opengl_render_service_overlay_multiview.py
generation_workspace/outputs/birmingham/stage3/CURRENT_MULTIVIEW_OVERLAY_RENDERER.json
```

Interpret any future request that says:

- multiview render
- perspective camera render
- oblique overlay point-cloud render

as a request to use that script and pointer bundle first.

Do not reinterpret that rule as permission to create a new authoritative
renderer wrapper under `scripts/stage3/develop`. Develop helpers may prepare
camera requests, but they are never the renderer entry point.

## Current Potree Full-Scene Pipeline

The current utility path for Potree-based large-scene point-cloud management,
conversion, and benchmark work on the accepted Birmingham full-scene overlay
PLY is:

```text
generation_workspace/scripts/stage3/11_export_birmingham_overlay_ply_to_tiled_las.py
generation_workspace/scripts/stage3/12_convert_birmingham_tiled_las_to_potree.py
generation_workspace/scripts/stage3/13_run_birmingham_potree_benchmark.py
generation_workspace/tools/potree_bench/run_potree_benchmark.js
```

The current benchmark artifact roots are:

```text
generation_workspace/outputs/birmingham/stage3/11_birmingham_overlay_tiled_las_v1/benchmark_sample128
generation_workspace/outputs/birmingham/stage3/12_birmingham_full_scene_potree_v1/benchmark_sample128
generation_workspace/outputs/birmingham/stage3/13_birmingham_potree_benchmark_v1/benchmark_sample128

generation_workspace/outputs/birmingham/stage3/11_birmingham_overlay_tiled_las_v1/benchmark_fullres
generation_workspace/outputs/birmingham/stage3/12_birmingham_full_scene_potree_v1/benchmark_fullres
generation_workspace/outputs/birmingham/stage3/13_birmingham_potree_benchmark_v1/benchmark_fullres_gpu
```

## Current Stage 3 Scripts

```text
generation_workspace/scripts/stage3/01_extract_completed_rgb_water_sam3_masks.py
generation_workspace/scripts/stage3/02_merge_water_masks_prefill_depth.py
generation_workspace/scripts/stage3/04_plan_infinidepth_remaining_dfs_windows.py
generation_workspace/scripts/stage3/current_d2_common.py
generation_workspace/scripts/stage3/05_run_d2_fixed_window_batched_completion_with_raw_features_multigpu.py
generation_workspace/scripts/stage3/06_export_stage2_windows_pointcloud_multiview_dense.py
generation_workspace/scripts/stage3/07_overlay_current_ply_onto_sensaturban_raw.py
generation_workspace/scripts/stage3/08_density_only_overlay_pointcloud.py
generation_workspace/scripts/stage3/09_render_birmingham_full_pointcloud_scene.py
generation_workspace/scripts/stage3/10_build_birmingham_full_overlay_base.py
generation_workspace/scripts/stage3/11_export_birmingham_overlay_ply_to_tiled_las.py
generation_workspace/scripts/stage3/12_convert_birmingham_tiled_las_to_potree.py
generation_workspace/scripts/stage3/13_run_birmingham_potree_benchmark.py
generation_workspace/scripts/stage3/14_prune_birmingham_full_overlay_xyz_density.py
generation_workspace/scripts/stage3/17_estimate_birmingham_full_overlay_normals.py
generation_workspace/scripts/stage3/18_refine_birmingham_full_overlay_normals_bad_tiles.py
generation_workspace/scripts/stage3/19_refine_birmingham_full_overlay_normals_residual_bad_tiles.py
generation_workspace/scripts/stage3/20_audit_birmingham_full_overlay_normals_authoritative.py
generation_workspace/scripts/stage3/21_birmingham_opengl_render_service_overlay_multiview.py
generation_workspace/scripts/stage3/check_infinidepth_ready.sh
generation_workspace/scripts/stage3/infinidepth.env.sh
generation_workspace/scripts/stage3/run_infinidepth_pred_fill.sh
```
