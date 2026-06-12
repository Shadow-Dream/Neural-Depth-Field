# Current Results Index

Date: 2026-06-04

This is the required first-stop index for any agent or human looking up recent
workspace results. Do not start by searching the tree blindly. Read this file
first, then jump directly to the indexed result.

## Lookup Rules

- For the accepted Birmingham mainline, read [current_mainline.md](/data/data_jyz/uav/generation_workspace/docs/current_mainline.md:1).
- For the current develop-only full-city generated raster/depth result, use the
  develop pointer bundle below and nothing under `develop/legacy`.
- For the current full-city pruned overlay PLY, use the Stage 3 `16_*` result
  below.
- For the current authoritative full-city overlay with normals, use the Stage 3
  `19_*` result below.
- For any Birmingham overlay point-cloud multiview, oblique, or perspective
  rendering request, use the current mainline multiview renderer bundle below
  before looking anywhere under `develop`.
- For those multiview requests, only the rendering method and renderer script
  are fixed. Camera pose, intrinsics, azimuth, pitch, tile sampling, and batch
  wrapper logic are not fixed unless the user explicitly says so.
- If a result is listed here as `current`, future agents must use it directly
  instead of re-searching the workspace.

## Current Accepted Mainline

- Current mainline doc:
  [current_mainline.md](/data/data_jyz/uav/generation_workspace/docs/current_mainline.md:1)
- Current accepted Stage 3 D2 result root:
  [05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1)
- Current accepted full-city pruned overlay PLY root:
  [16_birmingham_full_overlay_xyz_density_overlap_center_pruned_v1](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/16_birmingham_full_overlay_xyz_density_overlap_center_pruned_v1)

## Current Develop-Only Full Generated Raster

This is the only current develop-only answer for requests like:

- `current full-city generated global height map`
- `current full-city complete generated height/depth image`
- `top-down RGB-D depth crop inside develop experiments`

Use these direct entries:

- Pointer:
  [CURRENT_AUTHORITATIVE_FULL_GENERATED_RASTER.json](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/develop/CURRENT_AUTHORITATIVE_FULL_GENERATED_RASTER.json:1)
- Height:
  [CURRENT_FULL_GENERATED_HEIGHT.npy](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/develop/CURRENT_FULL_GENERATED_HEIGHT.npy)
- Top-down depth:
  [CURRENT_FULL_GENERATED_TOPDOWN_DEPTH.npy](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/develop/CURRENT_FULL_GENERATED_TOPDOWN_DEPTH.npy)
- Preview:
  [CURRENT_FULL_GENERATED_HEIGHT_PREVIEW_TURBO.png](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/develop/CURRENT_FULL_GENERATED_HEIGHT_PREVIEW_TURBO.png)
- Bundle summary:
  [summary.json](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/develop/20260603_authoritative_full_generated_topdown_raster_v1/summary.json:1)

## Current Full-City Pruned Overlay PLY

This is the current full-city overlay after xyz-density outlier pruning.

- Summary:
  [summary.json](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/16_birmingham_full_overlay_xyz_density_overlap_center_pruned_v1/summary.json:1)
- Overlay PLY:
  [sensaturban_raw_water_removed_plus_generated_overlay_xyz_density_pruned_world_rgb_binary.ply](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/16_birmingham_full_overlay_xyz_density_overlap_center_pruned_v1/sensaturban_raw_water_removed_plus_generated_overlay_xyz_density_pruned_world_rgb_binary.ply)
- Generated-only PLY:
  [birmingham_generated_full_scene_xyz_density_pruned_world_rgb_binary.ply](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/16_birmingham_full_overlay_xyz_density_overlap_center_pruned_v1/birmingham_generated_full_scene_xyz_density_pruned_world_rgb_binary.ply)

## Current Full-City Pruned Overlay With Normals

This is the current authoritative full-city overlay after strict normals
estimation, bad-tile reruns, and merged-PLY validation.

- Summary:
  [summary.json](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/19_birmingham_full_overlay_normals_refined_residual_v1/summary.json:1)
- Final audit:
  [authoritative_audit.json](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/19_birmingham_full_overlay_normals_refined_residual_v1/authoritative_audit.json:1)
- Authoritative normals PLY:
  [birmingham_full_overlay_xyz_density_pruned_with_normals_authoritative_world_rgb_binary.ply](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/19_birmingham_full_overlay_normals_refined_residual_v1/birmingham_full_overlay_xyz_density_pruned_with_normals_authoritative_world_rgb_binary.ply)

## Current Mainline Overlay Multiview Renderer

This is the only accepted default answer for requests like:

- `render multiview`
- `render oblique views of the overlay point cloud`
- `render perspective camera views of the Birmingham overlay point cloud`

Use these direct entries:

- Pointer:
  [CURRENT_MULTIVIEW_OVERLAY_RENDERER.json](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/CURRENT_MULTIVIEW_OVERLAY_RENDERER.json:1)
- Startup:
  [startup.json](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/21_birmingham_opengl_render_service_overlay_multiview_v1/startup.json:1)
- Mainline script:
  [21_birmingham_opengl_render_service_overlay_multiview.py](/data/data_jyz/uav/generation_workspace/scripts/stage3/21_birmingham_opengl_render_service_overlay_multiview.py:1)

Scope of what is fixed:

- Fixed: the renderer entry point and rendering method.
- Not fixed by default: camera pose, camera intrinsics, azimuth, pitch, tile
  sampling policy, or batch wrapper/request driver.
- Therefore, future agents must not promote any `develop` helper or batch
  wrapper into the renderer entry point, even if that helper prepares valid
  camera requests for the mainline renderer.

Method:

- backface culling
- nearest-visible z-monotonic mesh surface occlusion culling
- default `projection_error_threshold_m = 0.5`

## Current Local Test Extraction

For the `r00_c06` 2048-context pruned overlay extraction, use:

- Summary:
  [summary.json](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/develop/20260603_r00_c06_context_2048_pruned_overlay_extract_v1/summary.json:1)
- Overlay PLY:
  [r00_c06_context2048_overlay_pruned_world_rgb_binary.ply](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/develop/20260603_r00_c06_context_2048_pruned_overlay_extract_v1/r00_c06_context2048_overlay_pruned_world_rgb_binary.ply)

## Current Top-Down RGB-D Crop

For the authoritative `r00_c06` top-down RGB-D crop, use:

- Summary:
  [summary.json](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/develop/20260603_r00_c06_context2048_topdown_rgbd_authoritative_v1/summary.json:1)
- RGB crop:
  [rgb_crop.png](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/develop/20260603_r00_c06_context2048_topdown_rgbd_authoritative_v1/rgb_crop.png)
- Depth crop:
  [depth_crop_m.npy](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/develop/20260603_r00_c06_context2048_topdown_rgbd_authoritative_v1/depth_crop_m.npy)

## Do Not Use

- Anything under:
  [develop/legacy](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/develop/legacy)
- Deprecated wrong-source and wrong-depth rebuild experiment roots listed in:
  [CURRENT_AUTHORITATIVE_FULL_GENERATED_RASTER.json](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/develop/CURRENT_AUTHORITATIVE_FULL_GENERATED_RASTER.json:1)
- Deprecated mesh-depth-threshold occlusion line:
  [README.json](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/develop/legacy/20260604_deprecated_mesh_depth_threshold_zmono_occlusion_line/README.json:1)
- Deprecated pre-mainline multiview renderer experiment bundle:
  [README.json](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/develop/legacy/20260604_deprecated_pre_mainline_multiview_renderers/README.json:1)
- Review-only batch bundles that were rendered through the correct mainline
  renderer but are not themselves renderer entry points:
  [README.json](/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/develop/20260604_random512_e45_mainline_batch16_v1/README.json:1)
