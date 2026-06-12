# Stage 3 Current Plan

Date: 2026-06-01

Only the current accepted global Stage 3 D2 depth result should be used:

```text
outputs/birmingham/stage3/05_d2_fixed_window_true_invalid_completion_with_raw_features_multigpu_v1
```

Only the current accepted global Stage 3 D2 depth script should be used:

```text
scripts/stage3/05_run_d2_fixed_window_batched_completion_with_raw_features_multigpu.py
```

Only the current accepted point-cloud cleanup chain should be used:

```text
outputs/birmingham/stage3/06_stage2_window_pointcloud_multiview_dense_v1
outputs/birmingham/stage3/07_win0356_overlay_on_sensaturban_raw_v1
outputs/birmingham/stage3/08_overlay_pointcloud_density_only_v1

scripts/stage3/06_export_stage2_windows_pointcloud_multiview_dense.py
scripts/stage3/07_overlay_current_ply_onto_sensaturban_raw.py
scripts/stage3/08_density_only_overlay_pointcloud.py
scripts/stage3/09_render_birmingham_full_pointcloud_scene.py
scripts/stage3/10_build_birmingham_full_overlay_base.py
scripts/stage3/11_export_birmingham_overlay_ply_to_tiled_las.py
scripts/stage3/12_convert_birmingham_tiled_las_to_potree.py
scripts/stage3/13_run_birmingham_potree_benchmark.py
```

The current accepted "overlayed Birmingham full-scene point cloud" is:

```text
outputs/birmingham/stage3/10_birmingham_full_overlay_base_v1/sensaturban_raw_water_removed_plus_generated_overlay_world_rgb_binary.ply
```

This is the current full-city point-cloud starting point after:

- removing raw SensatUrban points that project into the current Stage 3 merged
  water-prefill mask
- appending the promoted generated Birmingham full-scene point cloud

The current Potree large-scene management and benchmark sample path is:

```text
outputs/birmingham/stage3/11_birmingham_overlay_tiled_las_v1/benchmark_sample128
outputs/birmingham/stage3/12_birmingham_full_scene_potree_v1/benchmark_sample128
outputs/birmingham/stage3/13_birmingham_potree_benchmark_v1/benchmark_sample128

outputs/birmingham/stage3/11_birmingham_overlay_tiled_las_v1/benchmark_fullres
outputs/birmingham/stage3/12_birmingham_full_scene_potree_v1/benchmark_fullres
outputs/birmingham/stage3/13_birmingham_potree_benchmark_v1/benchmark_fullres_gpu
```

Anything moved into:

```text
legacy/20260601_deprecated_pre71_archive
legacy/20260602_deprecated_pre78_branches
outputs/birmingham/stage3/legacy
```

is deprecated and must not be referenced unless there is an explicit user
instruction.
