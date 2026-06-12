# Nano Banana 2 4K Depth Prediction Workflow

Date: 2026-05-07

Status: validated visually on the selected Birmingham Stage 2 window
`triptych_b00_j000_win0003_r00660_01988_c06636_07964`. The current result
looks good and should be treated as the recorded working route.

User shorthand:

`nano banana 2 completion + ano + nano banana 2 super-resolution + tiled depth prediction`

This document records the concrete assets, parameters, and outputs used for
that route.

## Scope

This workflow covers one selected 1024 crop from the Stage 2 Birmingham repair
set, upscales the Nano Banana 2 completed RGB to 4K, then runs InfiniDepth over
4K windows. It does not yet cover stitching all 4K tile depth outputs back into
a single crop, exporting PLY, or building a mesh.

## Inputs

Original RGB crop:

`generation_workspace/outputs/birmingham/stage2/04_flux_inpaint_all_batches_v1/review_alt_models_selected_windows_v1/nano_banana_2_crop1024_v1/inputs_crop1024/triptych_b00_j000_win0003_r00660_01988_c06636_07964_input_crop1024.png`

Nano Banana 2 completed 1024 crop:

`generation_workspace/outputs/birmingham/stage2/04_flux_inpaint_all_batches_v1/review_alt_models_selected_windows_v1/nano_banana_2_crop1024_v1/nano_raw/triptych_b00_j000_win0003_r00660_01988_c06636_07964_nano_banana_2_crop1024_00.png`

Selected height prior:

`generation_workspace/outputs/birmingham/stage2/12_height_knn_erode_param_sweep_crop1024_v1/triptych_b00_j000_win0003_r00660_01988_c06636_07964/grid_corrected_knn03_erode03/height_npy/triptych_b00_j000_win0003_r00660_01988_c06636_07964_knn03_erode03_height_remaining_invalid_nan.npy`

Selected Nano Banana 2 4K RGB:

`sr_workspace/nano_banana_pro_crop1024_sr/nano_banana_2_superres_j000_test/outputs/4k_jpg_p01_reference_locked/triptych_b00_j000_win0003_r00660_01988_c06636_07964_nano_banana_2_crop1024_00_4k_jpg_p01_reference_locked_00.png`

Related SR run summary:

`sr_workspace/nano_banana_pro_crop1024_sr/nano_banana_2_superres_j000_test/run_summary.md`

## Workflow

1. Start from the selected Stage 2 1024 crop.
   The RGB repair source is the Nano Banana 2 completed crop from
   `nano_banana_2_crop1024_v1`, paired with the original 1024 RGB crop for
   comparison and alignment checks.

2. Use the selected height prior from the crop-local parameter sweep.
   The current selected variant is `grid_corrected_knn03_erode03`, which means
   KNN radius 3 plus erosion radius 3 after the corrected grid/mask handling.
   Remaining invalid pixels stay as `NaN` in the height array.

3. Use Nano Banana 2 for 4K super-resolution.
   The SR workspace contains the copied 1024 crop inputs and SR tests. Local SR
   candidates were inspected first, but the selected current route uses Nano
   Banana 2 4K output. The selected image is the original
   `4k_jpg_p01_reference_locked` run, not the later defect-negative retry.

4. Prepare 4K-aligned inputs for depth prediction.
   The script upsamples the original 1024 RGB crop to 4096 with Lanczos for
   review, uses the selected Nano Banana 2 4096 RGB as the predicted texture,
   and upsamples the 1024 height prior to 4096 with nearest-neighbor sampling so
   the valid/invalid structure stays aligned.

5. Run windowed InfiniDepth on the 4K crop.
   The crop is split into a `4 x 6` grid of `1024 x 768` windows:

   - x starts: `0, 1024, 2048, 3072`
   - y starts: `0, 666, 1331, 1997, 2662, 3328`
   - total tiles: `24`

   Each tile is passed to:

   `pipeline_workspace/step01_satellite_completion_infinidepth/code/original_scripts/run_infini_pred_fill_completion.py`

   with elevation semantics and the existing satellite completion settings:

   - `--depth-semantics elevation`
   - `--camera-margin-m 5`
   - `--input-height 768`
   - `--input-width 1024`

6. Review each tile with sixpack outputs.
   Each sixpack contains the upsampled original RGB crop, Nano Banana 2 4K crop,
   invalid overlay, sparse defect elevation, completed elevation, and raw
   InfiniDepth predicted elevation.

## Command

Main run:

```bash
python generation_workspace/scripts/stage2/17_run_infinidepth_nano4k_tiles.py --cuda-visible-devices 6
```

Smoke/resume-style checks can use the same script options:

```bash
python generation_workspace/scripts/stage2/17_run_infinidepth_nano4k_tiles.py --skip-inference --max-tiles 1
```

The script skips completed tiles unless `--force` is supplied.

## Outputs

Run root:

`generation_workspace/outputs/birmingham/stage2/17_infinidepth_nano_banana_2_4k_tiles_v1/triptych_b00_j000_win0003_r00660_01988_c06636_07964/knn03_erode03`

Summary:

`generation_workspace/outputs/birmingham/stage2/17_infinidepth_nano_banana_2_4k_tiles_v1/triptych_b00_j000_win0003_r00660_01988_c06636_07964/knn03_erode03/summary.json`

Tile manifest and prepared inputs:

`generation_workspace/outputs/birmingham/stage2/17_infinidepth_nano_banana_2_4k_tiles_v1/triptych_b00_j000_win0003_r00660_01988_c06636_07964/knn03_erode03/inputs`

Per-tile InfiniDepth outputs:

`generation_workspace/outputs/birmingham/stage2/17_infinidepth_nano_banana_2_4k_tiles_v1/triptych_b00_j000_win0003_r00660_01988_c06636_07964/knn03_erode03/infinidepth_tiles`

Sixpack review directory:

`generation_workspace/outputs/birmingham/stage2/17_infinidepth_nano_banana_2_4k_tiles_v1/triptych_b00_j000_win0003_r00660_01988_c06636_07964/knn03_erode03/review_sixpacks`

Contact sheet:

`generation_workspace/outputs/birmingham/stage2/17_infinidepth_nano_banana_2_4k_tiles_v1/triptych_b00_j000_win0003_r00660_01988_c06636_07964/knn03_erode03/review_sixpacks/triptych_b00_j000_win0003_r00660_01988_c06636_07964_knn03_erode03_4k_tiles_sixpack_contact_sheet.png`

## Validation

The completed run produced:

- `24` summary items
- `24` completed elevation NPY files
- `24` sixpack PNG files
- sixpack size: `3092 x 1614`
- contact sheet size: `773 x 9696`

## Current Decisions

- Keep `4k_jpg_p01_reference_locked` as the selected Nano Banana 2 SR route.
- Do not switch to the defect-negative SR retry by default.
- Do not feed the whole 4096 crop as one resized model input; preserve 4K detail
  through tiled prediction.
- Keep the height/RGB scale relation fixed at `4x` from the 1024 crop to the
  4096 crop.
- Keep nearest-neighbor height upsampling for mask/NaN alignment.
- Treat stitching, PLY export, and mesh reconstruction as follow-up work.

## Prompt-Depth Sampling Decision

Date: 2026-05-07

For sequential 4K tile completion, prompt-depth points should prioritize the
new/old mask boundary rather than uniform valid pixels. InfiniDepth already has
usable monocular depth behavior without prompts, while points placed on the
boundary strongly improve cross-tile seam consistency.

Validated on tile:

`generation_workspace/outputs/birmingham/stage2/21_infinidepth_manual_sequential_tiles_v1/triptych_b00_j000_win0003_r00660_01988_c06636_07964/knn03_erode03/step04_complete_right_and_down_after_top_left/tile_runs/tile_r01_c00_x0000_y0256`

Recommended strategy for the tested `1024 x 768` tile:

1. Reserve `512` prompt-depth points on the horizontal seam at local `y=511`
   before completing the `y>=512` side.
2. Allocate the remaining lower-half prompt-depth budget to valid pixels with
   probability proportional to `exp(-distance_to_mask_boundary / tau)`.
3. Use `tau=8` as the current default. `tau=16` is a conservative alternative;
   `tau=4` is too concentrated and `tau=32` is slightly too diffuse.
4. Drop the previous uniform-valid-pixel allocation.

Relevant experiment output:

`generation_workspace/outputs/birmingham/stage2/28_seam512_plus_lower_mask_boundary_tau_sweep_v1/triptych_b00_j000_win0003_r00660_01988_c06636_07964/knn03_erode03/tile_r01_c00_x0000_y0256`

Key seam metrics:

| strategy | seam mean | seam p90 | lower32 mean | diff to baseline |
| --- | ---: | ---: | ---: | ---: |
| previous best `boundary_y511_512pts_below1000` | 0.235 | 0.395 | 1.247 | 0.0719 |
| `seam512 + lower mask-boundary tau=4` | 0.276 | 0.461 | 1.413 | 0.0673 |
| `seam512 + lower mask-boundary tau=8` | 0.242 | 0.428 | 1.298 | 0.0654 |
| `seam512 + lower mask-boundary tau=16` | 0.241 | 0.427 | 1.317 | 0.0687 |
| `seam512 + lower mask-boundary tau=32` | 0.252 | 0.436 | 1.328 | 0.0727 |
