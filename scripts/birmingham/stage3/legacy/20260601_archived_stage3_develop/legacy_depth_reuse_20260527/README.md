# Legacy Depth Reuse Notes

Date: 2026-05-27

This folder is a Stage 3 development copy of the old Stage 2 depth-completion
experiments. These files are reference code for the new height-completion
mainline and should not be treated as current runnable Stage 3 entrypoints
until their hard-coded paths are replaced.

## Copied Scripts

```text
12_sweep_height_knn_erode_crop1024.py
13_run_infinidepth_upsample2048_tiles.py
17_run_infinidepth_nano4k_tiles.py
18_run_infinidepth_nano2048_sliding.py
19_run_infinidepth_sequential_tiles.py
20_visualize_prompt_depth_sampling.py
21_run_prompt_depth_sampling_experiment.py
nano_banana_2_4k_depth_workflow.md
```

## Reuse Intent

- `12_*`: crop-local height prior sweep, especially the old
  `grid_corrected_knn03_erode03` choice.
- `17_*`: NB2 4K RGB plus `4 x 6` InfiniDepth tiles.
- `18_*`: 2048 sliding-window InfiniDepth with batch-to-batch global prior
  writeback.
- `19_*`: manual sequential tile runner for controlled overlap experiments.
- `20_*` and `21_*`: prompt-depth point allocation visualization and
  InfiniDepth reruns.
- `nano_banana_2_4k_depth_workflow.md`: recorded validated route and parameter
  notes.

## Stage 3 Adaptation Needed

1. Replace old crop-specific hard-coded paths with final Stage 2 canvas inputs.
2. Use Stage 3 output roots under `outputs/<city>/stage3/develop`.
3. Preserve nearest-neighbor height/mask upsampling.
4. Preserve sliding-window prior writeback semantics.
5. Preserve prompt-depth seam allocation:
   `512` seam points plus lower-half mask-boundary sampling with `tau=8`.

