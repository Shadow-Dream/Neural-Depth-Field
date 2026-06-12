# Stage 2 NB2 Flow

Date: 2026-05-13

This file only records the active Stage 2 generation flow. Historical
iterations, migration notes, and superseded branch descriptions are omitted on
purpose.

## Scope

Stage 2 repairs 1K RGB windows with Nano Banana 2, using branch-specific mask,
review, and finalize rules.

The branch set is:

```text
1. land
2. river
3. sea
4. estuary
```

## Shared Per-Window Flow

Every branch starts from the same local window preprocessing:

```text
1. Start from the current working RGB / height / invalid state.
2. Crop the current 1K window.
3. Run local KNN small-hole fill inside the window.
4. Dilate the remaining invalid mask inside the window.
5. Build branch-specific visual_mask and writeback_mask from the local
   post-KNN state.
6. Build the magenta NB2 input and review overlays.
7. Resolve prompt from tile type.
8. Run serial NB2 candidates.
9. Run branch-specific review / hard-fail gates on raw_output.
10. Stop at the first accepted candidate.
11. Run branch-specific finalize.
12. Emit canonical accepted-result outputs.
```

## Round Semantics

Stage 2 window repair is an iterative round-based process.

Rules:

```text
1. The current batch of accepted windows can be treated as one repair round.
2. After a round is written back, that written-back canvas becomes the source of
   truth for the next round.
3. In the next round, all future windows, regardless of tile type, must sample
   their local inputs from the latest written-back canvas state.
4. This re-sampling rule is not limited to river windows and not limited to the
   current batch only.
5. The minimum required re-sampled inputs are:
   - rgb
   - invalid
6. If later tasks require additional masks or state layers to change together,
   those layers must also be regenerated from the latest written-back canvas
   before subsequent window export / generation.
```

Clarification:

```text
- The currently completed windows may be viewed as round 0 of the iterative
  repair flow.
- Their original exported inputs may still have come from the initial canvas.
- The important hard rule is about all later rounds:
  future windows must use the latest post-writeback canvas, not the original
  initial canvas.
```

## Next-Round Window Selection

Starting a new repair round begins immediately after the previous round's
writeback has finished.

Window-source rule:

```text
1. The candidate source set for the next round is:
   outputs/birmingham/stage2/develop/estuary_bfs_clusters_v1/tables/center_river_windows.json
2. Do not replace this source set with a newly re-derived window list.
3. Do not restrict the source set further to only "pure river" windows unless a
   later task explicitly says so.
4. Tile type continues to use the already assigned classification from the
   window-export / labeling stage; it is not recomputed from the newest canvas
   just for candidate-set membership.
```

Exclusion / carry-over rule:

```text
1. Remove windows that were successfully completed in any previous round.
2. A window that failed generation/review in an earlier round is not removed;
   it silently falls back into the next round's candidate pool.
3. Therefore "remaining windows" means:
   center_river_windows source set
   minus all historically successful windows
   plus any historically failed windows that are still in that source set.
```

Batch-selection rule:

```text
1. The next-round batch must be chosen from the filtered candidate set above.
2. The chosen batch must satisfy a hard geometric constraint:
   full 1K window boxes are pairwise non-overlapping.
3. This is not a soft preference and not "try to avoid overlap";
   overlap is forbidden.
4. If multiple valid batches exist, any later ranking/priority rule is applied
   only after this non-overlap constraint is enforced.
```

Operational interpretation:

```text
- Previous round writeback updates the working canvas state.
- Next-round window selection uses the fixed center_river_windows source set
  with success-window exclusion.
- After that selection, all local inputs for the chosen windows are re-sampled
  from the latest post-writeback canvas state.
```

## Local Geometry

```text
center_box
- the planner center half of the 1K window
- size = 512 x 512 in the current 1K plan

center_expanded
- center_box expanded by 8 px

check_region
- center_expanded expanded again by 128 px

sea_mask
- current-window crop of Stage 1 boundary_outside_mask

river_mask
- current-window crop of Stage 1 river mask
```

## Type Determination

Tile type is determined from the current window only.

Definitions:

```text
center_river_window
- center_box intersects Stage 1 river_mask

sea_context
- sea_mask has any pixel in check_region

river_context
- river_mask has any pixel in check_region

local_mouth_proxy_pixels
- diagnostic score:
  (sea & dilate(river, r)).sum() + (river & dilate(sea, r)).sum()
- used for inspection / ranking, not as the primary branch rule
```

Type rule:

```text
1. estuary
   - center_river_window
   - sea_context

2. river
   - center_river_window
   - not sea_context

3. sea
   - sea_context
   - not center_river_window

4. land
   - not sea_context
   - not center_river_window
```

Interpretation:

```text
- river / estuary are anchored on the repair center, not on whole-window river
  pixels somewhere else in the crop
- sea means coastline / sea-boundary related in the current tile
- estuary means the repair center is river-related and the same local expanded
  context also contains sea / outside-boundary context
```

## Estuary Scheduling

River / estuary scheduling uses the center-region graph.

Center-region graph:

```text
node set
- all windows with center_river_window == true

edge rule
- two nodes are adjacent if their center_box rectangles overlap or touch
```

Estuary nodes and clusters:

```text
estuary node
- any center_river_window with sea_context == true

estuary cluster
- connected component of estuary nodes under the center-region adjacency rule
```

BFS rule:

```text
1. For each estuary cluster, root candidates are restricted to that cluster's
   estuary windows.
2. For each root candidate, run BFS on the full connected component of the
   center-region graph that contains the cluster.
3. Choose the root that maximizes BFS tree depth.
4. Use the resulting BFS depth / longest path as the estuary scheduling order.
```

## Branch Matrix

### Land

Type:

```text
not sea_context
not center_river_window
```

Prompt:

```text
prompt_magenta_land_v1.txt
```

Mask policy:

```text
visual_mask
- local remaining-invalid after KNN, then dilate3

writeback_mask
- same local invalid basis without sea-side padding
```

Review policy:

```text
- generic outside / residual protection only
- hard_edge_vlm_gate: disabled
- river_color_gate: disabled
```

Finalize policy:

```text
- no SAM3 river extension
- accepted result writes back only on the land-branch final mask
- height finalize follows later; current mainline only finalizes RGB here
```

### River

Type:

```text
center_river_window
not sea_context
```

Prompt:

```text
prompt_magenta_land_river_color_locked_v2.txt
```

Mask policy:

```text
visual_mask
- local remaining-invalid after KNN, then dilate3

writeback_mask
- normal local writeback mask with no sea-side pad
```

Review policy:

```text
- generic outside / residual protection
- hard_edge_vlm_gate: disabled
- river_color_gate: enabled when the local Stage 1 river-core crop is non-empty
```

River reviewer sampling rule:

```text
- sample on raw_output
- sample region = whole cropped Stage 1 river_mask_eroded_core
- never sample on river_core & visual_mask
- never sample on a pre-finalize writeback composite
```

Finalize policy:

```text
1. Review must pass on raw_output.
2. Run SAM3 on the accepted raw_output.
3. Decode the packed mask with the current little-endian 8765 convention.
4. final_invalid_for_writeback = current_invalid OR corrected_sam_river_mask
5. final_writeback_mask = normal_writeback_policy(final_invalid_for_writeback)
6. final_writeback_composite = original + raw_output[final_writeback_mask]
7. Current mainline finalizes RGB only.
```

### Sea

Type:

```text
sea_context
not center_river_window
```

Prompt:

```text
prompt_magenta_sea_v1.txt
```

Mask policy:

```text
visual_mask
- dilate3 OR local sea-side pad32

writeback_mask
- dilate3 OR local sea-side pad64
```

Review policy:

```text
- region_threshold_gate: enabled in sea_quality mode
- hard_edge_vlm_gate: enabled
- river_color_gate: disabled
```

Current hard-fail thresholds:

```text
sea_p95_maxchan >= 15.0
sea_changed_gt10_ratio >= 0.07
```

Finalize policy:

```text
- no SAM3 river extension
- accepted result writes back with the sea-branch final_writeback_mask
```

### Estuary

Type:

```text
center_river_window
sea_context
```

Prompt:

```text
prompt_magenta_estuary_v1.txt
```

Required behavior:

```text
- jointly constrain river-water continuity
- jointly constrain sea-water continuity
- preserve mouth geometry
- do not treat estuary as plain sea or plain river
```

Mask policy:

```text
visual_mask
- start from the sea-branch mask rule

writeback_mask
- start from the sea-branch writeback rule, then allow river-region SAM
  extension after review
```

Review policy:

```text
- region_threshold_gate: enabled in sea_quality mode
- hard_edge_vlm_gate: enabled
- river_color_gate: enabled when the local river-core crop is non-empty
```

Finalize policy:

```text
1. Review must pass on raw_output.
2. Run SAM3 on the accepted raw_output.
3. Extend final_invalid_for_writeback with the corrected SAM river region.
4. Recompute final_writeback_mask from that combined invalid basis.
5. Write back accepted raw_output on the final estuary mask.
6. Current mainline finalizes RGB only.
```

## Candidate Loop

```text
1. Resolve prompt from tile_type.
2. Generate one candidate.
3. Run the enabled hard-fail gates for this tile_type.
4. If the candidate is rejected, try the next serial candidate.
5. Stop at the first accepted candidate.
6. Run the branch-specific finalize policy.
7. Persist canonical accepted-result outputs.
```

## Canonical Outputs

Accepted results expose one canonical finalized result:

```text
- raw_output
- final_invalid_for_writeback
- final_writeback_mask
- final_writeback_composite
- sam_mask
```

Compatibility aliases, if kept, must point to the canonical result:

```text
- writeback_mask == final_writeback_mask
- writeback_composite == final_writeback_composite
- visualmask_composite == final_writeback_composite
```

Pre-review helper artifacts:

```text
- review.png may show original / input / overlay / raw_output
- it is not a finalized composite
- it must not be treated as the accepted writeback result
```
