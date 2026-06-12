# ScanNet Training and Evaluation Scheme

Date: 2026-06-12

This document records the ScanNet cross-dataset generalization experiment
scheme for the NDF/InfiniDepth paper. It is written to match the current
InfiniDepth training code rather than proposing new losses by default.

## Code Facts

The current InfiniDepth training path uses sampled query supervision.

- `training/model/depth_estimation/infinidepth/model.py`
  - `forward_train_batch` reads `sampled_<geometry_type>` and
    `sampled_coord_<geometry_type>`.
  - For the Birmingham/DepthSensor config, `geometry_type` is `disparity`.
  - It predicts sampled query disparity and applies `self.criterion`.
- `training/model/depth_estimation/utils/loss.py`
  - `MAELoss` computes masked/weighted MAE.
  - The valid target condition is finite, positive, and `<= 10.0`.
- `training/dataset/depth_estimation/transform.py`
  - `RapidSampleQueryPairs` samples target query points from `mask` and
    `disparity_mask`.
  - `RandomSample` sparsifies `prompt_mask`.

Therefore the default ScanNet experiment should not introduce a new
masked-region self/prior loss. Heldout behavior should be controlled by the
dataset masks:

- `prompt_mask`: controls what depth is provided as input prompt.
- `mask` / `disparity_mask`: controls what pixels can become supervised target
  queries.
- heldout GT depth: kept outside the training batch and used only by the eval
  script.

The existing Birmingham `overlap_consistency_weight` branch is not directly
portable to ScanNet. It assumes paired top-down height windows and computes
height via `camera_height_m - depth`. ScanNet needs a separate
visibility-gated multiview implementation if consistency is used.

## Goals

The ScanNet experiments should answer four questions.

1. How well does the existing pretrained / Birmingham-finetuned model transfer
   to ScanNet without training?
2. Can per-scene adaptation complete a 3D region that is removed from all
   views?
3. Can adaptation exploit cases where the region is missing in only some views
   but observed in others?
4. How do scene count and data breadth affect performance?

## Data Contract

Raw root:

```text
/data/dataset/scannet/scannet_2d
```

Per-scene layout:

```text
sceneXXXX_YY/
  color/*.jpg
  depth/*.png
  pose/*.txt
  depth_intrinsic.txt
  intrinsic.txt
  axis_align_matrix.txt
  frame.txt
  point.ply
```

Canonical frame format:

- RGB is resized from `1296 x 968` to depth resolution `640 x 480`.
- Depth stays at `640 x 480`.
- Depth is `uint16` millimeters in the raw PNG.
- Metric depth is `depth_m = depth_png / 1000.0`.
- Valid depth is `depth_m > 0`.
- Disparity is `1.0 / depth_m` on valid pixels, else zero.

Backprojection for pixel `(u, v)`:

```text
x_cam = (u - cx) * z / fx
y_cam = (v - cy) * z / fy
z_cam = z
p_world = axis_align_matrix @ pose @ [x_cam, y_cam, z_cam, 1]^T
```

Use `depth_intrinsic.txt` with depth-resolution pixels. Use
`axis_align_matrix @ pose` to match the aligned scene frame used by ScanNet
point clouds.

## Preprocessing

Recommended derived output root:

```text
outputs/scannet/ndf_generalization_v1/
  manifests/
  masks_3d/
  cached_stats/
  reviews/
```

Stage A: build scene/frame manifests.

- Iterate all scene directories.
- Use the intersection of `frame.txt`, `color`, `depth`, and `pose`.
- Record per-frame stats:
  - valid depth ratio;
  - min/median/max depth;
  - finite pose check;
  - RGB and depth image sizes.
- Filter frames with data-driven thresholds:
  - training valid-ratio threshold from full ScanNet statistics, with `0.50`
    only as a provisional initial floor to be validated;
  - evaluation valid-ratio threshold from full ScanNet statistics, with `0.70`
    only as a provisional initial floor to be validated;
  - depth range checked against dataset quantiles instead of fixed guesses.
- The provisional `0.50` / `0.70` valid-ratio floors must be checked before
  being fixed in the benchmark. Specifically, after applying them, report:
  - remaining scenes;
  - remaining frames per scene;
  - retained frame ratio;
  - retained camera trajectory coverage;
  - retained visible pixels for each candidate heldout box.
  If these floors remove too many useful views, break scene trajectories, or
  leave heldout boxes with too little multi-view coverage, they are not valid
  benchmark thresholds. In that case, replace them with thresholds chosen from
  the empirical distribution, preferably per-scene or per-split quantiles, and
  record the retained coverage statistics in the manifest.
- Subsample frames by motion:
  - keep a frame when camera translation changes by at least `0.10 m`, or
    rotation changes by at least `5 deg`;
  - optionally cap frames per scene for smoke runs.

Stage B: estimate data-driven visibility thresholds.

- Sample pairs of nearby frames in the same scene.
- Backproject valid depth from view `i` and project into view `j`.
- Compare projected z with observed `depth_j`.
- Collect:
  - absolute residual `r_z = |z_proj - depth_j|`;
  - relative residual `r_rel = r_z / depth_j`;
  - local depth gradient / discontinuity statistics.
- Choose visibility gates from quantiles, for example p95 or p97.5 of clean
  reprojection residuals. Do not use hard-coded thresholds such as 0.5 or 0.7
  without this profiling step.

Stage C: generate 3D heldout boxes.

For each eval scene:

1. Build an occupied point sample from selected frames or `point.ply`.
2. Estimate robust scene bounds.
3. Sample 3D axis-aligned boxes in occupied space.
4. Suggested box sizes for first run: `0.3 m`, `0.5 m`, `0.8 m`.
5. Reject boxes that:
   - have too few visible pixels;
   - appear in too few frames;
   - sit mostly near image borders;
   - lie in unstable/noisy depth regions.
6. Save selected boxes and per-frame masks.

For each frame, a pixel is in the heldout mask if its original valid depth
backprojects into the selected 3D box.

Stage D: generate random 2D masks.

Also generate image-space masks for comparison:

- random rectangles;
- random blobs;
- masks matching native missing-depth shapes.

These are not the main 3D benchmark, but they are useful for comparing with
ordinary depth completion protocols.

## Dataset Adapter

The ScanNet dataset class should emit fields compatible with the current
InfiniDepth transforms:

```text
image
depth
mask
disparity
disparity_mask
prompt_depth
prompt_disparity
prompt_mask
image_name
image_path
scene_id
frame_id
intrinsics
pose
axis_align_matrix
heldout_mask
```

Rules for masks:

- Observed non-heldout valid pixels:
  - included in `prompt_mask`;
  - included in `mask` and `disparity_mask`.
- Strict all-view heldout pixels:
  - excluded from `prompt_mask`;
  - excluded from training `mask` and `disparity_mask`;
  - retained in eval GT outside the training sample.
- Partial-view missing pixels:
  - excluded from selected missing views;
  - retained in selected observed views.
- Native ScanNet zero-depth pixels:
  - excluded everywhere unless used as a separate native-missing benchmark.

This avoids target leakage: heldout pixels must not be sampled by
`RapidSampleQueryPairs` during training.

## Main Training Objective

Default objective for M2/M3/M4/M5:

```text
L_main = MAE(pred_sampled_disparity, warped_gt_sampled_disparity)
```

Use the existing InfiniDepth code path:

- `geometry_type: disparity`
- `RapidSampleQueryPairs(sample_q=100000, geometry_type=disparity)`
- `RandomSample(pts_range=[50, 2500])` for train prompts
- deterministic `RandomSample(pts_num=1500)` for eval prompts
- `MAELoss` as criterion

For smoke/debug runs, reduce `sample_q` to `4096` or `16384`.

Do not add a masked-region prior/self loss. If a region is truly held out, it
has no training target in the strict benchmark.

## Mask Augmentation

Training should include random mask augmentation to make adaptation better
matched to the inpainting task.

The preferred augmentation is mask transfer:

```text
base observed mask = native ScanNet valid depth mask
augmented missing mask = transformed missing/invalid mask from another sample
training prompt mask = base observed mask - augmented missing mask
training target mask = base observed mask, except fixed eval-heldout pixels
```

This means random transferred masks remove input prompt points but can remain
supervised target pixels during ordinary training augmentation. Fixed eval
heldout masks are different: they must be excluded from both prompt and target
for training, otherwise the benchmark leaks ground truth.

Mask-transfer sources:

- native invalid masks from other ScanNet frames;
- random rectangles/blobs for controlled synthetic holes;
- optionally fixed-size 3D projected masks from non-eval regions.

Mask augmentation should be bounded and audited:

- cap removed prompt ratio per frame;
- keep a minimum number of prompt points after augmentation;
- avoid masks that remove almost the entire image;
- log augmented prompt ratio and skipped augmentation ratio.

This mirrors the existing Birmingham-style mask swapping idea but adapts it to
ScanNet frames and native ScanNet invalid-depth shapes.

## Consistency Training Objective

Consistency loss is not omitted from the overall research plan; it is separated
from the default objective because the existing Birmingham implementation is not
valid for ScanNet.

For ScanNet, the full training objective for the consistency experiment should
be:

```text
L_total = L_main + lambda_mv * L_mv
```

where `L_main` is the existing sampled-query MAE described above, and `L_mv` is
a new ScanNet-specific visibility-gated multiview consistency loss.

Do not reuse the Birmingham `overlap_consistency_weight` branch directly. That
branch assumes paired top-down height windows and computes:

```text
height = camera_height_m - metric_depth
L_overlap = SmoothL1((height_a - height_b) / height_scale_m)
```

ScanNet has perspective RGB-D views, arbitrary camera poses, and occlusion, so
the consistency target must be constructed through 3D projection and an
observed-depth visibility gate.

Recommended first ScanNet consistency loss:

```text
For a sampled pixel p_i in view i:
  predict depth d_i
  backproject p_i, d_i to 3D
  project the 3D point into view j
  if projected pixel is inside view j
     and view j has observed depth
     and |z_projected - depth_j| passes the data-driven visibility gate:
       add SmoothL1(predicted geometry from view i, observed geometry in view j)
```

In formula form:

```text
L_mv = mean_{valid i->j} SmoothL1((z_i_to_j - z_j_obs) / tau_z)
```

or, equivalently in 3D:

```text
L_mv_3d = mean_{valid i->j} SmoothL1(||P_i_pred - P_j_obs|| / tau_3d)
```

The first implementation should use observed-depth teacher consistency only:

- one missing/predicted view can be supervised by another observed view;
- observed-to-hidden and hidden-to-observed cases are covered whenever one side
  has reliable observed geometry;
- hidden-hidden prediction consistency should be skipped in the first version,
  because it can reinforce wrong geometry.

`tau_z`, `tau_rel`, or `tau_3d` must be estimated from ScanNet reprojection
statistics, not hand-picked. If the visibility gate rejects too many candidate
pairs, report that rejection ratio and relax/redefine the gate from the data
distribution.

This is the planned extra training loss. No additional masked-region prior loss
is part of the training objective.

## Training Matrix

### M0: Pretrained Zero-Shot

Status: already completed as an existing baseline. Do not schedule a duplicate
training run.

- Checkpoint: pretrained InfiniDepth_DepthSensor.
- No ScanNet training.
- Reuse the existing checkpoint/results. Only run additional ScanNet evaluation
  if the new 3D heldout manifest or metrics require it.
- Purpose: cross-dataset lower bound.

### M1: Birmingham D2 Zero-Shot

Status: already completed as an existing baseline. Do not schedule a duplicate
training run.

- Checkpoint: Birmingham D2 overlap-consistency checkpoint.
- No ScanNet training.
- Reuse the existing checkpoint/results. Only run additional ScanNet evaluation
  if the new 3D heldout manifest or metrics require it.
- Purpose: test whether satellite fine-tuning helps or hurts indoor RGB-D.

### M2: Per-Scene Adaptation

- One model per ScanNet scene.
- Heldout boxes are fixed before training.
- Heldout pixels are excluded from prompts and training targets.
- Train only on observed pixels from the same scene.
- Purpose: closest test of the scene-level implicit field claim.

Recommended first setting:

```text
scenes: 5
frames per scene: 100
heldout boxes per scene: 3
box sizes: 0.3 m, 0.5 m, 0.8 m
sample_q: 100000 after smoke validation
prompt train: random 50-2500 points
prompt eval: deterministic 1500 points
```

### M3: Partial-View Missing Adaptation

- Use the same 3D boxes.
- Remove box pixels from only a subset of frames.
- Keep other views observed.
- Evaluate only the masked views.
- Purpose: test whether the model benefits from geometry observed in other
  views under the existing sampled MAE objective.

This is easier than all-view heldout and must be reported separately.

### M4: Few-Scene Adaptation

- Train one model over multiple scenes.
- Suggested scene counts:

```text
1, 5, 20, 100
```

- Keep frames per scene fixed.
- Evaluate on fixed held-out scenes and/or heldout regions.
- Purpose: measure data breadth and domain adaptation effect.

### M5: Full ScanNet Domain Adaptation

- Train on many ScanNet scenes.
- Evaluate on held-out scenes.
- Purpose: strongest domain-adaptation setting if compute allows.

Run this only after the per-scene and few-scene protocols are validated.

### M6: Visibility-Gated Multiview Consistency Ablation

This is optional and should not be part of the default baseline.

The Birmingham overlap-consistency branch must not be reused directly. A
ScanNet version should:

1. sample corresponding cross-view candidate points;
2. project/backproject using ScanNet intrinsics and poses;
3. keep only points passing a data-driven z-buffer/visibility gate;
4. apply consistency only where the projected point is likely the same visible
   surface.

First implementation should use observed-depth teacher consistency:

```text
view i prediction -> 3D -> project into view j
if view j has observed valid depth and passes visibility gate:
  supervise view i prediction against view j observed geometry
```

Avoid hidden-hidden pred-pred consistency in the first version because it can
reinforce wrong completions.

## Evaluation Metrics

Evaluation has three required groups: the new all-view 3D heldout benchmark,
the old partial-view/fixed-mask benchmark, and observed-region stability
metrics.

### New Eval: All-View 3D Heldout

This is the primary new ScanNet benchmark.

For each selected scene, fixed 3D regions are chosen before training. Every
training frame that sees a selected region has the corresponding pixels removed
from both prompt and target masks during training. Ground-truth depth is kept
only in the evaluation manifest.

This evaluates generalization when the corresponding 3D geometry is completely
missing from the training observations.

Report all heldout depth, 3D geometry, and multiview metrics on these fixed 3D
regions.

### Old Eval: Partial-View / Fixed 2D Heldout

Keep the older evaluation setting as a separate benchmark.

Some valid pixels in some images are fixed as heldout during training. Other
views may still contain the same underlying 3D geometry. This evaluates
generalization when the geometry is partially missing from the observed view
set, and it should not be mixed with the all-view 3D heldout numbers.

Report the same depth metrics on these fixed per-image heldout pixels, plus
metrics that measure whether other views help recover the missing view.

The detailed metrics below apply to both missing-region benchmarks unless
otherwise stated.

### 1. Heldout Depth Accuracy

Computed only on pixels whose original valid ScanNet depth falls inside the
heldout 3D region.

```text
Depth MAE
Depth RMSE
AbsRel
Inverse-depth MAE
delta < 1.05
delta < 1.10
delta < 1.25
```

Report both depth and inverse-depth metrics because the model trains in
disparity space.

### 2. 3D Geometry Accuracy

Backproject prediction and GT depth into 3D.

```text
Point L2 error
Camera-ray depth error
Normal angle error
```

Normal metrics should only be computed where local GT neighborhoods are valid
and not dominated by native ScanNet missing depth.

### 3. Observed-Region Stability

Evaluate outside heldout masks on prompt-supported visible pixels.

```text
Visible MAE
Visible AbsRel
Boundary-band MAE
Scale drift per frame
```

Boundary bands:

```text
band_r = dilate(heldout_mask, r) - heldout_mask
r in {5, 10, 20} pixels
```

This checks whether completion damages known geometry.

### 4. Multiview Consistency Metrics

These can be evaluation-only metrics before being used as training losses.

Use the data-driven visibility gates from preprocessing.

```text
MV observed z-MAE
MV observed AbsRel
MV pred-pred z-MAE
valid correspondence ratio
occlusion rejection ratio
```

Report observed-depth consistency and pred-pred consistency separately.

## Aggregation

Do not pool all pixels into one global average only. Use hierarchical
aggregation:

```text
pixel -> frame -> box -> scene -> dataset
```

For paper tables:

- report scene-level mean;
- report dataset-level mean;
- include standard deviation or confidence interval across scenes.

For ablations:

- use the same scene/frame/box manifest;
- use the same prompt sampling seed for eval;
- report all-view heldout and partial-view missing separately.

## Recommended First Milestone

Implement and run:

1. ScanNet manifest builder.
2. ScanNet dataset adapter emitting InfiniDepth-compatible fields.
3. 3D heldout box/mask generator.
4. Eval script for heldout depth metrics.
5. Reuse completed M0/M1 baselines; do not retrain or duplicate them.
6. Run M0/M1 only through any new ScanNet heldout evaluation script if the
   manifest/metric definition changed.
7. M2 per-scene adaptation on 5 scenes.

Only after this works:

8. Partial-view missing benchmark.
9. Few-scene data breadth curve.
10. Visibility-gated multiview consistency ablation.

This order keeps the experiment faithful to the existing training code and
prevents the paper from depending on an unvalidated new multiview loss.

When moving from smoke runs to full runs, launch independent experiments in
parallel on available GPUs to collect results faster. On the Pro 6000 machine,
use the verified environment:

```text
/data/data_jyz/uav/envs/infinidepth-py312-cu128/bin/python
```

Prefer assigning different scenes, seeds, mask settings, or ablation variants to
separate free GPUs. Do not duplicate the already completed M0/M1 baselines; only
reuse them for new evaluation manifests or metrics.
