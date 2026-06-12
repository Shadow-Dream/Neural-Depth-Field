# ScanNet Cross-Dataset Generalization Plan

Date: 2026-06-12

This note records the ScanNet data contract and the proposed benchmark/training
protocol for testing Neural Depth Field adaptation outside the satellite
height-map setting.

## Data Layout

Dataset root:

```text
/data/dataset/scannet/scannet_2d
```

Each scene directory has the following useful files:

```text
sceneXXXX_YY/
  color/*.jpg
  depth/*.png
  pose/*.txt
  depth_intrinsic.txt
  intrinsic.txt
  axis_align_matrix.txt
  frame.txt
  key_frames.txt
  point.ply
  bev/color.png
  bev/depth.exr
  bev/info.json
```

Observed sample statistics:

- scene count: 1513
- RGB size: 1296 x 968
- depth size: 640 x 480
- depth type: uint16 PNG, millimeters
- depth validity: depth > 0
- sampled valid-ratio distribution over 1000 frames:
  - min 0.5555
  - p1 0.6595
  - p5 0.7481
  - p10 0.7962
  - median 0.9103
  - mean 0.8921
  - p90 0.9663
- sampled depth range:
  - min-depth p50 about 0.935 m
  - max-depth p50 about 3.415 m
  - max-depth p95 about 7.531 m
  - max-depth max about 9.988 m

`frame.txt` lists the intended frame ids. Some scenes have fewer ids in
`frame.txt` than files on disk, so preprocessing should use the intersection of
`frame.txt`, `color`, `depth`, and `pose`.

## RGB-Depth Alignment

The depth intrinsics correspond to the depth image, not the color image. The
reference loader at

```text
/data/data_alisa/project/3dvlm/mymoe/datasets/scannet.py
```

uses:

```python
depth_m = depth_png / 1000.0
K = np.loadtxt("depth_intrinsic.txt")
pose = np.loadtxt("pose/{frame}.txt")
axis_align = np.loadtxt("axis_align_matrix.txt")
world_pose = axis_align @ pose
```

The safest canonical preprocessing choice is:

- downsample RGB from 1296 x 968 to 640 x 480;
- keep depth unchanged at 640 x 480;
- use `depth_intrinsic.txt` directly;
- keep metric depth in meters.

This avoids resampling depth into the color camera frame and avoids inventing a
new color intrinsic unless later experiments need full-resolution RGB.

## Depth to 3D

For a valid depth pixel `(u, v)` with metric depth `z`:

```text
x_cam = (u - cx) * z / fx
y_cam = (v - cy) * z / fy
z_cam = z
p_cam = [x_cam, y_cam, z_cam, 1]^T
p_world = axis_align_matrix @ pose @ p_cam
```

The pose files are camera-to-world transforms in ScanNet convention, and the
axis alignment brings the scene into the aligned scene coordinate frame used by
`point.ply`.

Depth direction for InfiniDepth remains normal perspective depth along camera
z. This differs from the Birmingham height setting, where the pipeline converts
height into an artificial camera depth via `camera_height - height`.

## InfiniDepth Conversion

InfiniDepth's generic depth-estimation dataset expects:

- RGB float in `[0, 1]`;
- depth in meters;
- valid mask from `depth > 1e-6`;
- disparity as `1 / depth`;
- prompt depth and prompt disparity with invalid locations set to zero.

For ScanNet:

```text
depth_m = uint16_png / 1000.0
valid = depth_m > 0
disparity = 1 / depth_m on valid pixels, else 0
prompt_depth = masked training depth
prompt_disparity = 1 / prompt_depth on prompt-valid pixels, else 0
```

Do not reuse Birmingham's height-to-depth conversion. ScanNet is already a
perspective metric-depth dataset.

## Preprocessing Plan

Create a compact derived workspace, for example:

```text
outputs/scannet/ndf_generalization_v1/
  manifests/
  frames/
  masks_3d/
  reviews/
```

Stage A: scene/frame manifest.

- Iterate over scenes.
- Read `frame.txt` when present.
- Keep only frame ids where color, depth, and pose all exist.
- Read depth cheaply and record:
  - valid ratio;
  - min/median/max depth;
  - finite pose check;
  - image/depth sizes.
- Filter frames:
  - valid ratio >= 0.50 for training;
  - valid ratio >= 0.70 for evaluation;
  - depth max between about 0.5 m and 10 m unless a scene-specific exception is needed;
  - pose matrix finite and non-singular.
- Subsample frames per scene by motion and coverage:
  - first pass: use every 20th or 50th valid frame;
  - better pass: keep a frame only if camera center moved > 0.10 m or rotated > 5 degrees from the previous kept frame.

Stage B: canonical frame export.

- Resize RGB to 640 x 480.
- Keep depth as 640 x 480.
- Save compact entries as PNG/JPEG plus JSON manifest paths, or as NPZ shards if random access becomes a bottleneck.
- Do not duplicate all frames initially; keep source paths in manifests and only materialize benchmark masks/results.

Stage C: 3D heldout region generation.

For each eval scene:

1. Build a valid point sample from a subset of frames or load `point.ply`.
2. Estimate scene bounds using robust percentiles.
3. Sample `K` 3D regions inside occupied space:
   - axis-aligned boxes are simplest and reproducible;
   - suggested sizes: 0.3 m, 0.5 m, 0.8 m edge length;
   - reject boxes with too few visible pixels across selected frames;
   - reject boxes too close to image/depth borders in most views.
4. For each frame, back-project valid depth pixels and mark pixels whose
   aligned world point falls inside the 3D heldout box.
5. Remove those pixels from `prompt_depth` and `prompt_mask`, but keep original
   depth as ground truth for evaluation.

This creates a true all-view missing-region benchmark: a 3D volume is removed
from every view where it appears.

Stage D: random 2D masks.

Also generate ordinary per-image masks:

- random rectangles;
- random blob masks;
- ScanNet native missing-depth masks transferred from other frames.

These evaluate single-view inpainting behavior and should be reported
separately from the 3D heldout benchmark.

## Benchmark Protocol

Report at least four evaluation groups.

### 1. 3D Global Heldout

Remove the same 3D region from every selected view of a scene. Evaluate only
pixels whose original valid depth back-projects into the heldout region.

Metrics:

- depth MAE / RMSE / AbsRel;
- inverse-depth MAE;
- threshold accuracy if useful: delta < 1.05, 1.10, 1.25;
- normal error from local depth-to-point normals;
- 3D point error after backprojection.

This is the closest ScanNet analog of satellite missing geometry.

### 2. Partial-View Missing

Remove heldout-box pixels from only a subset of views and leave other views
intact. Evaluate the masked views.

This tests whether training can use multi-view evidence when some views still
observe the geometry. It should be labeled separately because it is easier than
all-view missing geometry.

### 3. Random 2D Missing

Apply image-space masks without regard to 3D consistency. Evaluate masked
pixels per image.

This is useful for comparison with standard depth-completion baselines, but it
does not test true scene-level missing geometry.

### 4. Observed-Region Stability

Evaluate predictions on visible prompt-supported pixels outside heldout masks.

Metrics:

- visible-region MAE;
- boundary-band MAE near heldout edges;
- scale drift per frame;
- overlap consistency between neighboring views.

This is important because the method should complete holes without damaging
known geometry.

## Training Matrix

Use a staged matrix so the paper can answer both adaptation and data-scale
questions.

Training should keep the existing InfiniDepth objective as the default baseline:
sampled-query MAE on warped disparity, with prompt points supplied through
`prompt_mask`. Heldout pixels are removed from prompts and, for benchmark
training/evaluation splits, from training targets. Do not add a separate
masked-region self/prior loss by default. Multi-view consistency is a separate
ablation and requires a ScanNet-specific visibility-gated implementation; the
Birmingham overlap branch assumes paired orthographic height windows and cannot
be reused directly.

### A. Per-Scene Adaptation

Train or fine-tune one model per ScanNet scene.

Purpose:

- closest to the "scene-level implicit field" claim;
- tests how much a fixed scene's sparse evidence can adapt the field;
- best first experiment because it is cheap and interpretable.

Suggested setup:

- 5 to 10 scenes;
- 50 to 200 frames per scene;
- 3D heldout boxes fixed before training;
- prompt depth removes heldout pixels from every frame;
- train for a small fixed step budget.

### B. Multi-Scene Few-Scene Adaptation

Train one model on a small set of scenes and evaluate held-out scenes or held-out
regions.

Purpose:

- tests whether the adaptation learns ScanNet-domain priors rather than only
  memorizing one scene;
- useful bridge between per-scene and whole-dataset training.

Suggested scales:

- 1 scene;
- 5 scenes;
- 20 scenes;
- 100 scenes.

Keep frames per scene fixed so the data-breadth effect is measurable.

### C. Full-Dataset Domain Adaptation

Train on many scenes and evaluate held-out scenes.

Purpose:

- tests cross-dataset/domain adaptation from satellite to indoor RGB-D;
- gives strongest "generalization" result if compute allows.

This should come after the per-scene protocol is working, because debugging
full ScanNet directly will hide protocol errors.

### D. Test-Time Adaptation

For a new held-out scene, start from:

- pretrained InfiniDepth;
- ScanNet-domain adapted checkpoint;
- satellite D2 checkpoint if useful as an OOD stress test.

Then adapt on that scene's observed pixels with 3D heldout regions masked.

This directly supports the paper claim: a depth estimator can be adapted as a
scene-level implicit field.

## Recommended First Experiment

Start with:

- 5 ScanNet scenes;
- 100 frames per scene selected by motion;
- 3 heldout 3D boxes per scene;
- box sizes 0.3 m, 0.5 m, 0.8 m;
- per-scene adaptation;
- compare:
  - raw pretrained InfiniDepth_DepthSensor;
  - prompt-depth inference only;
  - NDF fine-tuned on observed pixels;
  - NDF + random 2D masks;
  - NDF fine-tuned with 3D heldout boxes excluded from prompts/targets;
  - optional NDF + ScanNet visibility-gated multiview consistency.

If this works, scale to the data-breadth experiment:

```text
train scenes: 1, 5, 20, 100
eval scenes: fixed 10 held-out scenes
metrics: 3D global heldout + random 2D missing + observed stability
```

## Main Risks

- RGB and depth are different native resolutions. Use depth resolution as the
  canonical frame unless a later step explicitly calibrates color intrinsics.
- Some frames listed on disk may not be in `frame.txt`; use the intersection.
- Depth zeros are missing values, not real zero depth.
- ScanNet valid geometry may still be noisy near reflective/transparent
  surfaces; reject heldout boxes with unstable depth or very low multi-view
  support.
- Do not mix the all-view 3D heldout benchmark with partial-view missing
  geometry; they answer different questions.
