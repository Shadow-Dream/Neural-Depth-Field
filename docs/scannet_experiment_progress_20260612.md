# ScanNet Experiment Progress

Date: 2026-06-12

This log records concrete artifacts produced while executing the ScanNet
experiment plan.

## Stage A: Frame Manifest and Validity Statistics

Script:

```text
scripts/scannet/01_build_scannet_frame_manifest.py
```

Smoke run:

```bash
python3 scripts/scannet/01_build_scannet_frame_manifest.py \
  --max-scenes 3 \
  --max-frames-per-scene 20 \
  --frame-step 10 \
  --check-rgb-size
```

Smoke artifacts:

```text
outputs/scannet/ndf_generalization_v1/manifests/frames_s3_step10_maxf20.jsonl
outputs/scannet/ndf_generalization_v1/manifests/scenes_s3_step10_maxf20.json
outputs/scannet/ndf_generalization_v1/cached_stats/summary_s3_step10_maxf20.json
```

Smoke result:

- scenes: 3
- frames: 60
- depth size: 640 x 480
- RGB size check passed for sampled frames
- provisional `0.50` train floor retained all sampled frames
- provisional `0.70` eval floor retained all sampled frames

Broader sampled run:

```bash
python3 scripts/scannet/01_build_scannet_frame_manifest.py \
  --max-scenes 100 \
  --max-frames-per-scene 100 \
  --frame-step 20
```

Broader sampled artifacts:

```text
outputs/scannet/ndf_generalization_v1/manifests/frames_s100_step20_maxf100.jsonl
outputs/scannet/ndf_generalization_v1/manifests/scenes_s100_step20_maxf100.json
outputs/scannet/ndf_generalization_v1/cached_stats/summary_s100_step20_maxf100.json
```

Broader sampled result:

- scenes: 100
- frames: 7142
- valid-ratio quantiles:
  - min: 0.4796
  - p01: 0.6605
  - p05: 0.7501
  - p10: 0.7912
  - p50: 0.9100
  - p90: 0.9638
  - p99: 0.9855
- depth max quantiles:
  - p50: 3.3315 m
  - p90: 6.2710 m
  - p95: 7.5309 m
  - p99: 9.4240 m
  - max: 9.9960 m

Threshold audit on the broader sampled run:

- provisional train floor `valid_ratio >= 0.50`:
  - retained frames: 7141 / 7142
  - retained frame ratio: 0.99986
  - retained scenes: 100 / 100
  - min frames per kept scene: 15
- provisional eval floor `valid_ratio >= 0.70`:
  - retained frames: 6990 / 7142
  - retained frame ratio: 0.97872
  - retained scenes: 100 / 100
  - min frames per kept scene: 15

Initial conclusion:

On this 100-scene sampled manifest, the provisional `0.50` and `0.70` floors do
not appear too strict. They should still be re-audited on the final selected
train/eval scenes and heldout boxes before being frozen.

## Stage C: 3D Heldout Mask Generation

Script:

```text
scripts/scannet/02_generate_scannet_3d_heldout_masks.py
```

Smoke run:

```bash
python3 scripts/scannet/02_generate_scannet_3d_heldout_masks.py \
  --frames-jsonl outputs/scannet/ndf_generalization_v1/manifests/frames_s100_step20_maxf100.jsonl \
  --run-name heldout3d_smoke_s2_f10_v1 \
  --max-scenes 2 \
  --max-frames-per-scene 10 \
  --boxes-per-scene 2 \
  --sample-stride 12 \
  --mask-stride 2 \
  --min-total-pixels 50 \
  --min-visible-frames 2 \
  --max-attempts 40
```

Smoke artifacts:

```text
outputs/scannet/ndf_generalization_v1/masks_3d/heldout3d_smoke_s2_f10_v1/summary.json
outputs/scannet/ndf_generalization_v1/masks_3d/heldout3d_smoke_s2_f10_v1/scene0000_00/box_*/
outputs/scannet/ndf_generalization_v1/masks_3d/heldout3d_smoke_s2_f10_v1/scene0000_01/box_*/
```

Smoke result:

- scene0000_00:
  - selected frames: 10
  - boxes: 2
  - box 0: size 0.3 m, total pixels 10205, visible frames 7
  - box 1: size 0.5 m, total pixels 20350, visible frames 4
- scene0000_01:
  - selected frames: 10
  - boxes: 2
  - box 0: size 0.3 m, total pixels 3624, visible frames 6
  - box 1: size 0.5 m, total pixels 11729, visible frames 5

The generated per-frame masks are 640 x 480 PNG files. Some frame masks are
empty, which is expected when a selected 3D box is not visible in that view.

## Next Immediate Steps

Non-smoke candidate run:

```bash
python3 scripts/scannet/02_generate_scannet_3d_heldout_masks.py \
  --frames-jsonl outputs/scannet/ndf_generalization_v1/manifests/frames_s100_step20_maxf100.jsonl \
  --run-name heldout3d_s5_f50_candidate_v1 \
  --max-scenes 5 \
  --max-frames-per-scene 50 \
  --boxes-per-scene 3 \
  --sample-stride 12 \
  --mask-stride 2 \
  --min-total-pixels 1000 \
  --min-visible-frames 5 \
  --max-attempts 100
```

Candidate artifacts:

```text
outputs/scannet/ndf_generalization_v1/masks_3d/heldout3d_s5_f50_candidate_v1/summary.json
```

Candidate result:

- scenes: 5
- boxes: 15
- mask PNG files: 747
- disk usage: 3.6 MB
- per-scene summary:
  - scene0000_00: 50 frames, box pixels 7771 / 18155 / 81887
  - scene0000_01: 50 frames, box pixels 5887 / 16711 / 33012
  - scene0000_02: 50 frames, box pixels 12910 / 41555 / 96007
  - scene0001_00: 49 frames, box pixels 13961 / 41791 / 56510
  - scene0001_01: 50 frames, box pixels 7600 / 15219 / 18078

## Next Immediate Steps

## Stage D: InfiniDepth Dataset Adapter

Dataset adapter:

```text
/data/data_jyz/uav/third_party/InfiniDepth/training/dataset/depth_estimation/scannet_ndf.py
```

Implemented behavior:

- consumes a ScanNet frames JSONL manifest;
- optionally consumes a 3D heldout summary;
- emits InfiniDepth-compatible fields:
  - `image`
  - `depth`
  - `mask`
  - `disparity`
  - `disparity_mask`
  - `prompt_depth`
  - `prompt_disparity`
  - `prompt_mask`
  - `heldout_mask`
- supports all-view heldout exclusion:
  - fixed heldout pixels can be removed from prompt;
  - fixed heldout pixels can be removed from target;
- supports mask-transfer augmentation:
  - donor native invalid masks are sampled from other ScanNet frames;
  - transferred masks remove prompt pixels only;
  - target pixels remain supervised except fixed eval heldout pixels.

Dataset smoke:

```text
records=5
image: 480 x 640 x 3
depth/prompt/mask fields present
mask transfer removed 22138 prompt pixels in the checked sample
```

Heldout exclusion check:

```text
frame 1388
heldout pixels: 7457
source-target removed pixels: 7457
xor difference: 0
```

Transform smoke:

Transforms:

```text
Crop_Resize(height=512, width=672, resize_prompt=True, resize_target=False)
RapidSampleQueryPairs(sample_q=2048, geometry_type=disparity, split=train)
PrepareForNet
RandomSample(pts_num=1500, deterministic=True)
```

Output:

```text
image: (3, 512, 672), float32
prompt_depth: (1, 512, 672), float32
prompt_disparity: (1, 512, 672), float32
prompt_mask: (1, 512, 672), uint8
sampled_coord_disparity: (2048, 2), float32
sampled_disparity: (2048, 1), float32
prompt points after RandomSample: 1500
sampled disparity range: 0.3339 to 0.7716
```

Training config smoke:

```text
/data/data_jyz/uav/third_party/InfiniDepth/training/exp_configs/components/data/train/infinidepth_train_scannet_ndf_smoke_ft.yaml
```

Important config choice:

- ScanNet uses `resize_target: true` because raw depth is 480 x 640 while the
  training image is resized to 512 x 672. This keeps image, prompt, and sampled
  target geometry in the same normalized frame.
- The Birmingham configs used `resize_target: false` because their fixed crops
  already matched the target training size.

Config instantiate smoke:

```text
target: training.dataset.depth_estimation.scannet_ndf.Dataset
dataset_len: 50
image: (3, 512, 672), float32
prompt_depth: (1, 512, 672), float32
prompt_disparity: (1, 512, 672), float32
prompt_mask: (1, 512, 672), uint8
sampled_coord_disparity: (100000, 2), float32
sampled_disparity: (100000, 1), float32
prompt points after RandomSample: 2465 in the checked train sample
```

Implementation note:

- `prompt_visible_mask` and `prompt_hidden_mask` are not emitted by
  `scannet_ndf.Dataset` for now. The existing loss weights are 1/1/1, and these
  auxiliary fields are not needed for the first ScanNet run. Keeping them would
  require extending `Crop_Resize` to resize those auxiliary masks as well.

## Stage E: Runtime Environment and Baseline Eval

Runtime environment record:

- Local 4090 machine works for preprocessing, smoke evaluation, and small
  InfiniDepth runs with:

```text
/data/clawdex-cityrepair/envs/infinidepth-py310/bin/python
torch 2.5.1+cu121
```

- Pro 6000 machine is available through:

```text
ssh -p 6001 root@10.130.138.138
```

- The correct Pro 6000 InfiniDepth environment is:

```text
/data/data_jyz/uav/envs/infinidepth-py312-cu128/bin/python
torch 2.11.0+cu128
```

- The old local/Stage3 environment should not be used on Pro 6000 because its
  PyTorch build does not support Blackwell `sm_120`.

Parallel experiment policy:

- To accelerate ScanNet result collection, launch independent experiments in
  parallel whenever GPU memory and data I/O allow it.
- On Pro 6000, prefer currently free GPUs `2,3,4,6,7` for independent
  single-GPU jobs.
- Avoid GPUs `0/1` while vLLM is occupying them, and avoid GPU `5` while the
  long-running service processes occupy substantial memory.
- Assign one variant per GPU when possible, such as different scenes, seeds,
  mask settings, or ablation variants.
- Write a launch manifest for each parallel batch with GPU id, PID, command,
  output directory, checkpoint, dataset manifest, and log path.
- Do not duplicate the already completed M0/M1 baselines. Only run M0/M1
  through new evaluation code when the ScanNet heldout manifest or metric
  definition changes.

DINO checkpoint restoration:

- Model construction required the DINOv3 backbone checkpoint at:

```text
outputs/birmingham/stage3/infinidepth_depthsensor_finetune_probe_v1/commonspace/pretrained_models/dinov3/dinov3_vitl16_pretrain_lvd1689m.pth
```

- The file was restored by extracting `pipeline.pretrained.*` weights from:

```text
/data/data_jyz/uav/third_party/InfiniDepth/checkpoints/depth/infinidepth_depthsensor.ckpt
```

- Model instantiation and checkpoint load were verified after restoration.

Eval-only script:

```text
scripts/scannet/03_eval_scannet_heldout_infinidepth.py
```

M0 pretrained baseline eval on the 5-scene candidate 3D heldout manifest:

```text
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M0_pretrained_s5_candidate_f20/summary.json
```

Aggregate result:

- frames: 20
- pixels: 68218
- MAE: 0.01425 m
- RMSE: 0.02420 m
- AbsRel: 0.00578
- InvMAE: 0.00254
- delta<1.05: 0.99745
- delta<1.10: 0.99872
- delta<1.25: 0.99933
- frame-mean MAE: 0.02115 m
- frame-mean AbsRel: 0.01100

M1 Birmingham D2 baseline eval on the same heldout manifest:

```text
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M1_D2_s5_candidate_f20/summary.json
```

Aggregate result:

- frames: 20
- pixels: 68218
- MAE: 0.01617 m
- RMSE: 0.03010 m
- AbsRel: 0.00632
- InvMAE: 0.00278
- delta<1.05: 0.99226
- delta<1.10: 0.99658
- delta<1.25: 0.99911
- frame-mean MAE: 0.02494 m
- frame-mean AbsRel: 0.01083

Interpretation note:

These are eval-only baseline numbers on a small candidate heldout subset. They
verify that the ScanNet heldout metric path works, but they should not yet be
treated as final paper numbers. The final comparison still needs the selected
heldout protocol, adapted ScanNet training runs, and larger/harder heldout
coverage.

## Stage F: ScanNet M2 Consistency Training Path

Implemented ScanNet-specific multiview consistency path.

Changed files:

```text
/data/data_jyz/uav/third_party/InfiniDepth/training/dataset/depth_estimation/scannet_ndf.py
/data/data_jyz/uav/third_party/InfiniDepth/training/dataset/depth_estimation/transform.py
/data/data_jyz/uav/third_party/InfiniDepth/training/model/depth_estimation/infinidepth/model.py
/data/data_jyz/uav/third_party/InfiniDepth/training/exp_configs/components/data/train/infinidepth_train_scannet_ndf_smoke_ft.yaml
scripts/scannet/04_launch_pro6000_m2_parallel.sh
```

Consistency design now implemented:

- for each target ScanNet frame, select nearby same-scene source frames;
- backproject valid source depth into 3D using ScanNet intrinsics and
  `axis_align_matrix @ pose`;
- project source points into the target view;
- keep nearest projected source depth per target pixel as a source-view
  z-buffer;
- if target depth is observed, keep projected points only when they agree with
  observed target depth under a visibility tolerance;
- if target depth is unobserved, allow the nearest projected source point as a
  sparse pseudo target;
- exclude fixed 3D heldout pixels in both source and target paths to avoid eval
  leakage;
- sample the resulting dense pseudo target as
  `scannet_consistency_coord_disparity`,
  `scannet_consistency_target_disparity`, and
  `scannet_consistency_target_mask`;
- train with a separate `model.pipeline.config.scannet_consistency_weight`
  rather than mixing pseudo targets into the ordinary masked-supervision
  samples.

Dataset/config smoke:

```text
train split records: 50
main sampled disparity: (100000, 2), (100000, 1)
first five consistency query counts: 2048, 179, 728, 1061, 776
```

Compile check:

```bash
/data/clawdex-cityrepair/envs/infinidepth-py310/bin/python -m py_compile \
  /data/data_jyz/uav/third_party/InfiniDepth/training/dataset/depth_estimation/scannet_ndf.py \
  /data/data_jyz/uav/third_party/InfiniDepth/training/dataset/depth_estimation/transform.py \
  /data/data_jyz/uav/third_party/InfiniDepth/training/model/depth_estimation/infinidepth/model.py \
  scripts/scannet/03_eval_scannet_heldout_infinidepth.py
```

Compile result: passed.

Local no-consistency training smoke:

```text
exp: scannet_m2_scene0000_00_smoke_b2_v1
checkpoint:
outputs/scannet/ndf_generalization_v1/workspace_smoke/outputs/infinidepth_depthsensor/scannet_m2_scene0000_00_smoke_b2_v1/checkpoints/last.ckpt
train: 1 epoch, 2 batches, sample_q=2048
final train/loss_epoch: about 0.009
```

Local no-consistency heldout eval smoke:

```text
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M2_scene0000_00_smoke_b2_eval_f5/summary.json
```

Aggregate result:

- frames: 5
- pixels: 24008
- MAE: 0.01712 m
- RMSE: 0.02363 m
- AbsRel: 0.00739
- delta<1.05: 0.99746
- delta<1.10: 0.99921
- delta<1.25: 0.99958

Local consistency training smoke:

```text
exp: scannet_m2_scene0000_00_consistency_smoke_b2_v1
checkpoint:
outputs/scannet/ndf_generalization_v1/workspace_smoke/outputs/infinidepth_depthsensor/scannet_m2_scene0000_00_consistency_smoke_b2_v1/checkpoints/last.ckpt
train: 1 epoch, 2 batches, sample_q=2048, scannet_consistency_q=512
scannet_consistency_weight: 0.05
```

Training log confirmed `train/scannet_consistency_*` metrics, so the new loss
is active.

Local consistency heldout eval smoke:

```text
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M2_scene0000_00_consistency_smoke_b2_eval_f5/summary.json
```

Aggregate result:

- frames: 5
- pixels: 24008
- MAE: 0.01651 m
- RMSE: 0.02279 m
- AbsRel: 0.00730
- delta<1.05: 0.99700
- delta<1.10: 0.99913
- delta<1.25: 0.99958

Pro 6000 parallel M2 launch:

```bash
ssh -p 6001 root@10.130.138.138 \
  'cd /data/data_jyz/uav/generation_workspace && \
   RUN_NAME=m2_scannet_consistency_s5_e2_v1 \
   EPOCHS=2 FRAMES_PER_SCENE=50 SAMPLE_Q=4096 \
   CONSISTENCY_Q=2048 CONSISTENCY_WEIGHT=0.05 \
   bash scripts/scannet/04_launch_pro6000_m2_parallel.sh'
```

Launch manifest:

```text
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_consistency_s5_e2_v1/launch_manifest.jsonl
```

Launched jobs:

- scene0000_00 on GPU 2, PID 1662308
- scene0000_01 on GPU 3, PID 1662310
- scene0000_02 on GPU 4, PID 1662312
- scene0001_00 on GPU 6, PID 1662315
- scene0001_01 on GPU 7, PID 1662318

Initial Pro 6000 status:

- all five logs reached model/checkpoint loading and dataloader setup;
- GPUs `2,3,4,6,7` showed active memory use after launch;
- all five jobs finished with `Trainer.fit stopped: max_epochs=2 reached`;
- all five `last.ckpt` files were written under the run workspace;
- the background launch processes exited cleanly.

M2 checkpoint paths:

```text
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_consistency_s5_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0000_00_consistency_e2_q4096_cq2048_w0.05/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_consistency_s5_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0000_01_consistency_e2_q4096_cq2048_w0.05/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_consistency_s5_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0000_02_consistency_e2_q4096_cq2048_w0.05/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_consistency_s5_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0001_00_consistency_e2_q4096_cq2048_w0.05/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_consistency_s5_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0001_01_consistency_e2_q4096_cq2048_w0.05/checkpoints/last.ckpt
```

Scene-matched eval:

- M0, M1, M2 masked-only, and several M2 consistency variants were evaluated
  on the same five candidate scenes:
  `scene0000_00`, `scene0000_01`, `scene0000_02`, `scene0001_00`,
  `scene0001_01`.
- Each run used `max_frames_per_scene=50` and `max_eval_frames=20` per scene.
- Total evaluated heldout frames: 84.
- Total evaluated heldout pixels: 286154.

Summary artifacts:

```text
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_s5_f20_compare/summary.json
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_s5_f20_compare/summary.csv
```

Scene-matched aggregate result:

| method | frames | pixels | MAE m | RMSE m | AbsRel | delta<1.05 | delta<1.10 | delta<1.25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 pretrained | 84 | 286154 | 0.01640 | 0.04218 | 0.00730 | 0.99250 | 0.99454 | 0.99642 |
| M1 Birmingham D2 | 84 | 286154 | 0.01690 | 0.04083 | 0.00753 | 0.98940 | 0.99348 | 0.99648 |
| M2 ScanNet masked-only e2 | 84 | 286154 | 0.01513 | 0.03840 | 0.00662 | 0.99320 | 0.99545 | 0.99732 |
| M2 ScanNet consistency e2 w=0.01 | 84 | 286154 | 0.01538 | 0.03897 | 0.00671 | 0.99289 | 0.99516 | 0.99714 |
| M2 ScanNet consistency e2 w=0.05 | 84 | 286154 | 0.01523 | 0.03793 | 0.00663 | 0.99270 | 0.99517 | 0.99733 |
| M2 ScanNet consistency e5 w=0.05 | 84 | 286154 | 0.01531 | 0.03913 | 0.00669 | 0.99221 | 0.99483 | 0.99708 |

Additional M2 ablations run after the first table:

```text
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_consistency_s5_e5_w005_v1
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_consistency_s5_e2_w001_v1
```

The launch script was updated to support `SCENES_CSV` and `GPUS_CSV`, so later
runs can avoid busy GPUs. During these runs, GPU 4 was occupied by unrelated
`sentinel_py312_env` jobs and GPU 5 remained occupied by long-running services;
new jobs were split across GPUs `2,3,6,7` plus a final single-scene pass on GPU
2.

Initial interpretation:

On this small five-scene candidate protocol, short ScanNet adaptation improves
over both M0 and M1. The consistency term is functional, but the current
candidate protocol does not show it as a clean win over masked-only adaptation:

- e2, w=0.05 gives the best RMSE and slightly better delta<1.25;
- masked-only e2 gives the best MAE and AbsRel;
- e2, w=0.01 underperforms w=0.05;
- e5, w=0.05 is worse than e2, w=0.05, suggesting this small protocol may
  overfit or the current consistency pseudo targets/weight need refinement.

These are still early results: 5 scenes and candidate heldout boxes. The
stronger immediate claim is that ScanNet adaptation helps; the consistency loss
should be presented as under active tuning unless larger/final protocols show a
stable gain.

## Next Immediate Steps

1. Scale heldout generation to the final selected scene list after the adapted
   checkpoint path is verified.
2. Add partial-view fixed image-mask eval once the all-view 3D heldout table is
   stable.
3. Before final paper claims, rerun the strongest variants on a larger scene
   set and consider consistency-target diagnostics, such as valid query count
   distributions and per-scene improvements.

## Stage G: 20-Scene Heldout Expansion

Generated a larger all-view 3D heldout candidate:

```bash
python3 scripts/scannet/02_generate_scannet_3d_heldout_masks.py \
  --frames-jsonl outputs/scannet/ndf_generalization_v1/manifests/frames_s100_step20_maxf100.jsonl \
  --run-name heldout3d_s20_f50_candidate_v1 \
  --max-scenes 20 \
  --max-frames-per-scene 50 \
  --boxes-per-scene 3 \
  --sample-stride 12 \
  --mask-stride 2 \
  --min-total-pixels 1000 \
  --min-visible-frames 5 \
  --max-attempts 120
```

Artifacts:

```text
outputs/scannet/ndf_generalization_v1/masks_3d/heldout3d_s20_f50_candidate_v1/summary.json
outputs/scannet/ndf_generalization_v1/masks_3d/heldout3d_s20_f50_candidate_v1_generation.log
```

Heldout coverage:

- scenes: 20
- boxes: 60
- selected frames: 979
- mask PNGs: 2937
- disk usage: 15 MB
- box total pixels:
  - min: 1056
  - p10: 7771
  - p25: 13961
  - median: 31797
  - p75: 81887
  - p90: 116011
  - max: 443076
  - mean: 56772.23
- box visible frames:
  - min: 5
  - p10: 8
  - p25: 9
  - median: 13
  - p75: 18
  - p90: 24
  - max: 30
  - mean: 14.10
- small boxes below 2000 pixels: 1 / 60
- large boxes above 100000 pixels: 7 / 60

Implementation fixes:

- `scripts/scannet/02_generate_scannet_3d_heldout_masks.py` now records
  `run_name` in `summary.json`.
- `scripts/scannet/03_eval_scannet_heldout_infinidepth.py` now resolves
  relative `--ckpt`, `--frames-jsonl`, `--heldout-summary`, `--outdir`, and
  `--commonspace` paths against the workspace root before changing directory
  into InfiniDepth.

Compile check:

```bash
/data/clawdex-cityrepair/envs/infinidepth-py310/bin/python -m py_compile \
  scripts/scannet/03_eval_scannet_heldout_infinidepth.py \
  scripts/scannet/02_generate_scannet_3d_heldout_masks.py
```

Compile result: passed.

20-scene M0/M1 baseline eval:

```text
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M0_pretrained_s20_candidate_f400/summary.json
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M1_D2_s20_candidate_f400/summary.json
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_s20_f400_baselines/summary.csv
```

Baseline aggregate:

| method | frames | pixels | MAE m | RMSE m | AbsRel | delta<1.05 | delta<1.10 | delta<1.25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 pretrained s20 | 400 | 2290859 | 0.01184 | 0.04260 | 0.00739 | 0.99018 | 0.99244 | 0.99482 |
| M1 Birmingham D2 s20 | 400 | 2290859 | 0.01265 | 0.04337 | 0.00790 | 0.98758 | 0.99174 | 0.99472 |

Started preliminary 20-scene M2 masked-only expansion:

```bash
ssh -p 6001 root@10.130.138.138 \
  'cd /data/data_jyz/uav/generation_workspace && \
   RUN_NAME=m2_scannet_maskedonly_s20_e2_v1 \
   EPOCHS=2 FRAMES_PER_SCENE=50 SAMPLE_Q=4096 \
   CONSISTENCY_Q=2048 CONSISTENCY_WEIGHT=0 \
   SCENES_CSV=scene0002_00,scene0002_01,scene0003_00,scene0003_01 \
   GPUS_CSV=2,3,6,7 \
   bash scripts/scannet/04_launch_pro6000_m2_parallel.sh'
```

Completed preliminary M2 masked-only checkpoints:

```text
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0002_00_consistency_e2_q4096_cq2048_w0/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0002_01_consistency_e2_q4096_cq2048_w0/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0003_00_consistency_e2_q4096_cq2048_w0/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0003_01_consistency_e2_q4096_cq2048_w0/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0003_02_consistency_e2_q4096_cq2048_w0/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0004_00_consistency_e2_q4096_cq2048_w0/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0005_00_consistency_e2_q4096_cq2048_w0/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0005_01_consistency_e2_q4096_cq2048_w0/checkpoints/last.ckpt
```

Preliminary per-scene M2 masked-only eval on the 20-scene heldout summary:

| scene | frames | pixels | MAE m | RMSE m | AbsRel |
| --- | ---: | ---: | ---: | ---: | ---: |
| scene0002_00 | 13 | 48763 | 0.01313 | 0.02915 | 0.00548 |
| scene0002_01 | 11 | 15470 | 0.02344 | 0.06230 | 0.01363 |
| scene0003_00 | 13 | 283630 | 0.00458 | 0.00864 | 0.00381 |
| scene0003_01 | 19 | 152108 | 0.00512 | 0.00875 | 0.00321 |
| scene0003_02 | 20 | 132225 | 0.00600 | 0.01052 | 0.00385 |
| scene0004_00 | 20 | 105183 | 0.01623 | 0.10353 | 0.00856 |
| scene0005_00 | 20 | 88876 | 0.01304 | 0.05560 | 0.00824 |
| scene0005_01 | 20 | 185719 | 0.00756 | 0.03350 | 0.00557 |

Preliminary partial aggregate for these 8 newly trained s20 scenes:

```text
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M2_maskedonly_s20_completed8_e2_eval_f20/summary.json
```

- frames: 136
- pixels: 1011974
- MAE: 0.00805 m
- RMSE: 0.02926 m
- AbsRel: 0.00516
- delta<1.05: 0.99407
- delta<1.10: 0.99630
- delta<1.25: 0.99776

Preliminary expansion step:

The remaining 7 new scenes were then completed:

```text
scene0006_00
scene0006_01
scene0006_02
scene0007_00
scene0008_00
scene0009_00
scene0009_01
```

All 20-scene preliminary M2 masked-only checkpoints became available. The
final seven preliminary scene checkpoints are:

```text
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0006_00_consistency_e2_q4096_cq2048_w0/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0006_01_consistency_e2_q4096_cq2048_w0/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0006_02_consistency_e2_q4096_cq2048_w0/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0007_00_consistency_e2_q4096_cq2048_w0/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0008_00_consistency_e2_q4096_cq2048_w0/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0009_00_consistency_e2_q4096_cq2048_w0/checkpoints/last.ckpt
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_s20_e2_v1/workspace/outputs/infinidepth_depthsensor/M2_scene0009_01_consistency_e2_q4096_cq2048_w0/checkpoints/last.ckpt
```

Leakage audit:

The run `m2_scannet_maskedonly_s20_e2_v1` must not be used as a paper result.
It was launched before the Pro 6000 batch script accepted an explicit
`HELDOUT_SUMMARY_PATH`, so the training config still used the default
5-scene heldout summary. For the scenes outside that first 5-scene candidate,
the 20-scene heldout regions were therefore not removed from the training
prompt/target. Its eval artifacts are kept only as a contaminated diagnostic.

The launcher was fixed to support:

```text
HELDOUT_SUMMARY_PATH=/data/data_jyz/uav/generation_workspace/outputs/scannet/ndf_generalization_v1/masks_3d/heldout3d_s20_f50_candidate_v1/summary.json
```

Clean 20-scene M2 masked-only training:

```bash
ssh -p 6001 root@10.130.138.138 \
  'cd /data/data_jyz/uav/generation_workspace && \
   RUN_NAME=m2_scannet_maskedonly_s20_e2_clean_v1 \
   EPOCHS=2 FRAMES_PER_SCENE=50 SAMPLE_Q=4096 \
   CONSISTENCY_Q=2048 CONSISTENCY_WEIGHT=0 \
   HELDOUT_SUMMARY_PATH=/data/data_jyz/uav/generation_workspace/outputs/scannet/ndf_generalization_v1/masks_3d/heldout3d_s20_f50_candidate_v1/summary.json \
   GPUS_CSV=2,3,6,7 \
   bash scripts/scannet/04_launch_pro6000_m2_parallel.sh'
```

Clean run status:

- all 20 scene-specific checkpoints completed;
- launch manifests recorded the explicit 20-scene heldout summary path;
- jobs were launched in parallel on available Pro 6000 GPUs to accelerate
  experiment collection;
- the canonical Pro 6000 environment was
  `/data/data_jyz/uav/envs/infinidepth-py312-cu128/bin/python`
  with `torch 2.11.0+cu128`.

Clean 20-scene M2 masked-only eval:

```text
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M2_clean_maskedonly_s20_all20_e2_eval_f20/summary.json
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M2_clean_maskedonly_s20_all20_e2_eval_f20/summary.csv
```

Aggregate:

- frames: 348
- pixels: 2132435
- MAE: 0.00993 m
- RMSE: 0.03510 m
- AbsRel: 0.00609
- delta<1.05: 0.99216
- delta<1.10: 0.99456
- delta<1.25: 0.99706

M0/M1 were also rerun on the full 20-scene heldout with
`max_eval_frames=1000`, producing 425 heldout frames. This fixed the previous
global `max_eval_frames=400` truncation, which had not reached `scene0009_01`.

Full baseline artifacts:

```text
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M0_pretrained_s20_candidate_all/summary.json
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M1_D2_s20_candidate_all/summary.json
```

Strict frame-matched 20-scene comparison:

```text
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_s20_clean_m2frames_compare/summary.json
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_s20_clean_m2frames_compare/summary.csv
```

This comparison filters M0 and M1 to exactly the same `(scene_id, frame_id)`
set as the clean per-scene M2 eval, giving all methods the same 348 frames and
2132435 heldout pixels.

| method | frames | pixels | MAE m | RMSE m | AbsRel | delta<1.05 | delta<1.10 | delta<1.25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 pretrained s20 matched | 348 | 2132435 | 0.01197 | 0.04322 | 0.00757 | 0.98895 | 0.99159 | 0.99478 |
| M1 Birmingham D2 s20 matched | 348 | 2132435 | 0.01265 | 0.04209 | 0.00804 | 0.98555 | 0.99053 | 0.99465 |
| M2 ScanNet masked-only e2 s20 clean | 348 | 2132435 | 0.00993 | 0.03510 | 0.00609 | 0.99216 | 0.99456 | 0.99706 |

Interpretation:

On the larger 20-scene candidate all-view 3D heldout protocol, per-scene ScanNet
masked-only adaptation clearly improves over both pretrained M0 and Birmingham
D2 M1. The clean result is slightly weaker than the contaminated diagnostic run,
as expected, but it remains a clear improvement under the correct no-leakage
protocol. This is a stronger result than the earlier 5-scene candidate table
because it uses 20 scenes and strict frame-matched comparison. The consistency
loss is evaluated below as an ablation. It is not a uniformly stronger main
result than masked-only adaptation on this protocol, but it gives a small
RMSE/AbsRel gain.

Clean 20-scene M2 consistency ablation:

```bash
ssh -p 6001 root@10.130.138.138 \
  'cd /data/data_jyz/uav/generation_workspace && \
   RUN_NAME=m2_scannet_consistency_s20_e2_w005_clean_v1 \
   EPOCHS=2 FRAMES_PER_SCENE=50 SAMPLE_Q=4096 \
   CONSISTENCY_Q=2048 CONSISTENCY_WEIGHT=0.05 \
   HELDOUT_SUMMARY_PATH=/data/data_jyz/uav/generation_workspace/outputs/scannet/ndf_generalization_v1/masks_3d/heldout3d_s20_f50_candidate_v1/summary.json \
   GPUS_CSV=2,3,4,6,7 \
   bash scripts/scannet/04_launch_pro6000_m2_parallel.sh'
```

Run directory:

```text
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_consistency_s20_e2_w005_clean_v1/
```

Status:

- all 20 scene-specific checkpoints completed;
- the launch manifest records the explicit 20-scene 3D heldout summary path
  for every launched scene;
- consistency settings:
  - `CONSISTENCY_WEIGHT=0.05`
  - `CONSISTENCY_Q=2048`
  - training dataset `consistency_enabled: true`
  - model `scannet_consistency_weight=0.05`

Consistency eval artifacts:

```text
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M2_consistency_w005_s20_all20_e2_eval_f20/summary.json
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M2_consistency_w005_s20_all20_e2_eval_f20/summary.csv
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_s20_consistency_w005_compare/summary.csv
```

Strict frame-matched consistency comparison:

| method | frames | pixels | MAE m | RMSE m | AbsRel | delta<1.05 | delta<1.10 | delta<1.25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 pretrained s20 matched | 348 | 2132435 | 0.01197 | 0.04322 | 0.00757 | 0.98895 | 0.99159 | 0.99478 |
| M1 Birmingham D2 s20 matched | 348 | 2132435 | 0.01265 | 0.04209 | 0.00804 | 0.98555 | 0.99053 | 0.99465 |
| M2 ScanNet masked-only e2 s20 clean | 348 | 2132435 | 0.00993 | 0.03510 | 0.00609 | 0.99216 | 0.99456 | 0.99706 |
| M2 ScanNet consistency e2 w=0.05 s20 clean | 348 | 2132435 | 0.00998 | 0.03496 | 0.00607 | 0.99181 | 0.99444 | 0.99697 |

Consistency interpretation:

The clean 20-scene consistency ablation improves slightly over masked-only on
RMSE and AbsRel, but masked-only remains slightly better on MAE, delta<1.05,
delta<1.10, and delta<1.25. This should be reported as a mixed ablation rather
than a strict main-method improvement.

Next immediate steps:

1. Prepare paper-ready tables separating:
   - all-view 3D heldout generalization;
   - partial-view fixed image-mask generalization;
   - observed-region sanity metrics.
2. Decide whether to tune consistency weight further, for example `w=0.01`,
   only if the paper needs a stronger consistency-specific claim.

## Stage H: Partial-View Fixed 2D Heldout Benchmark

Motivation:

This benchmark covers the "old" ScanNet case where some valid image regions
are removed from only a subset of views during training/eval, while the same
geometry may still be visible in other views. It complements the all-view 3D
heldout benchmark from Stage G.

Generation script:

```text
scripts/scannet/05_generate_scannet_partial_view_masks.py
```

Smoke run:

```bash
python3 scripts/scannet/05_generate_scannet_partial_view_masks.py \
  --run-name partial2d_smoke_s2_f20_v1 \
  --max-scenes 2 \
  --max-frames-per-scene 20 \
  --masks-per-scene 2 \
  --frame-fraction 0.35 \
  --min-frames-per-mask 4 \
  --min-total-pixels 4000
```

Smoke result:

- scene0000_00: 20 frames, 2 masks, 211177 pixels
- scene0000_01: 20 frames, 2 masks, 212097 pixels
- the existing `scannet_ndf.Dataset` can read the generated summary directly;
- heldout pixels are removed from both `prompt_mask` and training target masks
  when used as `heldout_summary_path`.

20-scene candidate run:

```bash
python3 scripts/scannet/05_generate_scannet_partial_view_masks.py \
  --run-name partial2d_s20_f50_candidate_v1 \
  --max-scenes 20 \
  --max-frames-per-scene 50 \
  --masks-per-scene 3 \
  --frame-fraction 0.35 \
  --min-frames-per-mask 5 \
  --min-total-pixels 10000
```

Artifacts:

```text
outputs/scannet/ndf_generalization_v1/masks_partial2d/partial2d_s20_f50_candidate_v1/summary.json
```

Coverage:

- scenes: 20
- masks: 60
- mask PNG files: 1050
- mask total pixels per mask:
  - min: 109222
  - p10: 201659
  - median: 239475
  - p90: 271002
  - max: 303120
  - mean: 235643
- selected frames per mask:
  - min: 12
  - p10: 16.9
  - median: 18
  - p90: 18
  - max: 18
- pixels per frame mask:
  - min: 1098
  - p10: 5941
  - median: 13094
  - p90: 21604
  - max: 24640

20-scene partial-view M0/M1 baseline eval:

```text
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M0_pretrained_partial2d_s20_candidate_all/summary.json
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M1_D2_partial2d_s20_candidate_all/summary.json
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_partial2d_s20_baselines/summary.csv
```

Strict matched baseline result:

| method | frames | pixels | MAE m | RMSE m | AbsRel | delta<1.05 | delta<1.10 | delta<1.25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 pretrained partial2d s20 | 499 | 11148771 | 0.02837 | 0.07186 | 0.01274 | 0.97331 | 0.98349 | 0.99131 |
| M1 Birmingham D2 partial2d s20 | 499 | 11148771 | 0.03650 | 0.07625 | 0.01623 | 0.95094 | 0.97703 | 0.99074 |

Initial baseline interpretation:

The partial-view fixed 2D benchmark is much denser than the all-view 3D
heldout benchmark. On this protocol, M0 pretrained is stronger than the
Birmingham D2 checkpoint before ScanNet adaptation.

Started clean partial-view M2 masked-only training:

```bash
ssh -p 6001 root@10.130.138.138 \
  'cd /data/data_jyz/uav/generation_workspace && \
   RUN_NAME=m2_scannet_maskedonly_partial2d_s20_e2_v1 \
   EPOCHS=2 FRAMES_PER_SCENE=50 SAMPLE_Q=4096 \
   CONSISTENCY_Q=2048 CONSISTENCY_WEIGHT=0 \
   HELDOUT_SUMMARY_PATH=/data/data_jyz/uav/generation_workspace/outputs/scannet/ndf_generalization_v1/masks_partial2d/partial2d_s20_f50_candidate_v1/summary.json \
   SCENES_CSV=scene0000_00,scene0000_01,scene0000_02,scene0001_00 \
   GPUS_CSV=2,3,6,7 \
   bash scripts/scannet/04_launch_pro6000_m2_parallel.sh'
```

Run directory:

```text
outputs/scannet/ndf_generalization_v1/pro6000_runs/m2_scannet_maskedonly_partial2d_s20_e2_v1/
```

Training status:

- all 20 scene-specific partial-view M2 checkpoints completed;
- all launches explicitly used the partial-view heldout summary path above;
- jobs were run in parallel on Pro 6000 GPUs `2,3,6,7`.

20-scene partial-view M2 eval artifacts:

```text
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M2_maskedonly_partial2d_s20_all20_e2_eval_all/summary.json
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M2_maskedonly_partial2d_s20_all20_e2_eval_all/summary.csv
```

Strict frame-matched partial-view comparison:

```text
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_partial2d_s20_m2frames_compare/summary.json
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_partial2d_s20_m2frames_compare/summary.csv
```

This comparison filters M0/M1/M2 to the same 499 frames and 11148771 heldout
pixels.

| method | frames | pixels | MAE m | RMSE m | AbsRel | delta<1.05 | delta<1.10 | delta<1.25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 pretrained partial2d s20 matched | 499 | 11148771 | 0.02837 | 0.07186 | 0.01274 | 0.97331 | 0.98349 | 0.99131 |
| M1 Birmingham D2 partial2d s20 matched | 499 | 11148771 | 0.03650 | 0.07625 | 0.01623 | 0.95094 | 0.97703 | 0.99074 |
| M2 ScanNet masked-only e2 partial2d s20 | 499 | 11148771 | 0.02489 | 0.05982 | 0.01085 | 0.97692 | 0.98682 | 0.99428 |

Interpretation:

Per-scene ScanNet adaptation improves over both M0 and M1 on the partial-view
fixed 2D heldout protocol as well. This supports the intended separation
between:

- all-view 3D heldout, where geometry is removed from all selected views;
- partial-view fixed 2D heldout, where masked pixels are absent only in some
  views and may be recoverable from other views in the same scene.

Observed-region sanity metrics:

`scripts/scannet/03_eval_scannet_heldout_infinidepth.py` was extended with:

```text
--metric-mask heldout|observed|valid
```

The default remains `heldout`. `observed` evaluates on the non-heldout observed
target mask, and `valid` evaluates on native valid ScanNet depth, including
heldout pixels. A smoke run on `scene0000_00` with `--metric-mask observed`
passed.

Observed-region artifacts:

```text
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M0_observed_partial2d_s20_all/summary.json
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M1_D2_observed_partial2d_s20_all/summary.json
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/M2_observed_partial2d_s20_all20_e2_all/summary.json
outputs/scannet/ndf_generalization_v1/eval_heldout_v1/scene_matched_observed_partial2d_s20_m2frames_compare/summary.csv
```

Observed-region strict matched result:

| method | frames | pixels | MAE m | RMSE m | AbsRel | delta<1.05 | delta<1.10 | delta<1.25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 pretrained observed partial2d s20 | 979 | 298282115 | 0.01698 | 0.06681 | 0.00803 | 0.98693 | 0.99080 | 0.99507 |
| M1 Birmingham D2 observed partial2d s20 | 979 | 298282115 | 0.01920 | 0.06939 | 0.00893 | 0.98217 | 0.98860 | 0.99439 |
| M2 ScanNet observed partial2d s20 e2 | 979 | 298282115 | 0.01466 | 0.05350 | 0.00666 | 0.99019 | 0.99364 | 0.99688 |

This sanity table suggests the partial-view ScanNet adaptation is not only
improving masked heldout pixels; it also improves the ordinary observed valid
region under the same 20-scene protocol.

## Stage I: Paper-Ready ScanNet Tables

Generation script:

```text
scripts/scannet/06_make_paper_tables.py
```

Command:

```bash
python3 scripts/scannet/06_make_paper_tables.py
```

Output directory:

```text
outputs/scannet/ndf_generalization_v1/paper_tables_20260612/
```

Generated files:

```text
README.md
table1_all_view_3d_heldout_main.csv
table1_all_view_3d_heldout_main.md
table1_all_view_3d_heldout_main.tex
table2_partial_view_2d_heldout.csv
table2_partial_view_2d_heldout.md
table2_partial_view_2d_heldout.tex
table3_observed_region_sanity.csv
table3_observed_region_sanity.md
table3_observed_region_sanity.tex
table4_consistency_ablation.csv
table4_consistency_ablation.md
table4_consistency_ablation.tex
```

Table roles:

- `table1_all_view_3d_heldout_main`: main all-view 3D missing-geometry
  generalization table.
- `table2_partial_view_2d_heldout`: partial-view fixed image-mask
  generalization table.
- `table3_observed_region_sanity`: sanity metrics on ordinary observed valid
  regions.
- `table4_consistency_ablation`: mixed consistency-loss ablation.

Paper-level conclusions from the current 20-scene ScanNet candidate protocol:

- M2 ScanNet adaptation improves over M0 pretrained and M1 Birmingham D2 on
  all-view 3D heldout regions:
  - M0 MAE/RMSE/AbsRel: 0.01196 / 0.04322 / 0.00757
  - M1 MAE/RMSE/AbsRel: 0.01265 / 0.04208 / 0.00804
  - M2 MAE/RMSE/AbsRel: 0.00993 / 0.03510 / 0.00609
- M2 ScanNet adaptation also improves on partial-view fixed 2D heldout:
  - M0 MAE/RMSE/AbsRel: 0.02837 / 0.07186 / 0.01274
  - M1 MAE/RMSE/AbsRel: 0.03650 / 0.07625 / 0.01623
  - M2 MAE/RMSE/AbsRel: 0.02489 / 0.05982 / 0.01085
- The observed-region sanity table also favors M2:
  - M0 MAE/RMSE/AbsRel: 0.01698 / 0.06681 / 0.00803
  - M1 MAE/RMSE/AbsRel: 0.01920 / 0.06939 / 0.00893
  - M2 MAE/RMSE/AbsRel: 0.01466 / 0.05350 / 0.00666
- Consistency loss with `w=0.05` is mixed:
  - masked-only MAE/RMSE/AbsRel: 0.00993 / 0.03510 / 0.00609
  - consistency MAE/RMSE/AbsRel: 0.00998 / 0.03496 / 0.00607
  - consistency slightly improves RMSE/AbsRel, while masked-only remains
    slightly better on MAE and delta metrics.

Verification:

```bash
/data/clawdex-cityrepair/envs/infinidepth-py310/bin/python -m py_compile \
  scripts/scannet/03_eval_scannet_heldout_infinidepth.py \
  scripts/scannet/05_generate_scannet_partial_view_masks.py \
  scripts/scannet/06_make_paper_tables.py
```

Compile result: passed.

Additional paper-facing summary:

```text
docs/scannet_paper_ready_summary_20260612.md
```

This document condenses the completed ScanNet candidate protocol into
paper-facing benchmark definitions, method descriptions, main-result tables,
consistency-ablation interpretation, claim boundaries, and reproducibility
pointers. Its referenced paths were checked for existence, and its key M2
numbers were checked against the generated paper-table CSVs.

## Stage J: Artifact Manifest

Generation script:

```text
scripts/scannet/07_make_artifact_manifest.py
```

Command:

```bash
python3 scripts/scannet/07_make_artifact_manifest.py
```

Output:

```text
outputs/scannet/ndf_generalization_v1/artifact_manifest_20260612/manifest.json
outputs/scannet/ndf_generalization_v1/artifact_manifest_20260612/manifest.md
```

The manifest records final paper-ready tables, heldout summaries, training run
manifests, eval summaries, documentation, scripts, and the final completion
audit. It explicitly marks the old leaked run:

```text
m2_maskedonly_s20_contaminated_run
```

as:

```text
do_not_use_contaminated
```

Manifest sanity:

- required missing artifacts: 0
- artifacts: 22
- scripts: 7
- status counts:
  - `paper_ready`: 12
  - `paper_ready_ablation`: 2
  - `paper_candidate`: 7
  - `do_not_use_contaminated`: 1
