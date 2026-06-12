# ScanNet Experiment Runtime Status

Date: 2026-06-12

## Local Workspace Machine

Status: usable for initial ScanNet preprocessing, smoke evaluation, and small
InfiniDepth runs.

GPU state at check time:

```text
0, NVIDIA GeForce RTX 4090, 24564 MiB total, 2919 MiB used, 0% util
1, NVIDIA GeForce RTX 4090, 24564 MiB total, 20789 MiB used, 0% util
2, NVIDIA GeForce RTX 4090, 24564 MiB total, 238 MiB used, 0% util
3, NVIDIA GeForce RTX 4090, 24564 MiB total, 236 MiB used, 0% util
4, NVIDIA GeForce RTX 4090, 24564 MiB total, 236 MiB used, 0% util
5, NVIDIA GeForce RTX 4090, 24564 MiB total, 231 MiB used, 0% util
6, NVIDIA GeForce RTX 4090, 24564 MiB total, 231 MiB used, 0% util
7, NVIDIA GeForce RTX 4090, 24564 MiB total, 13401 MiB used, 32% util
```

Canonical InfiniDepth Python:

```text
/data/clawdex-cityrepair/envs/infinidepth-py310/bin/python
```

CUDA smoke result on local RTX 4090:

```text
torch 2.5.1+cu121
cuda_available True
gpu0 NVIDIA GeForce RTX 4090
cuda_tensor 1.0
```

Key checkpoints available locally:

```text
/data/data_jyz/uav/third_party/InfiniDepth/checkpoints/depth/infinidepth_depthsensor.ckpt
/data/data_jyz/uav/generation_workspace/outputs/birmingham/stage3/model_d2_overlap_consistency_checkpoint_v1/workspace/outputs/infinidepth_depthsensor/D2_b1_epoch035_overlap_consistency_w005_e15/selected_epoch_checkpoints/epoch015.ckpt
```

Recommended local GPUs for first smoke runs:

```text
CUDA_VISIBLE_DEVICES=2
```

or, for multi-GPU preprocessing/eval that needs more memory:

```text
CUDA_VISIBLE_DEVICES=2,3,4,5,6
```

## Pro 6000 Machine

SSH:

```text
ssh -p 6001 root@10.130.138.138
```

Host:

```text
a6000pro
```

Paths available:

```text
/data/data_jyz/uav/generation_workspace
/data/data_jyz/uav/third_party/InfiniDepth
/data/dataset/scannet/scannet_2d
```

GPU state at check time:

```text
8 x NVIDIA RTX PRO 6000 Blackwell Server Edition
Driver 575.57.08
CUDA runtime reported by nvidia-smi: 12.9
GPU 0/1: occupied by vLLM, about 88 GiB each
GPU 5: occupied by several python services, about 56 GiB
GPU 2/3/4/6/7: mostly free
```

Canonical Pro 6000 InfiniDepth Python:

```text
/data/data_jyz/uav/envs/infinidepth-py312-cu128/bin/python
```

This is the environment used by the original Pro 6000 training launch scripts:

```text
legacy/20260601_deprecated_pre71_archive/scripts_stage3/28_launch_pro6000_dual_line_training.sh
legacy/20260601_deprecated_pre71_archive/scripts_stage3/36_launch_pro6000_overlap_consistency_continuation.sh
```

CUDA smoke result on Pro 6000 GPU 2:

```text
torch 2.11.0+cu128
cuda_available True
cuda_count 1
gpu0 NVIDIA RTX PRO 6000 Blackwell Server Edition
capability (12, 0)
cuda_tensor 1.0
```

Core dependencies in this environment:

```text
cv2 4.11.0
hydra 1.3.2
omegaconf 2.3.0
pytorch_lightning 2.6.5
numpy 1.26.4
PIL 12.2.0
sklearn 1.8.0
```

Recommended Pro 6000 GPUs for training:

```text
CUDA_VISIBLE_DEVICES=2
CUDA_VISIBLE_DEVICES=3
CUDA_VISIBLE_DEVICES=4
CUDA_VISIBLE_DEVICES=6
CUDA_VISIBLE_DEVICES=7
```

or selected multi-GPU subsets from `2,3,4,6,7`.

## Parallel Experiment Policy

To accelerate ScanNet experiment collection, prefer launching independent
experiments in parallel whenever GPU memory and data I/O allow it.

Recommended scheduling on Pro 6000:

- use separate single-GPU jobs on free GPUs first;
- avoid GPU 0/1 while vLLM is occupying them;
- avoid GPU 5 while the long-running service processes occupy about 56 GiB;
- prefer GPUs `2,3,4,6,7` for independent ScanNet runs;
- assign one experiment variant per GPU when possible, for example different
  scenes, seeds, mask settings, or ablation variants;
- write one JSON launch manifest per batch of jobs with GPU id, PID, command,
  output directory, checkpoint, dataset manifest, and log path;
- keep logs under the corresponding experiment output directory;
- run smoke jobs first with small scene/frame counts before launching full
  parallel sweeps.

Parallelism should not duplicate completed baselines. M0 and M1 are already
completed baselines; reuse their checkpoints/results and only run new evaluation
passes when a new ScanNet heldout manifest or metric definition requires it.

Do not use the old local/Stage3 Python on Pro 6000:

```text
/data/clawdex-cityrepair/envs/infinidepth-py310/bin/python
torch 2.5.1+cu121
```

This PyTorch build does not support Blackwell `sm_120`. CUDA tensor creation
fails with:

```text
RuntimeError: CUDA error: no kernel image is available for execution on the device
```

Use this verification command if the environment is changed:

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/data/data_jyz/uav/third_party/InfiniDepth \
  /data/data_jyz/uav/envs/infinidepth-py312-cu128/bin/python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda)
print(torch.cuda.get_device_name(0))
x = torch.ones((1,), device="cuda")
print(float(x.item()))
PY
```
