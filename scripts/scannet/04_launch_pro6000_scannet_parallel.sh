#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/data_jyz/uav/generation_workspace
INF=/data/data_jyz/uav/third_party/InfiniDepth
PY=/data/data_jyz/uav/envs/infinidepth-py312-cu128/bin/python
COMMON=$ROOT/outputs/birmingham/stage3/infinidepth_depthsensor_finetune_probe_v1/commonspace
PRETRAINED=$INF/checkpoints/depth/infinidepth_depthsensor.ckpt
DATA_CFG=training/exp_configs/components/data/train/infinidepth_train_scannet_ndf_smoke_ft.yaml
DEFAULT_HELDOUT_SUMMARY=$ROOT/outputs/scannet/ndf_generalization_v1/masks_3d/heldout3d_s5_f50_candidate_v1/summary.json

RUN_NAME=${RUN_NAME:-scannet_consistency_s5_e2_v1}
OUT=$ROOT/outputs/scannet/ndf_generalization_v1/pro6000_runs/$RUN_NAME
WORKSPACE=$OUT/workspace
EPOCHS=${EPOCHS:-2}
FRAMES_PER_SCENE=${FRAMES_PER_SCENE:-50}
SAMPLE_Q=${SAMPLE_Q:-4096}
CONSISTENCY_Q=${CONSISTENCY_Q:-2048}
CONSISTENCY_WEIGHT=${CONSISTENCY_WEIGHT:-0.05}
LR=${LR:-2e-5}
DINO_LR=${DINO_LR:-0}
HELDOUT_SUMMARY_PATH=${HELDOUT_SUMMARY_PATH:-$DEFAULT_HELDOUT_SUMMARY}

if [[ -n "${SCENES_CSV:-}" ]]; then
  IFS=',' read -r -a SCENES <<< "$SCENES_CSV"
else
  SCENES=(
    scene0000_00
    scene0000_01
    scene0000_02
    scene0001_00
    scene0001_01
  )
fi

if [[ -n "${GPUS_CSV:-}" ]]; then
  IFS=',' read -r -a GPUS <<< "$GPUS_CSV"
else
  GPUS=(2 3 4 6 7)
fi

if [[ "${#GPUS[@]}" -lt "${#SCENES[@]}" ]]; then
  echo "Need at least as many GPUS as SCENES: ${#GPUS[@]} < ${#SCENES[@]}" >&2
  exit 2
fi

mkdir -p "$OUT/logs" "$OUT/pids" "$WORKSPACE" "$COMMON"

run_job() {
  local gpu="$1"
  local scene="$2"
  local exp="scannet_${scene}_consistency_e${EPOCHS}_q${SAMPLE_Q}_cq${CONSISTENCY_Q}_w${CONSISTENCY_WEIGHT}"
  local log="$OUT/logs/${exp}.log"
  local ckpt_dir="$WORKSPACE/outputs/infinidepth_depthsensor/$exp/checkpoints"

  (
    set -euo pipefail
    export workspace="$WORKSPACE"
    export commonspace="$COMMON"
    export PYTHONPATH="$INF"
    export CUDA_VISIBLE_DEVICES="$gpu"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    unset LD_LIBRARY_PATH || true
    unset CONDA_PREFIX || true
    unset CONDA_DEFAULT_ENV || true
    cd "$INF"
    "$PY" main.py \
      --cfg_file training/exp_configs/exps/infinidepth_depthsensor.yaml \
      --include "$DATA_CFG" \
      exp_name="$exp" \
      ckpt_path="$PRETRAINED" \
      resume_training=false \
      confirm_delete_previous_dir=true \
      finetune_only=true \
      "scene_ids=[$scene]" \
      num_files="$FRAMES_PER_SCENE" \
      max_frames_per_scene="$FRAMES_PER_SCENE" \
      heldout_summary_path="$HELDOUT_SUMMARY_PATH" \
      sample_q="$SAMPLE_Q" \
      scannet_consistency_q="$CONSISTENCY_Q" \
      pl_trainer.devices=1 \
      pl_trainer.strategy=auto \
      pl_trainer.num_sanity_val_steps=0 \
      pl_trainer.max_epochs="$EPOCHS" \
      pl_trainer.limit_train_batches="$FRAMES_PER_SCENE" \
      pl_trainer.limit_val_batches=0 \
      pl_trainer.accumulate_grad_batches=1 \
      pl_trainer.log_every_n_steps=10 \
      data.train_loader_opts.batch_size=1 \
      data.train_loader_opts.num_workers=0 \
      data.train_loader_opts.drop_last=false \
      callbacks.model_checkpoint.every_n_epochs=100000 \
      callbacks.model_checkpoint.save_last=true \
      model.save_vis_depth=false \
      model.compute_abs_metric=true \
      model.compute_rel_metric=false \
      model.save_metrics=true \
      model.save_orig_pred=false \
      model.pipeline.config.loss_cfg.hidden_weight=1 \
      model.pipeline.config.loss_cfg.visible_weight=1 \
      model.pipeline.config.loss_cfg.prompt_weight=1 \
      model.pipeline.config.prompt_consistency_query_limit=0 \
      model.pipeline.config.scannet_consistency_weight="$CONSISTENCY_WEIGHT" \
      model.lr_table.default_lr="$LR" \
      model.lr_table.else_table.pretrained="$DINO_LR"
  ) >"$log" 2>&1 &

  local pid=$!
  echo "$pid" > "$OUT/pids/${exp}.pid"
  printf '{"run_name":"%s","exp":"%s","scene":"%s","gpu":%s,"pid":%s,"epochs":%s,"frames_per_scene":%s,"sample_q":%s,"consistency_q":%s,"consistency_weight":%s,"heldout_summary_path":"%s","lr":%s,"dino_lr":%s,"checkpoint_dir":"%s","log":"%s"}\n' \
    "$RUN_NAME" "$exp" "$scene" "$gpu" "$pid" "$EPOCHS" "$FRAMES_PER_SCENE" "$SAMPLE_Q" "$CONSISTENCY_Q" "$CONSISTENCY_WEIGHT" "$HELDOUT_SUMMARY_PATH" "$LR" "$DINO_LR" "$ckpt_dir" "$log" \
    > "$OUT/pids/${exp}.json"
}

for idx in "${!SCENES[@]}"; do
  run_job "${GPUS[$idx]}" "${SCENES[$idx]}"
done

cat "$OUT"/pids/*.json > "$OUT/launch_manifest.jsonl"
echo "$OUT/launch_manifest.jsonl"
