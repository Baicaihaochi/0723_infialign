#!/usr/bin/env bash

set -euo pipefail

required=(MODEL_PATH PHASE1_DATA FULL_DATA OUTPUT_ROOT)
for name in "${required[@]}"; do
  if [[ -z "${!name:-}" ]]; then
    echo "Missing required environment variable: ${name}" >&2
    exit 2
  fi
done

PHASE1_EPOCHS=${PHASE1_EPOCHS:-4}
PHASE2_EPOCHS=${PHASE2_EPOCHS:-1}

if [[ ! "${PHASE1_EPOCHS}" =~ ^[1-9][0-9]*$ ]] || [[ ! "${PHASE2_EPOCHS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "PHASE1_EPOCHS and PHASE2_EPOCHS must be positive integers." >&2
  exit 2
fi
if (( PHASE1_EPOCHS + PHASE2_EPOCHS != 5 )); then
  echo "The reported setting requires five epochs across the two SFT phases." >&2
  exit 2
fi
if [[ ! -f "${PHASE1_DATA}" ]] || [[ ! -f "${FULL_DATA}" ]]; then
  echo "PHASE1_DATA and FULL_DATA must point to existing JSON or JSONL files." >&2
  exit 2
fi
if ! command -v deepspeed >/dev/null 2>&1; then
  echo "DeepSpeed is unavailable. Install the pinned SFT environment first." >&2
  exit 2
fi

GPUS_PER_NODE=${GPUS_PER_NODE:-8}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-16}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
MAX_LENGTH=${MAX_LENGTH:-32768}
LEARNING_RATE=${LEARNING_RATE:-1e-5}
RING_ATTN_SIZE=${RING_ATTN_SIZE:-4}
RING_HEAD_STRIDE=${RING_HEAD_STRIDE:-1}

phase1_root="${OUTPUT_ROOT}/phase1"
phase2_root="${OUTPUT_ROOT}/phase2"

run_phase() {
  local model_path=$1
  local dataset_path=$2
  local epochs=$3
  local output_root=$4

  deepspeed --num_gpus "${GPUS_PER_NODE}" --module openrlhf.cli.train_sft \
    --model.model_name_or_path "${model_path}" \
    --data.dataset "${dataset_path}" \
    --data.input_key problem \
    --data.output_key response \
    --data.apply_chat_template \
    --data.max_len "${MAX_LENGTH}" \
    --ds.packing_samples \
    --train.batch_size "${GLOBAL_BATCH_SIZE}" \
    --train.micro_batch_size "${MICRO_BATCH_SIZE}" \
    --train.max_epochs "${epochs}" \
    --adam.lr "${LEARNING_RATE}" \
    --lr_scheduler cosine \
    --lr_warmup_ratio 0.05 \
    --ds.zero_stage 3 \
    --ds.param_dtype bf16 \
    --ds.attn_implementation flash_attention_2 \
    --ds.ring_attn_size "${RING_ATTN_SIZE}" \
    --ds.ring_attn_head_stride "${RING_HEAD_STRIDE}" \
    --model.gradient_checkpointing_enable \
    --ckpt.output_dir "${output_root}/model" \
    --ckpt.path "${output_root}/training_state" \
    --ckpt.save_steps -1 \
    --ckpt.save_hf \
    --ckpt.load_enable \
    --logger.logging_steps 3 \
    --eval.steps -1
}

run_phase "${MODEL_PATH}" "${PHASE1_DATA}" "${PHASE1_EPOCHS}" "${phase1_root}"
run_phase "${phase1_root}/model" "${FULL_DATA}" "${PHASE2_EPOCHS}" "${phase2_root}"
