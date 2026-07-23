#!/usr/bin/env bash

set -euo pipefail

required=(VERL_WORKDIR MODEL_PATH TRAIN_FILE VAL_FILE CKPTS_ROOT)
for name in "${required[@]}"; do
  if [[ -z "${!name:-}" ]]; then
    echo "Missing required environment variable: ${name}" >&2
    exit 2
  fi
done
if [[ ! -f "${TRAIN_FILE}" ]] || [[ ! -f "${VAL_FILE}" ]]; then
  echo "TRAIN_FILE and VAL_FILE must point to existing verl-format Parquet files." >&2
  exit 2
fi
if ! command -v ray >/dev/null 2>&1; then
  echo "The ray command is unavailable in the active verl environment." >&2
  exit 2
fi

if [[ -f "${VERL_WORKDIR}/recipe/dapo/src/main_dapo.py" ]]; then
  entrypoint=recipe.dapo.src.main_dapo
elif [[ -f "${VERL_WORKDIR}/recipe/dapo/main_dapo.py" ]]; then
  entrypoint=recipe.dapo.main_dapo
else
  echo "No supported DAPO entry point was found under VERL_WORKDIR." >&2
  exit 2
fi

RAY_ADDRESS=${RAY_ADDRESS:-http://localhost:8265}
WORKING_DIR=${WORKING_DIR:-${VERL_WORKDIR}}
RUNTIME_ENV=${RUNTIME_ENV:-${VERL_WORKDIR}/recipe/dapo/runtime_env.yaml}
NNODES=${NNODES:-4}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
PROJECT_NAME=${PROJECT_NAME:-InfiAlign-math-DAPO}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-InfiAlign-${STAGE_NAME}}
OUTPUT_DIR=${CKPTS_ROOT}/${EXPERIMENT_NAME}

logger="['console']"
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  logger="['console','wandb']"
fi

args=(
  "data.train_files=${TRAIN_FILE}"
  "data.val_files=${VAL_FILE}"
  "data.prompt_key=prompt"
  "data.reward_fn_key=data_source"
  "data.truncation=left"
  "data.filter_overlong_prompts=False"
  "data.max_prompt_length=2048"
  "data.max_response_length=${MAX_RESPONSE_LENGTH}"
  "data.train_batch_size=128"
  "data.gen_batch_size=384"
  "data.dataloader_num_workers=8"
  "actor_rollout_ref.model.path=${MODEL_PATH}"
  "actor_rollout_ref.model.use_remove_padding=True"
  "actor_rollout_ref.model.enable_gradient_checkpointing=True"
  "actor_rollout_ref.actor.optim.lr=1e-6"
  "actor_rollout_ref.actor.optim.lr_warmup_steps=10"
  "actor_rollout_ref.actor.optim.weight_decay=0.1"
  "actor_rollout_ref.actor.ppo_mini_batch_size=128"
  "actor_rollout_ref.actor.ppo_epochs=1"
  "actor_rollout_ref.actor.use_dynamic_bsz=True"
  "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_MAX_TOKENS_PER_GPU}"
  "actor_rollout_ref.actor.clip_ratio_low=0.20"
  "actor_rollout_ref.actor.clip_ratio_high=0.28"
  "actor_rollout_ref.actor.clip_ratio_c=10.0"
  "actor_rollout_ref.actor.loss_agg_mode=token-mean"
  "actor_rollout_ref.actor.entropy_coeff=0"
  "actor_rollout_ref.actor.use_kl_loss=False"
  "actor_rollout_ref.actor.kl_loss_coef=0"
  "actor_rollout_ref.actor.fsdp_config.param_offload=True"
  "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True"
  "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True"
  "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${LOGPROB_MAX_TOKENS_PER_GPU}"
  "actor_rollout_ref.ref.fsdp_config.param_offload=True"
  "actor_rollout_ref.rollout.name=vllm"
  "actor_rollout_ref.rollout.dtype=bfloat16"
  "actor_rollout_ref.rollout.n=16"
  "actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMPERATURE}"
  "actor_rollout_ref.rollout.top_p=1.0"
  "actor_rollout_ref.rollout.top_k=-1"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=2"
  "actor_rollout_ref.rollout.gpu_memory_utilization=0.84"
  "actor_rollout_ref.rollout.enable_chunked_prefill=True"
  "actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS}"
  "actor_rollout_ref.rollout.max_num_seqs=1024"
  "actor_rollout_ref.rollout.enforce_eager=True"
  "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True"
  "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${LOGPROB_MAX_TOKENS_PER_GPU}"
  "actor_rollout_ref.rollout.val_kwargs.temperature=${ROLLOUT_TEMPERATURE}"
  "actor_rollout_ref.rollout.val_kwargs.top_p=0.7"
  "actor_rollout_ref.rollout.val_kwargs.top_k=-1"
  "actor_rollout_ref.rollout.val_kwargs.do_sample=True"
  "actor_rollout_ref.rollout.val_kwargs.n=4"
  "algorithm.adv_estimator=grpo"
  "algorithm.norm_adv_by_std_in_grpo=True"
  "algorithm.use_kl_in_reward=False"
  "algorithm.kl_ctrl.kl_coef=0"
  "algorithm.filter_groups.enable=True"
  "algorithm.filter_groups.metric=acc"
  "algorithm.filter_groups.max_num_gen_batches=10"
  "reward_model.enable=False"
  "reward_model.reward_manager=dapo"
  "reward_model.overlong_buffer.enable=True"
  "reward_model.overlong_buffer.len=4096"
  "reward_model.overlong_buffer.penalty_factor=1.0"
  "trainer.logger=${logger}"
  "trainer.project_name=${PROJECT_NAME}"
  "trainer.experiment_name=${EXPERIMENT_NAME}"
  "trainer.n_gpus_per_node=${GPUS_PER_NODE}"
  "trainer.nnodes=${NNODES}"
  "trainer.balance_batch=True"
  "trainer.val_before_train=True"
  "trainer.test_freq=5"
  "trainer.save_freq=10"
  "trainer.total_epochs=20"
  "trainer.total_training_steps=${TARGET_GLOBAL_STEP}"
  "trainer.default_local_dir=${OUTPUT_DIR}"
  "trainer.resume_mode=${RESUME_MODE}"
)

if [[ "${RESUME_MODE}" == "resume_path" ]]; then
  args+=("trainer.resume_from_path=${RESUME_PATH}")
fi

ray job submit --no-wait \
  --address "${RAY_ADDRESS}" \
  --runtime-env "${RUNTIME_ENV}" \
  --working-dir "${WORKING_DIR}" \
  -- python3 -m "${entrypoint}" "${args[@]}"

