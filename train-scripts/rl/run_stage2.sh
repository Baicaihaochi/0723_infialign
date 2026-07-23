#!/usr/bin/env bash

set -euo pipefail

if [[ -z "${RESUME_PATH:-}" ]]; then
  echo "Stage 2 requires RESUME_PATH pointing to the Stage-1 global_step_140 checkpoint." >&2
  exit 2
fi

STAGE_NAME=verifiable-capability-refinement
MAX_RESPONSE_LENGTH=16384
ROLLOUT_TEMPERATURE=1.15
MAX_NUM_BATCHED_TOKENS=18432
ACTOR_MAX_TOKENS_PER_GPU=36864
LOGPROB_MAX_TOKENS_PER_GPU=55296
TARGET_GLOBAL_STEP=370
RESUME_MODE=resume_path

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "${script_dir}/run_stage_common.sh"

