#!/usr/bin/env bash

set -euo pipefail

STAGE_NAME=reasoning-budget-calibration
MAX_RESPONSE_LENGTH=8192
ROLLOUT_TEMPERATURE=1.10
MAX_NUM_BATCHED_TOKENS=10240
ACTOR_MAX_TOKENS_PER_GPU=20480
LOGPROB_MAX_TOKENS_PER_GPU=30720
TARGET_GLOBAL_STEP=140
RESUME_MODE=auto
RESUME_PATH=

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "${script_dir}/run_stage_common.sh"

