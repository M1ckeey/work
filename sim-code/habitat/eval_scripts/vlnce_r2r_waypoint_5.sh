#!/bin/bash

# Navigation memory mode
HISTORY_MODE=${HISTORY_MODE:-waypoint}
case "$HISTORY_MODE" in
    continuous) continuous_history=True ;;
    waypoint) continuous_history=False ;;
    *) echo "Unsupported HISTORY_MODE: $HISTORY_MODE (expected continuous or waypoint)" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || exit 1
source "${SCRIPT_DIR}/../api_env.sh" || exit 1

export CUDA_VISIBLE_DEVICES=0,1
export HF_HUB_OFFLINE=1
export BERT_LOCAL_PATH=data/grounded_sam/bert-base-uncased
export TOKENIZERS_PARALLELISM=false
export GLOG_minloglevel=0
export MAGNUM_LOG=verbose
export EGL_PLATFORM=surfaceless
unset DISPLAY

TIMESTAMP=$(date +"%m%d-%H%M%S")_base_2
if [[ "$HISTORY_MODE" == waypoint ]]; then TIMESTAMP="${TIMESTAMP%_base_2}_waypoint_5"; fi
mkdir -p logs
LOG_FILE="logs/${TIMESTAMP}.log"

flag="--exp-name ${TIMESTAMP}
      --run-type eval
      --exp-config vlnce_baselines/config/r2r.yaml
      --nprocesses ${NPROC:-20}
      --use-navdp
      --episode-file data/datasets/stratified_samples/vlnce_r2r.json
      EVAL.USE_CONTINUOUS_HISTORY ${continuous_history}
      NUM_ENVIRONMENTS 1
      TRAINER_NAME ZS-Evaluator-mp
      TORCH_GPU_IDS [0,1]
      SIMULATOR_GPU_IDS [0,1]
      "

echo "Memory mode: ${HISTORY_MODE}"
echo "Starting experiment: ${TIMESTAMP}"
echo "Logging to: ${LOG_FILE}"

python run_mp.py $flag "$@" 2>&1 | tee "${LOG_FILE}"
