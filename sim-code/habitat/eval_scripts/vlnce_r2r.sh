#!/bin/bash

# Navigation memory mode
HISTORY_MODE=${HISTORY_MODE:-continuous}
topo_history=False
direction_only=False
topo_v2=False
parse_bool() {
    case "${1,,}" in
        true|1|yes) echo True ;;
        false|0|no) echo False ;;
        *) echo "Invalid boolean for $2: $1" >&2; return 2 ;;
    esac
}
freeze_todo=$(parse_bool "${FREEZE_TODO:-False}" FREEZE_TODO) || exit 2
v2_prompt=$(parse_bool "${TOPO_V2_PROMPT:-True}" TOPO_V2_PROMPT) || exit 2
case "$HISTORY_MODE" in
    topo_v2) continuous_history=False; topo_history=True; topo_v2=True ;;
    topo_direction) continuous_history=False; topo_history=True; direction_only=True ;;
    topo|topo_v1) HISTORY_MODE=topo_v1; continuous_history=False; topo_history=True ;;
    continuous) continuous_history=True ;;
    waypoint) continuous_history=False ;;
    *) echo "Unsupported HISTORY_MODE: $HISTORY_MODE (expected continuous, waypoint, topo_direction, topo_v2, topo_v1 or topo)" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || exit 1
source "${SCRIPT_DIR}/../api_env.sh" || exit 1

if [[ "$HISTORY_MODE" == topo_v1 ]]; then
    export PYTHONPATH="${SCRIPT_DIR}/../.topo_deps${PYTHONPATH:+:$PYTHONPATH}"
fi
export CUDA_VISIBLE_DEVICES=5
export HF_HUB_OFFLINE=1
export BERT_LOCAL_PATH=data/grounded_sam/bert-base-uncased
export TOKENIZERS_PARALLELISM=false
export GLOG_minloglevel=0
export MAGNUM_LOG=verbose
export EGL_PLATFORM=surfaceless
unset DISPLAY

TIMESTAMP=$(date +"%m%d-%H%M%S")_base_2
if [[ "$HISTORY_MODE" != continuous ]]; then TIMESTAMP="${TIMESTAMP%_base_2}_${HISTORY_MODE}"; fi
TIMESTAMP="${EXP_NAME:-$TIMESTAMP}"
mkdir -p logs
LOG_FILE="logs/${TIMESTAMP}.log"

flag="--exp-name ${TIMESTAMP}
      --run-type eval
      --exp-config vlnce_baselines/config/r2r.yaml
      --nprocesses ${NPROC:-20}
      --use-navdp
      --episode-file data/datasets/stratified_samples/vlnce_r2r.json
      EVAL.USE_CONTINUOUS_HISTORY ${continuous_history}
      EVAL.USE_TOPO_HISTORY ${topo_history}
      EVAL.TOPO_DIRECTION_ONLY $direction_only
      EVAL.TOPO_V2 $topo_v2
      EVAL.FREEZE_TODO $freeze_todo
      EVAL.TOPO_V2_PROMPT $v2_prompt
      NUM_ENVIRONMENTS 1
      TRAINER_NAME ZS-Evaluator-mp
      TORCH_GPU_IDS [0]
      SIMULATOR_GPU_IDS [0]
      "

echo "Memory mode: ${HISTORY_MODE}"
echo "Starting experiment: ${TIMESTAMP}"
echo "Logging to: ${LOG_FILE}"

python run_mp.py $flag "$@" 2>&1 | tee "${LOG_FILE}"
