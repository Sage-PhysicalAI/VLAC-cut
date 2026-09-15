#!/bin/bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"

# shellcheck source=examples/vlac_arx_singlearm_common.sh
source "$ROOT_DIR/examples/vlac_arx_singlearm_common.sh"
vlac_arx_load_user_env

NPROC=${NPROC:-1}
ROLLOUT_ENABLED=${ROLLOUT_ENABLED:-1}
CONFIG_NAME=${CONFIG_NAME:-"vlac_arx_singlearm_dsrl_openpi"}
CONFIG="examples/configs/${CONFIG_NAME}.yaml"
BASE_PORT=${BASE_PORT:-5550}

vlac_arx_setup_openpi "$ROOT_DIR"
if [[ "$ROLLOUT_ENABLED" == "1" ]]; then
    vlac_arx_guard_single_robot_nproc "$NPROC" "training" "$0"
fi

OVERRIDES=()
if [[ -n "${EXPERIMENT_ROOT:-}" ]]; then
    REWARD_NAME=${REWARD_NAME:-vlac_cut}
fi
vlac_arx_append_experiment_overrides OVERRIDES run
if [[ "$ROLLOUT_ENABLED" != "1" ]]; then
    OVERRIDES+=("runner.rollout_enabled=false")
fi
if [[ -n "${ROLLOUT_ARCHIVE_DIR:-}" ]]; then
    OVERRIDES+=("runner.rollout_archive_dir=$ROLLOUT_ARCHIVE_DIR")
fi
if [[ -n "${REWARD_LABEL_ROOT:-}" ]]; then
    OVERRIDES+=("runner.reward_label_root=$REWARD_LABEL_ROOT")
fi
vlac_arx_append_config_overrides OVERRIDES
vlac_arx_append_raw_video_overrides OVERRIDES

echo "Launching ARX real DSRL training with OpenPI base"
echo "  config: $CONFIG_NAME"
echo "  nproc: $NPROC"
echo "  rollout_enabled: $ROLLOUT_ENABLED"
echo "  flow_initial_noise_std: ${FLOW_INITIAL_NOISE_STD:-1.0}"
echo "  raw_video_recording: ${RAW_VIDEO_RECORDING:-0}"
echo "  n_step: ${N_STEP:-1}"
if [[ -n "${EXPERIMENT_ROOT:-}" ]]; then
    echo "  experiment_root: $EXPERIMENT_ROOT"
    echo "  reward_name: $REWARD_NAME"
    echo "  run_name: $RUN_NAME"
    echo "  run_dir: $RUN_DIR"
    echo "  reward_labels: ${REWARD_LABEL_ROOT:-$EXPERIMENT_ROOT/methods/$REWARD_NAME/rewards}"
    echo "  rollouts: ${ROLLOUT_ARCHIVE_DIR:-$RUN_DIR/rollouts}"
fi
echo "  wandb: $WANDB_MODE"
echo "  cuda: ${CUDA_VISIBLE_DEVICES:-all visible devices}"

CLIENT_PIDS=()
cleanup() {
    for pid in "${CLIENT_PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait || true
}
trap cleanup EXIT

if [[ "$ROLLOUT_ENABLED" == "1" ]]; then
    for ((i=0; i<NPROC; i++)); do
        "$PYTHON_BIN" -m env_clients.client \
            --config "$CONFIG" \
            --host 0.0.0.0 --port $((BASE_PORT + i)) \
            --rank "$i" --world_size "$NPROC" \
            --modes train \
            --overrides "${OVERRIDES[@]}" &
        CLIENT_PIDS+=($!)
    done
    vlac_arx_wait_for_env_clients "$BASE_PORT" "$NPROC"
fi

"$PYTHON_BIN" -m torch.distributed.run --nproc_per_node="$NPROC" \
    examples/train_offpolicy_rl.py \
    --config-name "$CONFIG_NAME" \
    "${OVERRIDES[@]}"
