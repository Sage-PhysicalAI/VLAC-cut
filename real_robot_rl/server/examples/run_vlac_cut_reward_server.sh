#!/bin/bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"

# shellcheck source=examples/vlac_arx_singlearm_common.sh
source "$ROOT_DIR/examples/vlac_arx_singlearm_common.sh"
vlac_arx_load_user_env

VLAC_CUT_PYTHON=${VLAC_CUT_PYTHON:-"/path/to/vlac-cut-env/bin/python"}
VLAC_CUT_MODEL_PATH=${VLAC_CUT_MODEL_PATH:-"/path/to/VLAC-Cut"}
VLAC_CUT_HOST=${VLAC_CUT_HOST:-"127.0.0.1"}
VLAC_CUT_PORT=${VLAC_CUT_PORT:-8095}
VLAC_CUT_GPUS=${VLAC_CUT_GPUS:-"4,5,6,7"}
VLAC_CUT_SAMPLE_HZ=${VLAC_CUT_SAMPLE_HZ:-2.0}
VLAC_CUT_MAX_NEW_TOKENS=${VLAC_CUT_MAX_NEW_TOKENS:-1024}
VLAC_CUT_STARTUP_TIMEOUT_SEC=${VLAC_CUT_STARTUP_TIMEOUT_SEC:-1800}
VLAC_CUT_URL="http://$VLAC_CUT_HOST:$VLAC_CUT_PORT"

if response=$(curl --noproxy "*" --max-time 5 --fail --silent --show-error \
    "$VLAC_CUT_URL/health" 2>/dev/null) \
    && grep -Eq '"ok"[[:space:]]*:[[:space:]]*true' <<< "$response"; then
    echo "VLAC-Cut reward server is already healthy at $VLAC_CUT_URL"
    exit 0
fi

if [[ -n "${EXPERIMENT_ROOT:-}" ]]; then
    REWARD_NAME=${REWARD_NAME:-vlac_cut}
    RUN_NAME=${RUN_NAME:-$(date +%Y%m%d_%H%M%S)}
    SERVER_RUN_DIR="$EXPERIMENT_ROOT/methods/$REWARD_NAME/runs/$RUN_NAME"
    VLAC_CUT_LOG_DIR=${VLAC_CUT_LOG_DIR:-$SERVER_RUN_DIR}
else
    VLAC_CUT_LOG_DIR=${VLAC_CUT_LOG_DIR:-"$ROOT_DIR/outputs/vlac_cut_server"}
fi

if [[ ! -x "$VLAC_CUT_PYTHON" ]]; then
    echo "VLAC-Cut Python executable not found or not executable: $VLAC_CUT_PYTHON" >&2
    exit 1
fi
if [[ ! -d "$VLAC_CUT_MODEL_PATH" ]]; then
    echo "VLAC-Cut model path not found: $VLAC_CUT_MODEL_PATH" >&2
    exit 1
fi

mkdir -p "$VLAC_CUT_LOG_DIR"
TS=$(date +%Y%m%d_%H%M%S)
if [[ -n "${EXPERIMENT_ROOT:-}" ]]; then
    LOG=${VLAC_CUT_LOG:-"$VLAC_CUT_LOG_DIR/reward_server.log"}
else
    LOG=${VLAC_CUT_LOG:-"$VLAC_CUT_LOG_DIR/server_${TS}.log"}
fi
PID_FILE=${VLAC_CUT_PID_FILE:-"$VLAC_CUT_LOG_DIR/server.pid"}

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$VLAC_CUT_GPUS}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-256}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-256}"
export VIDEO_MIN_TOKEN_NUM="${VIDEO_MIN_TOKEN_NUM:-4}"
export FPS="${FPS:-$VLAC_CUT_SAMPLE_HZ}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

nohup "$VLAC_CUT_PYTHON" tools/vlac_cut_reward_server.py \
    --model-path "$VLAC_CUT_MODEL_PATH" \
    --host "$VLAC_CUT_HOST" \
    --port "$VLAC_CUT_PORT" \
    --sample-hz "$VLAC_CUT_SAMPLE_HZ" \
    --max-new-tokens "$VLAC_CUT_MAX_NEW_TOKENS" \
    > "$LOG" 2>&1 &

echo $! > "$PID_FILE"
echo "VLAC-Cut reward server started"
echo "  pid: $(cat "$PID_FILE")"
echo "  pid_file: $PID_FILE"
echo "  log: $LOG"
if [[ -n "${EXPERIMENT_ROOT:-}" ]]; then
echo "  reward_name: $REWARD_NAME"
    echo "  run_name: $RUN_NAME"
fi
echo "  url: $VLAC_CUT_URL"
echo "  cuda: $CUDA_VISIBLE_DEVICES"

deadline=$((SECONDS + VLAC_CUT_STARTUP_TIMEOUT_SEC))
while (( SECONDS < deadline )); do
    if response=$(curl --noproxy "*" --max-time 5 --fail --silent --show-error \
        "$VLAC_CUT_URL/health" 2>/dev/null) \
        && grep -Eq '"ok"[[:space:]]*:[[:space:]]*true' <<< "$response"; then
        echo "VLAC-Cut reward server is healthy"
        exit 0
    fi
    if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "VLAC-Cut reward server exited during startup; inspect $LOG" >&2
        exit 1
    fi
    sleep 5
done

echo "Timed out waiting for VLAC-Cut reward server at $VLAC_CUT_URL; inspect $LOG" >&2
exit 1
