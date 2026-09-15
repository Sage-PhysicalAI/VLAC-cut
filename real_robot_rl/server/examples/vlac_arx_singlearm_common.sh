#!/bin/bash

vlac_arx_load_user_env() {
    if [[ -f "$HOME/.bashrc" ]]; then
        set +u
        # shellcheck source=/dev/null
        source "$HOME/.bashrc"
        set -u
    fi
    if [[ -f "$HOME/.config/vlarlkit/wandb.env" ]]; then
        # Keep per-user W&B credentials and proxy settings out of the repository.
        source "$HOME/.config/vlarlkit/wandb.env"
    fi

    if [[ -n "${http_proxy:-}" ]]; then
        export HTTP_PROXY="$http_proxy"
    else
        export http_proxy="${HTTP_PROXY:-}"
    fi
    if [[ -n "${https_proxy:-}" ]]; then
        export HTTPS_PROXY="$https_proxy"
    else
        export https_proxy="${HTTPS_PROXY:-}"
    fi
    export ALL_PROXY="${http_proxy:-${HTTP_PROXY:-}}"
    export all_proxy="$ALL_PROXY"
    export NO_PROXY="${NO_PROXY:-${no_proxy:-}}"
    export no_proxy="${no_proxy:-${NO_PROXY:-}}"
    export WANDB_MODE="${WANDB_MODE:-online}"
    export WANDB_INIT_TIMEOUT="${WANDB_INIT_TIMEOUT:-300}"
}

vlac_arx_setup_openpi() {
    local root_dir="$1"

    OPENPI_ROOT=${OPENPI_ROOT:-"/path/to/openpi"}
    PYTHON_BIN=${PYTHON_BIN:-"$root_dir/.venv/bin/python"}
    OPENPI_SITE="$OPENPI_ROOT/.venv/lib/python3.11/site-packages"
    export OPENPI_ROOT PYTHON_BIN OPENPI_SITE
    export PYTHONPATH="$OPENPI_ROOT/packages/openpi-client/src:$OPENPI_ROOT/src:$root_dir/model_backends/openpi:$OPENPI_SITE:${PYTHONPATH:-}"

    if [[ ! -x "$PYTHON_BIN" ]]; then
        echo "Python executable not found or not executable: $PYTHON_BIN" >&2
        exit 1
    fi
    if [[ ! -d "$OPENPI_ROOT/src/openpi" ]]; then
        echo "OpenPI source not found: $OPENPI_ROOT/src/openpi" >&2
        exit 1
    fi
    if [[ ! -d "$OPENPI_SITE" ]]; then
        echo "OpenPI site-packages not found: $OPENPI_SITE" >&2
        exit 1
    fi
}

vlac_arx_guard_single_robot_nproc() {
    local nproc="$1"
    local run_kind="$2"
    local script_path="$3"

    if (( nproc > 1 )) && [[ "${ALLOW_MULTI_RANK_REAL_ROBOT:-0}" != "1" ]]; then
        cat >&2 <<EOF
Refusing to launch NPROC=$nproc against a real robot config by default.

Multi-rank real-robot $run_kind needs one safe env/robot endpoint per rank.
For the current single-robot config, use NPROC=1.

If the config has total_num_envs >= NPROC and distinct robot_servers for every
rank, rerun with:
  ALLOW_MULTI_RANK_REAL_ROBOT=1 NPROC=$nproc $script_path
EOF
        exit 2
    fi
}

vlac_arx_reject_config_overrides() {
    local script_path="$1"
    local generic_script="${2:-examples/run_vlac_arx_singlearm_openpi_dsrl_local.sh}"

    if [[ -n "${CONFIG_OVERRIDES:-}" ]]; then
        cat >&2 <<EOF
$script_path is a reproducible preset and does not accept CONFIG_OVERRIDES.
Use $generic_script for custom Hydra overrides.
EOF
        exit 2
    fi
}

vlac_arx_guard_new_output_paths() {
    local path

    for path in "$@"; do
        if [[ -e "$path" ]]; then
            echo "Refusing to overwrite existing experiment output: $path" >&2
            exit 2
        fi
    done
}

vlac_arx_require_reward_service() {
    local reward_name="$1"
    local server_url="$2"
    local response

    if ! response=$(curl --noproxy "*" --max-time 5 --fail --silent --show-error \
        "$server_url/health"); then
        echo "$reward_name reward service is unavailable: $server_url" >&2
        exit 2
    fi
    if ! grep -Eq '"ok"[[:space:]]*:[[:space:]]*true' <<< "$response"; then
        echo "$reward_name reward service returned an unhealthy response: $response" >&2
        exit 2
    fi
}

vlac_arx_wait_for_env_clients() {
    local base_port="$1"
    local nproc="$2"
    local timeout_sec="${3:-75}"
    local deadline=$((SECONDS + timeout_sec))

    while (( SECONDS < deadline )); do
        local ready=1
        for ((i=0; i<nproc; i++)); do
            if ! ss -H -ltn "sport = :$((base_port + i))" | grep -q LISTEN; then
                ready=0
                break
            fi
        done
        if (( ready == 1 )); then
            return 0
        fi
        for pid in "${CLIENT_PIDS[@]}"; do
            if ! kill -0 "$pid" 2>/dev/null; then
                echo "Environment client exited before becoming ready" >&2
                return 1
            fi
        done
        sleep 1
    done

    echo "Timed out waiting for env clients to listen on ports $base_port-$((base_port + nproc - 1))" >&2
    return 1
}

vlac_arx_require_free_env_client_ports() {
    local base_port="$1"
    local nproc="$2"

    for ((i=0; i<nproc; i++)); do
        local port=$((base_port + i))
        if ss -H -ltn "sport = :$port" | grep -q LISTEN; then
            echo "Environment client port $port is already in use; stop the existing run first." >&2
            return 2
        fi
    done
}

vlac_arx_append_config_overrides() {
    local -n target="$1"
    local user_overrides=()

    if [[ -n "${MAX_EPISODE_STEPS:-}" ]]; then
        target+=("env.train.max_episode_steps=$MAX_EPISODE_STEPS")
    fi
    if [[ -n "${RESET_USER_CONFIRMATION_TIMEOUT_SEC:-}" ]]; then
        target+=(
            "env.train.robot_runtime_config.reset_user_confirmation_timeout_sec=$RESET_USER_CONFIRMATION_TIMEOUT_SEC"
        )
    fi
    if [[ -n "${FLOW_INITIAL_NOISE_STD:-}" ]]; then
        target+=("model.openpi.flow_initial_noise_std=$FLOW_INITIAL_NOISE_STD")
    fi
    if [[ -n "${REWARD_INSTRUCTION:-}" ]]; then
        local reward_instruction="$REWARD_INSTRUCTION"
        reward_instruction=${reward_instruction//\\/\\\\}
        reward_instruction=${reward_instruction//\'/\\\'}
        target+=("algorithm.vlm_reward.task_instruction='$reward_instruction'")
    fi
    if [[ -n "${REWARD_TASK_PLAN:-}" ]]; then
        local reward_task_plan="$REWARD_TASK_PLAN"
        reward_task_plan=${reward_task_plan//\\/\\\\}
        reward_task_plan=${reward_task_plan//\'/\\\'}
        target+=("algorithm.vlm_reward.task_plan='$reward_task_plan'")
    fi
    if [[ -n "${INITIAL_UPDATE_STEPS:-}" ]]; then
        if ! [[ "$INITIAL_UPDATE_STEPS" =~ ^[0-9]+$ ]]; then
            echo "INITIAL_UPDATE_STEPS must be a non-negative integer, got: $INITIAL_UPDATE_STEPS" >&2
            exit 2
        fi
        target+=("runner.initial_update_steps=$INITIAL_UPDATE_STEPS")
    fi
    if [[ -n "${N_STEP:-}" ]]; then
        if ! [[ "$N_STEP" =~ ^[1-9][0-9]*$ ]]; then
            echo "N_STEP must be a positive integer, got: $N_STEP" >&2
            exit 2
        fi
        target+=("algorithm.n_step=$N_STEP")
    fi

    if [[ -n "${CONFIG_OVERRIDES:-}" ]]; then
        read -r -a user_overrides <<< "$CONFIG_OVERRIDES"
        target+=("${user_overrides[@]}")
    fi
}

vlac_arx_append_raw_video_overrides() {
    local -n target="$1"
    local enabled="${RAW_VIDEO_RECORDING:-0}"

    case "$enabled" in
        0|false|FALSE|no|NO)
            return
            ;;
        1|true|TRUE|yes|YES)
            ;;
        *)
            echo "RAW_VIDEO_RECORDING must be 0 or 1, got: $enabled" >&2
            exit 2
            ;;
    esac

    target+=("env.train.robot_runtime_config.raw_video_recording=true")
    target+=("env.train.robot_runtime_config.raw_video_fps=${RAW_VIDEO_FPS:-30}")
    target+=("env.train.robot_runtime_config.raw_video_output_dir=${RAW_VIDEO_OUTPUT_DIR:-logs/raw_rollout_videos}")
    target+=("env.train.robot_runtime_config.raw_video_camera=${RAW_VIDEO_CAMERA:-main_image}")
}

vlac_arx_append_experiment_overrides() {
    local -n target="$1"
    local layout_kind="$2"

    if [[ -z "${EXPERIMENT_ROOT:-}" ]]; then
        return 0
    fi

    DATASET_NAME=${DATASET_NAME:-base}
    target+=(
        "runner.experiment_root=$EXPERIMENT_ROOT"
        "runner.dataset_name=$DATASET_NAME"
    )

    if [[ "$layout_kind" == "dataset" ]]; then
        RESOLVED_DATASET_DIR="$EXPERIMENT_ROOT/datasets/$DATASET_NAME"
        target+=("hydra.run.dir=$RESOLVED_DATASET_DIR")
        export DATASET_NAME RESOLVED_DATASET_DIR
        return 0
    fi

    if [[ -z "${REWARD_NAME:-}" ]]; then
        echo "REWARD_NAME is required when EXPERIMENT_ROOT is set for training" >&2
        exit 2
    fi
    RUN_NAME=${RUN_NAME:-$(date +%Y%m%d_%H%M%S)}
    RUN_DIR="$EXPERIMENT_ROOT/methods/$REWARD_NAME/runs/$RUN_NAME"
    target+=(
        "runner.reward_name=$REWARD_NAME"
        "runner.run_name=$RUN_NAME"
        "hydra.run.dir=$RUN_DIR"
    )
    export DATASET_NAME RUN_NAME RUN_DIR
}
