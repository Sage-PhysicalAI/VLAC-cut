#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Load public example defaults, then optional gitignored local overrides.
# Existing local files are never deleted; copy robot.env.example → robot.local.env
# once to preserve lab camera/host settings outside git.
load_env_file() {
  local env_file="$1"
  if [[ -f "$env_file" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$env_file"
    set +a
  fi
}

load_env_file "$ROOT_DIR/config/robot.env.example"
load_env_file "$ROOT_DIR/config/robot.local.env"

FRONT_CAMERA_PATH="${FRONT_CAMERA_PATH:?Set FRONT_CAMERA_PATH in config/robot.local.env}"
WRIST_CAMERA_PATH="${WRIST_CAMERA_PATH:?Set WRIST_CAMERA_PATH in config/robot.local.env}"
CAMERA_WIDTH="${CAMERA_WIDTH:-640}"
CAMERA_HEIGHT="${CAMERA_HEIGHT:-480}"
CAMERA_FPS="${CAMERA_FPS:-30}"
ROBOT_ID="${ROBOT_ID:-arx_singlearm_0}"
CONNECTION_MODE="${CONNECTION_MODE:-connect}"
CONNECT_HOST="${CONNECT_HOST:-127.0.0.1}"
CONNECT_PORT="${CONNECT_PORT:-7000}"
BIND_HOST="${BIND_HOST:-127.0.0.1}"
RPC_CODEC="${RPC_CODEC:-pickle}"
CONDA_ENV="${CONDA_ENV:-pyarx}"

is_enabled() {
  case "${1,,}" in
    1|true|yes|on) return 0 ;;
    0|false|no|off|"") return 1 ;;
    *)
      echo "Expected a boolean value, got '$1'." >&2
      exit 2
      ;;
  esac
}

usage() {
  cat <<'EOF'
Usage: bash ./scripts/run_robot_service.sh [OPTIONS] [SERVICE_OPTIONS...]

Options:
  -i, --instruction TEXT  Set the task instruction.
      --instruct TEXT     Alias for --instruction.
      --check-cameras     Check both camera streams, then exit without starting the robot.
  -h, --help              Show this help message and exit.

Forwarded raw-video service options:
      --raw-video-recording
                          Record the synchronized continuous rollout timeline
                          (default: disabled).
      --raw-video-fps FPS Encoded video FPS (default: 30; when enabled, must be
                          positive and equal to --control-freq).
      --raw-video-output-dir DIR
                          Local episode root (default: logs/raw_rollout_videos).
      --raw-video-camera {main_image,wrist_image}
                          Camera recorded into raw_video.mp4 (default: main_image).

Forwarded Oopsie Data options:
      --oopsie-recording Enable synchronized Oopsie v1 HDF5 plus two H.264 MP4s.
      --oopsie-output-dir DIR
                          Episode output root (default: logs/oopsie_rollouts).
      --oopsie-lab-id ID Registered Oopsie lab id (or OOPSIE_LAB_ID).
      --oopsie-operator-name NAME
                          Operator name (or OOPSIE_OPERATOR_NAME).
      --oopsie-policy-name NAME
                          Profile policy identifier (default: openpi_pi05_dsrl).
      --operator-episode-control
                          Enable Enter-to-success and max-step terminal labels;
                          requires --oopsie-recording.

VLARLKit may also configure operator_episode_control=true at runtime.

Environment / config:
  config/robot.local.env  Gitignored overrides (cameras, hosts, ROBOT_ID, ...).
  INSTRUCTION             Default task instruction; overridden by the CLI option.
  CAN_NAME                CAN interface (auto-detects can1 or can3 when unset).
  CONDA_ENV               Conda env name (default: pyarx).
  RPC_CODEC               pickle (VLARLKit-compatible default) or msgpack.

Before a normal hardware launch, both configured cameras must successfully stream
30 frames at 640x480, YUYV, 30 FPS. The first 5 frames are discarded for warmup.
While running, failed reads trigger 2 short retries followed by up to 20 camera
reopen attempts at 0.5-second intervals using the configured device paths.

Other options are forwarded to vlac_arx_singlearm_robot_service.py and can
override the launcher's built-in defaults.

Example:
  cp config/robot.env.example config/robot.local.env   # once
  bash ./scripts/run_robot_service.sh \
    --instruction "Place the red block into the blue bowl" \
    --raw-video-recording \
    --raw-video-fps 30 \
    --raw-video-output-dir logs/raw_rollout_videos \
    --raw-video-camera main_image \
    --oopsie-recording \
    --oopsie-lab-id "$OOPSIE_LAB_ID" \
    --oopsie-operator-name "$OOPSIE_OPERATOR_NAME"

VLARLKit may instead set raw_video_recording, raw_video_fps,
raw_video_output_dir, and raw_video_camera through the runtime configure RPC;
no launcher restart is required before the next episode.
EOF
}

instruction="${INSTRUCTION:-}"
check_cameras_only=false
dry_run=false
service_args=()

while (($#)); do
  case "$1" in
    -i|--instruction|--instruct)
      if (($# < 2)); then
        echo "Missing value for $1" >&2
        usage >&2
        exit 2
      fi
      instruction="$2"
      shift 2
      ;;
    --instruction=*|--instruct=*)
      instruction="${1#*=}"
      shift
      ;;
    --check-cameras)
      check_cameras_only=true
      shift
      ;;
    --dry-run)
      dry_run=true
      service_args+=("$1")
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      service_args+=("$@")
      break
      ;;
    *)
      service_args+=("$1")
      shift
      ;;
  esac
done

check_camera() {
  local camera_name="$1"
  local camera_path="$2"
  local resolved_path
  local check_output

  if [[ ! -e "$camera_path" ]]; then
    echo "Camera '${camera_name}' is missing: ${camera_path}" >&2
    return 1
  fi

  resolved_path="$(readlink -f -- "$camera_path")"
  if [[ ! -c "$resolved_path" ]]; then
    echo "Camera '${camera_name}' does not resolve to a video device: ${camera_path} -> ${resolved_path}" >&2
    return 1
  fi

  echo "Checking camera '${camera_name}': ${camera_path} -> ${resolved_path}"
  if ! check_output="$(
    timeout --signal=INT --kill-after=2s 8s v4l2-ctl \
      --device="$camera_path" \
      --set-fmt-video="width=${CAMERA_WIDTH},height=${CAMERA_HEIGHT},pixelformat=YUYV" \
      --set-parm="$CAMERA_FPS" \
      --stream-mmap=3 \
      --stream-poll \
      --stream-skip=5 \
      --stream-count=30 \
      2>&1
  )"; then
    echo "Camera '${camera_name}' failed to stream. It may be disconnected or in use by another process." >&2
    if [[ -n "$check_output" ]]; then
      printf '%s\n' "$check_output" >&2
    fi
    return 1
  fi

  echo "Camera '${camera_name}' passed: ${CAMERA_WIDTH}x${CAMERA_HEIGHT} YUYV @ ${CAMERA_FPS} FPS"
}

if [[ -n "$instruction" ]]; then
  service_args+=(--instruction "$instruction")
  echo "Using task instruction: ${instruction}"
fi

operator_control_requested=false
oopsie_recording_requested=false
for arg in "${service_args[@]}"; do
  case "$arg" in
    --operator-episode-control)
      operator_control_requested=true
      ;;
    --oopsie-recording)
      oopsie_recording_requested=true
      ;;
  esac
done
if [[ "$operator_control_requested" == true && "$oopsie_recording_requested" == false ]]; then
  echo "--operator-episode-control requires --oopsie-recording; refusing to start without persistent Oopsie labels." >&2
  exit 2
fi

mkdir -p logs

export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$ROOT_DIR/bimanual/api/arx_x5_src:/opt/ros/humble/lib:/opt/ros/humble/lib/x86_64-linux-gnu:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ "$check_cameras_only" == true || "$dry_run" == false ]]; then
  if ! command -v v4l2-ctl >/dev/null 2>&1; then
    echo "v4l2-ctl is required for camera checks. Install the v4l-utils package." >&2
    exit 1
  fi
  if ! command -v timeout >/dev/null 2>&1; then
    echo "timeout is required for camera checks. Install the coreutils package." >&2
    exit 1
  fi

  if [[ "$FRONT_CAMERA_PATH" == *YOUR_FRONT_CAMERA* || "$WRIST_CAMERA_PATH" == *YOUR_WRIST_CAMERA* ]]; then
    echo "Camera paths still look like placeholders. Copy config/robot.env.example to" >&2
    echo "config/robot.local.env and set FRONT_CAMERA_PATH / WRIST_CAMERA_PATH." >&2
    exit 1
  fi

  camera_check_failed=false
  if ! check_camera "front" "$FRONT_CAMERA_PATH"; then
    camera_check_failed=true
  fi
  if ! check_camera "wrist" "$WRIST_CAMERA_PATH"; then
    camera_check_failed=true
  fi
  if [[ "$camera_check_failed" == true ]]; then
    echo "Camera preflight failed; robot service was not started." >&2
    exit 1
  fi
fi

if [[ "$check_cameras_only" == true ]]; then
  echo "Both cameras passed the stream check; robot service was not started."
  exit 0
fi

if [[ -z "${CAN_NAME:-}" ]]; then
  if [[ -e /sys/class/net/can1 ]]; then
    CAN_NAME=can1
  elif [[ -e /sys/class/net/can3 ]]; then
    CAN_NAME=can3
  else
    echo "No CAN interface found. Expected can1 or can3 under /sys/class/net." >&2
    exit 1
  fi
fi

echo "Using CAN interface: ${CAN_NAME}"
echo "Robot id: ${ROBOT_ID}  connection_mode: ${CONNECTION_MODE}"

launch_args=(
  --robot-id "${ROBOT_ID}"
  --connection-mode "${CONNECTION_MODE}"
  --rpc-codec "${RPC_CODEC}"
  --can-name "${CAN_NAME}"
  --camera-preview-path logs/camera_preview.jpg
  --camera-auto-reconnect
  --camera-read-retries 2
  --camera-reconnect-attempts 20
  --camera-reconnect-delay-sec 0.5
  --robot.cameras "{\"front\":{\"type\":\"opencv\",\"index_or_path\":\"${FRONT_CAMERA_PATH}\",\"fourcc\":\"YUYV\",\"width\":${CAMERA_WIDTH},\"height\":${CAMERA_HEIGHT},\"fps\":${CAMERA_FPS}},\"wrist\":{\"type\":\"opencv\",\"index_or_path\":\"${WRIST_CAMERA_PATH}\",\"fourcc\":\"YUYV\",\"width\":${CAMERA_WIDTH},\"height\":${CAMERA_HEIGHT},\"fps\":${CAMERA_FPS}}}"
)

case "${CONNECTION_MODE}" in
  connect)
    launch_args+=(--connect-host "${CONNECT_HOST}" --connect-port "${CONNECT_PORT}")
    echo "Connecting REP to tcp://${CONNECT_HOST}:${CONNECT_PORT}"
    ;;
  bind)
    launch_args+=(--bind-host "${BIND_HOST}" --port "${BIND_PORT:-${CONNECT_PORT}}")
    echo "Binding REP on tcp://${BIND_HOST}:${BIND_PORT:-${CONNECT_PORT}}"
    ;;
  *)
    echo "Unknown CONNECTION_MODE='${CONNECTION_MODE}' (expected bind or connect)." >&2
    exit 2
    ;;
esac

exec conda run --no-capture-output -n "${CONDA_ENV}" python -u vlac_arx_singlearm_robot_service.py \
  "${launch_args[@]}" \
  "${service_args[@]}"
