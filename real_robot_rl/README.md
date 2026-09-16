# ARX + DSRL + VLAC-Cut real-robot RL

Run the ARX client on the robot computer and DSRL training plus the VLAC-Cut
reward service on the GPU computer. Each computer uses a checkout of the same
VLAC-cut revision. Training and reward inference use separate environments.

## Real-world RL results

Human-labelled success rates use trailing windows of 15 rollouts for Tube and
10 for Tape and Tennis ball, including warmup. Each curve starts at its first
full window.
Each video shows one successful rollout with its saved VLAC-Cut progress prediction.

| Task | Success rate | Rollout and VLAC-Cut prediction |
| --- | --- | --- |
| Tube transfer | ![Tube success rate](assets/tube/success_rate.png) | [![Tube rollout with VLAC-Cut progress](assets/tube/preview.gif)](assets/tube/annotated.mp4)<br>[Rollout](assets/tube/rollout.mp4) · [Annotated video](assets/tube/annotated.mp4) · [Prediction](assets/tube/prediction.jsonl) |
| Tape in box | ![Tape success rate](assets/tape/success_rate.png) | [![Tape rollout with VLAC-Cut progress](assets/tape/preview.gif)](assets/tape/annotated.mp4)<br>[Rollout](assets/tape/rollout.mp4) · [Annotated video](assets/tape/annotated.mp4) · [Prediction](assets/tape/prediction.jsonl) |
| Tennis ball in box | ![Tennis ball success rate](assets/tennis_ball/success_rate.png) | [![Tennis ball rollout with VLAC-Cut progress](assets/tennis_ball/preview.gif)](assets/tennis_ball/annotated.mp4)<br>[Rollout](assets/tennis_ball/rollout.mp4) · [Annotated video](assets/tennis_ball/annotated.mp4) · [Prediction](assets/tennis_ball/prediction.jsonl) |

Curve data: [Tube](assets/tube/success_rate.csv) · [Tape](assets/tape/success_rate.csv) · [Tennis ball](assets/tennis_ball/success_rate.csv).

## Prepare once

1. Robot computer: follow [client installation](client/docs/INSTALL.md), configure
   cameras/CAN/GPU-computer IP, and pass the software and camera checks.
2. GPU computer: follow [server installation](server/README.md), prepare all three
   models, create `server/config.local.env`, and pass the model-file checks.
3. Read [robot safety](client/SAFETY.md). Keep the control network isolated and an
   operator at the robot. The commands below start real hardware operation.

Download the [Tube checkpoint from Google Drive](https://drive.google.com/file/d/1iRg5cK4lrqFR99WyuRlZh9WR4bFbSOot/view) (7.23 GB),
then follow the [verification and extraction steps](server/README.md#models-and-local-configuration).
Set `CHECKPOINT_PATH` to the extracted `openpi-arx-tube-51894` directory.

## Launch

### 1. GPU computer: reward service

In a terminal at `real_robot_rl/server`:

```bash
source config.local.env
CUDA_VISIBLE_DEVICES=1,2,3,4 bash examples/run_vlac_cut_reward_server.sh
curl --noproxy '*' -fsS "http://127.0.0.1:$VLAC_CUT_PORT/health"
```

Wait for a healthy response before starting training. The example assigns GPUs
1–4 to reward inference and GPU 0 to training; adjust these IDs for your hardware.

### 2. Robot computer: ARX client

In a terminal at `real_robot_rl/client`, with Conda available and the configured
client environment installed:

```bash
export OOPSIE_LAB_ID=YOUR_LAB_ID
export OOPSIE_OPERATOR_NAME=YOUR_OPERATOR_NAME
bash scripts/run_robot_service.sh \
  --instruction 'Move the test tube from the transparent rack to the yellow wooden rack' \
  --instruction-http-host 127.0.0.1 --instruction-http-port 7001 \
  --oopsie-recording --oopsie-output-dir logs/oopsie_rollouts \
  --oopsie-policy-name openpi_pi05_dsrl --operator-episode-control \
  --reset-user-confirmation-required --reset-user-confirmation-timeout-sec 0
```

Use your actual lab ID and operator name. The client connects to port 7000 on
the GPU computer and waits for the trainer. Keep this terminal available for
reset confirmation and episode labels.

### 3. GPU computer: DSRL training

In another terminal at `real_robot_rl/server`:

```bash
source config.local.env
export CONFIG_NAME=vlac_arx_singlearm_dsrl_openpi_tube_color_hil_pastmix
export EXPERIMENT_ROOT="$PWD/outputs/tube_$(date +%Y%m%d_%H%M%S)"
export REWARD_NAME=vlac_cut RUN_NAME=dsrl_seed0 DATASET_NAME=online_rollouts
export CONFIG_OVERRIDES="model.model_path=$CHECKPOINT_PATH model.openpi.dsrl_dino_model=$DINO_MODEL_PATH algorithm.vlm_reward.model_path=$VLAC_CUT_MODEL_PATH algorithm.vlm_reward.server_url=http://127.0.0.1:$VLAC_CUT_PORT runner.max_epochs=100 runner.save_interval=1 runner.prefetch_rollouts=false algorithm.vlm_reward.render_reward_video=true env.train.robot_runtime_config.reset_user_confirmation_timeout_sec=0"
CUDA_VISIBLE_DEVICES=0 NPROC=1 ROLLOUT_ENABLED=1 RAW_VIDEO_RECORDING=1 \
  bash examples/run_vlac_arx_singlearm_openpi_dsrl_local.sh
```

The trainer binds robot port 7000 and uses local port 5550 internally. The robot
and trainer must both use pickle. Each reset waits for operator confirmation.
Warmup collects 128 transitions per rank, then real updates begin. The command
starts a **new** 100-epoch run; it does not automatically resume an earlier run.

Checkpoint: `$EXPERIMENT_ROOT/methods/vlac_cut/runs/dsrl_seed0/checkpoint/latest.pt`.
See [server configuration](server/README.md#configuration-and-resume) for resume,
video rendering, checkpoint interval and rollout prefetch settings.

## Reference

- [Client checks and tools](client/README.md)
- [RPC protocol](client/docs/protocol.md)
- [Recordings and Oopsie export](client/docs/recording.md)
- [Service operation](client/docs/operation.md)

Model weights must be downloaded separately; see [model preparation](server/README.md#models-and-local-configuration).
