# ARX + DSRL + VLAC-Cut real-robot RL

Run the ARX client on the robot computer and DSRL training plus the VLAC-Cut
reward service on the GPU computer. Each computer uses a checkout of the same
VLAC-cut revision. Training and reward inference use separate environments.

## Prepare once

1. Robot computer: follow [client installation](client/docs/INSTALL.md), configure
   cameras/CAN/GPU-computer IP, and pass the software and camera checks.
2. GPU computer: follow [server installation](server/README.md), prepare all three
   models, create `server/config.local.env`, and pass the model-file checks.
3. Read [robot safety](client/SAFETY.md). Keep the control network isolated and an
   operator at the robot. The commands below start real hardware operation.

**The matching tube OpenPI checkpoint is required. Its public download URL is
still pending; this is not a self-contained demo without those weights.**

## Launch

### 1. GPU computer: reward service

In a terminal at `real_robot_rl/server`:

```bash
source config.local.env
CUDA_VISIBLE_DEVICES=1,2,3,4 bash examples/run_vlac_cut_reward_server.sh
curl --noproxy '*' -fsS "http://127.0.0.1:$VLAC_CUT_PORT/health"
```

Wait for a healthy response before starting training. Adjust GPU selection for
your hardware; the tested deployment used GPUs 1–4 for reward inference.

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
export CONFIG_OVERRIDES="model.model_path=$TUBE_CHECKPOINT_PATH model.openpi.dsrl_dino_model=$DINO_MODEL_PATH algorithm.vlm_reward.model_path=$VLAC_CUT_MODEL_PATH algorithm.vlm_reward.server_url=http://127.0.0.1:$VLAC_CUT_PORT runner.max_epochs=100 runner.save_interval=1 runner.prefetch_rollouts=false algorithm.vlm_reward.render_reward_video=true env.train.robot_runtime_config.reset_user_confirmation_timeout_sec=0"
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

Tube real-robot sampling, reward computation, updates and checkpoint saving were
validated using existing environments. Source migration additionally passed
108 client tests, cross-host dry-run and an offline update. Fresh installation
from the documented recipes remains to be verified; model weights, recordings
and environments are not stored in this repository.
