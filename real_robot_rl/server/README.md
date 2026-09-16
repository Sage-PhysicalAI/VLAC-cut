# DSRL training server

Use a Linux GPU computer with Python 3.11. Training, OpenPI dependencies and
VLAC-Cut reward inference have separate environments. The launch example assigns
one GPU to training and four to VLAC-Cut; available memory must accommodate
online/target/rollout models and the reward model. Do not install the repository
root's unpinned inference requirements into the training environment.

## Install

```bash
git clone https://github.com/InternRobotics/VLAC-cut.git
cd VLAC-cut/real_robot_rl/server
uv sync --frozen
```

Prepare the pinned upstream OpenPI checkout in a separate directory. Replace
`/path/to/openpi` with your chosen absolute directory:

```bash
git clone https://github.com/RLinf/openpi.git /path/to/openpi
git -C /path/to/openpi checkout c5dc4b9296a1a4739bf52828f28a579f12dce763
(cd /path/to/openpi && uv sync --frozen)
cp -a /path/to/openpi/src/openpi/models_pytorch/transformers_replace/. \
  /path/to/openpi/.venv/lib/python3.11/site-packages/transformers/
```

The copy applies OpenPI's required compatibility patch to its environment,
without changing the upstream source. The launcher uses the server Python,
OpenPI source, backend package and OpenPI site-packages together.

Select an existing VLAC-Cut reward environment, or prepare one separately:

```bash
uv venv --python 3.11 /path/to/vlac-env
uv pip install --python /path/to/vlac-env/bin/python \
  'torch==2.6.0' 'torchvision==0.21.0' 'transformers==4.57.6' \
  'ms-swift==3.12.4' 'qwen-vl-utils==0.0.14' 'decord==0.6.0' \
  'numpy==1.26.4' Pillow opencv-python-headless imageio imageio-ffmpeg
```

The training dependencies use Torch 2.7.1 and OpenPI-side Transformers 4.53.2.
Keep the training and reward dependencies in their separate environments.

## Models and local configuration

| Setting | Required resource |
| --- | --- |
| `VLAC_CUT_MODEL_PATH` | [VLAC-Cut release](https://huggingface.co/InternRobotics/VLAC-Cut), including weights **and** `quick_start/run_example.py` |
| `CHECKPOINT_PATH` | [Tube OpenPI step-51894 checkpoint](https://drive.google.com/file/d/1iRg5cK4lrqFR99WyuRlZh9WR4bFbSOot/view) (Google Drive, 7.23 GB): `model.safetensors`, `config.json`, `assets/assets/norm_stats.json` |
| `DINO_MODEL_PATH` | [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small): weights, config and processor config |

Download `openpi-arx-tube-51894.zip` and its [SHA-256 checksum file](https://drive.google.com/file/d/1nGIgbbyMTkjvGv5amoGiPpmhChMHqA4R/view)
from Google Drive into the same directory. Verify and extract them:

```bash
sha256sum -c openpi-arx-tube-51894.zip.sha256
unzip openpi-arx-tube-51894.zip -d /path/to/checkpoints
export CHECKPOINT_PATH=/path/to/checkpoints/openpi-arx-tube-51894
```

Archive SHA-256: `f7ec1d4fa9691a2b09ea0d76ed0188d725ee3d3020f4cf813ca2d1cfa9ad5b10`.
Use this matching checkpoint for the Tube task; a generic OpenPI checkpoint is
not equivalent. A weights-only VLAC-Cut download also needs the matching release
`quick_start/` code; the loader does not assume the root `scripts/run_example.py`
is equivalent.

With a Hugging Face CLI installed, the VLAC-Cut download command is:

```bash
hf download InternRobotics/VLAC-Cut --local-dir /path/to/VLAC-Cut
```

Verify the required `quick_start/` file after downloading; do not start with an
incomplete release directory.

For DINO, use revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`.
With a Hugging Face CLI already installed, download the files to your model directory:

```bash
hf download facebook/dinov2-small \
  --revision ed25f3a31f01632728cabb09d1542f84ab7b0056 \
  --include config.json preprocessor_config.json model.safetensors \
  --local-dir /path/to/dinov2-small
```

From `real_robot_rl/server`:

```bash
cp config.env.example config.local.env
# Edit every /path/to/... value; PYTHON_BIN may select an existing training environment.
source config.local.env
test -x "$PYTHON_BIN" && test -x "$VLAC_CUT_PYTHON"
test -d "$OPENPI_ROOT/src/openpi"
test -d "$OPENPI_ROOT/.venv/lib/python3.11/site-packages"
test -f "$VLAC_CUT_MODEL_PATH/quick_start/run_example.py"
test -f "$CHECKPOINT_PATH/model.safetensors"
test -f "$CHECKPOINT_PATH/config.json"
test -f "$CHECKPOINT_PATH/assets/assets/norm_stats.json"
test -f "$DINO_MODEL_PATH/model.safetensors"
test -f "$DINO_MODEL_PATH/config.json"
test -f "$DINO_MODEL_PATH/preprocessor_config.json"
```

Resolve any failing check before launch. Source the local file in each server
terminal; it is gitignored. Continue with [the launch sequence](../README.md#launch).

## Configuration and resume

The tube preset is `vlac_arx_singlearm_dsrl_openpi_tube_color_hil_pastmix`.
Other supplied presets cover tape and tennis-ball tasks; they require their
matching checkpoint, normalization assets and task instruction. The launch
instructions in this repository use the tube preset.

Append overrides to `CONFIG_OVERRIDES` before invoking the existing launcher:

- `runner.resume_from=/path/to/previous/run` restores model, optimizer and replay
  from the run directory containing `checkpoint/latest.pt`. Keep compatible
  model/replay settings. `runner.max_epochs` is the total target epoch count.
- `runner.save_interval=5` saves less often than the quick-start's per-epoch setting.
- `algorithm.vlm_reward.render_reward_video=false` disables the extra annotated
  reward video while preserving reward computation and robot-side recordings.
- `runner.prefetch_rollouts=true` allows subsequent sampling to overlap background
  processing, changing the scheduling from the quick-start's sequential mode.

Changing the reward definition is a separate experiment choice; the tube preset
uses `progress_minus_one`. Checkpoints and replay are stored in the experiment
output, not in the source tree.
