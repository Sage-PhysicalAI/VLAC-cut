# Client installation

Requirements: ARX single arm, two RGB cameras, working CAN interface, Linux
x86-64, Conda and ROS Humble runtime libraries under `/opt/ros/humble`.
The bundled ARX Python extension requires CPython 3.10. Use a source checkout:
the portable wheel intentionally excludes `bimanual/`.

## Install

On the robot computer:

```bash
git clone https://github.com/InternRobotics/VLAC-cut.git
cd VLAC-cut/real_robot_rl/client
conda create -n arx_rl python=3.10.8 pip -y
conda activate arx_rl
python -m pip install -e .
cp config/robot.env.example config/robot.local.env
```

If an existing compatible environment is available, activate it and install
this checkout there instead. Do not overwrite an existing local configuration.
Edit `config/robot.local.env`. Set `CONDA_ENV=arx_rl` to match the environment
created above (the copied example defaults to `pyarx`), then configure:

| Variable | Value |
| --- | --- |
| `CONDA_ENV` | `arx_rl` or your existing environment name |
| `ROBOT_ID` | `arx_singlearm_0` |
| `CONNECTION_MODE` | `connect` |
| `CONNECT_HOST` | reachable GPU-computer IP |
| `CONNECT_PORT` | `7000` |
| `RPC_CODEC` | `pickle` |
| `FRONT_CAMERA_PATH`, `WRIST_CAMERA_PATH` | stable camera device paths |
| `CAN_NAME` | configured CAN interface, e.g. `can1` |

Use `v4l2-ctl --list-devices` to identify cameras; prefer `/dev/v4l/by-id/` or
`/dev/v4l/by-path/`. Configure the CAN interface using the ARX hardware setup
instructions; the launcher does not replace hardware bring-up. Keep this file
private and gitignored.

## Verify before launch

```bash
python -m unittest discover -s tests -v
python examples/random_policy_dry_run.py
bash scripts/run_robot_service.sh --check-cameras
```

These commands test software and cameras without commanding robot motion.
The launcher sets the source import path and SDK/ROS library paths. Keep Conda
available in the launch terminal because it invokes `conda run -n "$CONDA_ENV"`.
If a native import fails, check the Python 3.10 ABI, architecture, bundled SDK,
and ROS libraries before trying to run the robot.

Continue with [the launch sequence](../../README.md#launch).
