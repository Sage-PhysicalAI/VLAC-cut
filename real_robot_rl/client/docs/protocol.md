# ARX robot RPC protocol

Deployment and installation: [../../README.md](../../README.md).

## Transport Protocol

- Socket pattern: ZMQ `REQ/REP`
- Serialization: Python pickle by default, matching the tested VLARLKit
  real-robot client. Optional bounded MessagePack uses `rpc_codec.py` for the
  NumPy-array representation and requires support on both peers.
- One request receives exactly one response.
- Direct mode: robot `REP` binds, VLARLKit `REQ` connects.
- Reverse mode: VLARLKit `REQ` binds, robot `REP` connects. Request/response
  semantics are unchanged.
- Limit non-loopback ZMQ or instruction HTTP to a trusted isolated network
  because the protocol does not authenticate peers. Deserializing the default
  pickle codec can execute peer-controlled code, so the peer must be trusted.

Request format:

```python
{
    "method": (
        "health" | "configure" | "reset" | "observe" | "step" |
        "chunk_step" | "finalize_episode"
    ),
    "kwargs": {...},
}
```

Successful response:

```python
{
    "ok": True,
    "result": ...
}
```

Failed response:

```python
{
    "ok": False,
    "error": "human readable error message",
}
```

The robot service should catch robot/control exceptions and return `ok=False`.
Timeouts or process death are fatal rollout errors on the VLARLKit side.

## Required Methods

### `health`

Request:

```python
{"method": "health", "kwargs": {}}
```

Result:

```python
{"status": "ok", "robot_id": "arx_left_table"}
```

### `reset`

Request:

```python
{
    "method": "reset",
    "kwargs": {
        "seed": 0,
        "options": {
            "robot_name": "arx_left_table"
        },
    },
}
```

Result:

```python
{
    "observation": observation,
    "info": {
        "episode_id": 0,
        "robot_id": "arx_left_table",
        # Non-None when this reset completed a pending previous episode.
        "previous_episode_finalize": None,
    },
}
```

`seed` may be ignored if deterministic physical reset is unavailable. `options`
is for robot-side task scheduling metadata. VLARLKit does not put the task
instruction in its config.

If operator confirmation is enabled, reset waits for Enter after the robot has
homed. A positive confirmation timeout rejects the reset when it expires; it
must never be treated as implicit approval. A timeout of `0` waits indefinitely
and can only proceed after Enter is received.

There is an additional ordered workflow after a labelled max-step finalize:

1. `finalize_episode` has already stopped the previous sampler, collected the
   mandatory `1`/`2` label, homed the robot, and published the old episode.
2. The following `reset` must not command a second home/reset motion.
3. It exposes the idempotent old result as
   `info["previous_episode_finalize"]`.
4. It shows the normal, separate scene-confirmation prompt. Input consumed by
   the label prompt must not also confirm the reset. Only a new Enter may start
   the next episode.

The exact two-input workflow therefore requires both operator episode control
and reset confirmation to be enabled. A zero reset-confirmation timeout is
recommended when the final Enter must remain mandatory without a deadline.

### `observe`

Request:

```python
{"method": "observe", "kwargs": {}}
```

Result:

```python
{
    "observation": observation,
    "info": {
        "robot_id": "arx_left_table"
    },
}
```

`observe` must not execute a robot action.

### `finalize_episode`

VLARLKit sends this episode-boundary request after a rollout is truncated and
again while EnvServer closes. The method never resets/homes the robot, executes
an action, or marks the environment done, except for the explicit max-step
operator workflow below, which homes only after the label is durable.

Ordinarily it synchronously seals the current raw MP4 and, when enabled, the
Oopsie HDF5 and two-camera MP4 set. It captures a monotonic episode-end boundary
and commits every scheduled tick strictly before that boundary (retaining tick
zero for a nonempty episode); this is not an extra policy observation, and no
sample may be added at or after the boundary.

An unlabeled `max_episode_steps` request under operator episode control is the
exception. It must capture and freeze the first boundary, reject future samples,
wait indefinitely for an exact `1` (success) or `2` (failure), atomically persist
that label, home the robot, publish the labelled raw/Oopsie episode, and return
the label in this same response. The following `reset` skips home and performs
only the separate scene-confirmation workflow specified above.

Request:

```python
{
    "method": "finalize_episode",
    "kwargs": {"reason": "max_episode_steps"},
}
```

Labelled max-step result (failure example):

```python
{
    "episode_id": 1,
    "robot_id": "arx_left_table",
    "raw_video": {
        "episode_id": 1,
        "finalized": True,
        "pending": False,
        "frame_count": 512,
        "complete": True,
        "video_path": "/.../raw_video.mp4",
        "metadata_path": "/.../raw_video.json",
        "error": None,
    },
    "oopsie": {                  # None when Oopsie recording is disabled
        "complete": True,
        "pending": False,
        "sample_count": 512,
    },
    "recording_dropped_samples": 0,
    "sampling_deadline_miss_count": 0,
    "max_sampling_lateness_sec": 0.0,
    "human_success": False,
    "human_label": 0,
    "status": "pending_reset",
    "accepted": True,
    "boundary_frozen": True,
    "pending_human_label": False,
    "episode_end_reason": "operator_failure_label",
}
```

For an ordinary synchronous finalization, `status` is `"finalized"`, both
pending flags are false, and the raw/Oopsie objects contain their normal final
paths and boolean `complete` values. The service releases all writers and
publishes final metadata before that ordinary response.

The method must be idempotent. A repeated request for an already finalized
episode succeeds with `raw_video.finalized == False` and must not rewrite or
damage the MP4 or re-encode Oopsie videos. Repeated finalize requests while the
labelled max-step episode awaits the next reset must keep returning the original
episode: the first boundary, episode id, and nonempty reason win even if a later
caller supplies another reason such as `env_server_close`. Repetition must not
accept another label, home twice, or re-encode the published episode.

`reason` is trimmed, must not be empty, and is at most 128 characters. The
response contains paths and counters only, never image frames or MP4 bytes.
While pending, `step` and `chunk_step` must fail before sending a command to the
robot. A `configure` request that would change robot or recorder values must be
rejected so the frozen episode cannot be altered; an exact idempotent replay of
current values may return the current configuration without mutating state.
Changing `operator_episode_control` may affect future episodes, but it does not
alter the frozen, already labelled episode. `reset` clears that pending boundary
after reusing its settled publication result, whether the Oopsie export was
published or explicitly excluded.

`raw_video.finalized` means this request changed the recorder from active to
stopped; it remains `True` even if closing the writer later reports an error.
`raw_video.complete` means both writer release and final metadata succeeded.
When `complete` is `False`, the caller must surface `raw_video.error` and treat
the file as potentially incomplete, while still preserving the already
executed rollout. Likewise, `oopsie.complete == False` or a nonzero
`recording_dropped_samples` means the synchronized export must not be uploaded
as a complete Oopsie episode. Once the recorder has safely settled and excluded
that output, the service must still return the durable `human_label`; the next
`reset` clears the pending boundary and continues with an unused episode ID.
Sampler/writer shutdown failures that leave sinks potentially active remain
hard errors and must block a new episode.

On graceful CLI shutdown, an unresolved operator-controlled boundary still
requires a strict `1`/`2` label before it may be published. There is no
subsequent scene-confirmation prompt because no next episode will start.
If shutdown home fails, stdin is unavailable, or labeling is interrupted, the
service must not invent a success value: it may close the independent raw video,
but must discard the unlabeled Oopsie partial output while still releasing
hardware and camera resources.

### `step`

Request:

```python
{
    "method": "step",
    "kwargs": {
        "action": np.ndarray,  # shape [action_dim], float32-compatible
    },
}
```

Result:

```python
{
    "observation": observation,
    "reward": 0.0,
    "truncated": False,
    "info": {
        "episode_len": 1,
        "robot_id": "arx_left_table"
    },
}
```

The service should block until the primitive action has been executed and the
post-action observation is available. VLARLKit does not use robot-side terminal
signals for this environment. `truncated` is for external interruption or
robot-side time limits.

### `chunk_step`

VLARLKit uses this method for rollout. `step` remains useful for smoke tests.

Request:

```python
{
    "method": "chunk_step",
    "kwargs": {
        "action_chunk": np.ndarray,  # shape [chunk_size, action_dim]
    },
}
```

Result:

```python
{
    "observation": observation,
    "rewards": [0.0, ...],
    "truncations": [False, ...],
    "infos": [step_info_or_none, ...],
    "executed_count": 8,
    "info": {
        "episode_len": 8,
        "robot_id": "arx_left_table",
        "chunk_size": 8,
        "executed_count": 8,
        "vlm_trace": {
            "enabled": True,
            "episode_id": 1,
            "robot_id": "arx_left_table",
            "sample_hz": 2.0,
            "camera": "main_image",
            "manifest_path": "logs/vlm_reward_episodes/.../manifest.json",
            "frame_count": 4,
            "chunk": {
                "chunk_index": 0,
                "timestamp_start_sec": 0.0,
                "timestamp_end_sec": 0.8,
                "chunk_size": 8,
                "executed_count": 8,
            },
        },
    },
}
```

With `chunk_action_mode="delta_chunk"`, pose-mode execution computes every
target from the chunk-start state plus that action's 6D pose delta. With
`chunk_action_mode="delta_accumulation"`, pose deltas are accumulated inside the
chunk. With `chunk_action_mode="delta_step"`, each action is executed relative
to the current state after the previous action. The gripper dimension remains
an absolute target in all modes. If robot-side truncation happens inside a
chunk, the service must stop executing tail actions, fill remaining
`truncations` with `True`, and set `executed_count` to the number of actions
physically executed.

If VLM reward recording is enabled, the service must record chunk start/end
timestamps with the same robot-service-relative monotonic clock used for video
frame timestamps.

### Optional VLM Reward Video Recording

The real robot service may record episode video for server-side Qwen/VLAC-Cut
reward inference. It must not run VLM inference locally.

Runtime configuration keys:

```python
{
    "video_reward_recording": bool,        # default False
    "video_reward_sample_hz": float,       # default 2.0
    "video_reward_output_dir": str,        # directory for episode folders
    "video_reward_camera": "main_image" | "wrist_image",
}
```

When enabled, `reset` starts a new episode recorder and writes one initial
frame. During action execution, observations are sampled at
`video_reward_sample_hz` and saved as JPEG frames. The service writes a
`manifest.json` containing:

- `episode_id`, `robot_id`, `instruction`, `sample_hz`, `camera`
- `frames[*].frame_index`, `frames[*].timestamp_sec`, `frames[*].path`
- `chunks[*].chunk_index`, `timestamp_start_sec`, `timestamp_end_sec`,
  `chunk_size`, `executed_count`

The manifest path must be readable by the server-side VLM reward process.

### Optional Raw Rollout Video Recording

The robot service must also support a full-rate, robot-local recording mode for
human review. VLARLKit supplies these keys in the runtime `configure` request:

```python
{
    "raw_video_recording": bool,          # default False
    "raw_video_fps": float,               # default 30.0
    "raw_video_output_dir": str,          # default "logs/raw_rollout_videos"
    "raw_video_camera": "main_image" | "wrist_image",  # default "main_image"
}
```

`raw_video_fps` must be finite, greater than zero, and equal to `control_freq`.
The production configuration sets both values to `30` so encoded playback
preserves wall-clock time independently of action RPC arrival rate. An invalid
configuration must be rejected before an episode begins.

On `reset`, the service starts a recorder for the new episode after robot home,
operator confirmation, and the fresh-frame barrier. Camera workers capture
continuously. The recording timeline starts with the first completed primitive
action and then continues on fixed `control_freq` ticks, both while a chunk is
executing and while the service waits for the next action RPC. The files remain
on the robot machine at:

```text
<raw_video_output_dir>/<robot_id>_episode_<episode_id>/raw_video.mp4
<raw_video_output_dir>/<robot_id>_episode_<episode_id>/raw_video.json
```

`raw_video.mp4` must be H.264 encoded with a broadly compatible 4:2:0 pixel
format. `raw_video.json` describes the episode and encoded stream, including the
robot and episode identifiers, instruction, camera, configured FPS, frame
count, sample timing, and error state. Episode directories must not overwrite
data from an earlier
service process; when the requested ID already exists, the service selects the
next free ID and returns that selected ID from `reset`. A zero-action episode
has no samples and is marked non-playable. For ordinary labelled or
non-operator boundaries, the recorder must finalize the current MP4 on
`finalize_episode`, before starting the next episode, when recording
configuration changes, and when the service closes normally. Robot-side
truncation and operator termination freeze the boundary and are returned to
VLARLKit, which must then send `finalize_episode`.

The unlabeled operator-controlled max-step case instead freezes its boundary,
collects `1`/`2`, homes, settles the recording, and returns the label
synchronously. An incomplete Oopsie export is aborted and excluded without
suppressing that label or blocking the next reset. A
repeated EnvServer-cleanup finalize cannot replace its original reason, accept
a second label, or home twice. The following `reset` only waits for the separate
scene-confirmation Enter before starting the next episode. An uncatchable
process kill, host failure, or network loss cannot guarantee final publication.

Recorder setup failures reject `reset`, before the policy can execute an
action. After the first primitive action completes, an independent sampler uses
the latest camera snapshot on every fixed-cadence tick. Action completion only
publishes the latest completed absolute execution target for zero-order hold;
it does not force a sample. The robot control path must never wait for camera
acquisition, video encoding, or HDF5 I/O. Samples use a bounded asynchronous
queue; overflow is counted in `recording_dropped_samples`, and an Oopsie export
with any dropped samples is aborted rather than published as complete. A
sampler deadline miss that still produces a sample is timing jitter rather than
sample loss; it is reported through `sampling_deadline_miss_count` and
`max_sampling_lateness_sec` and does not abort publication. A
recording failure after a physical action has already completed must not turn
that action into a failed RPC that a caller could retry.

This stream is independent of Optional VLM Reward Video Recording: the VLM
stream remains sampled at its configured rate (normally 2 FPS) and consists of
JPEG frames plus `manifest.json`. Raw video frames and the MP4 payload must not
be added to ZMQ request or response messages.

### Optional Oopsie v1 Rollout Export

The service may export synchronized two-camera, robot-state, and executed-action
rollouts in Oopsie v1 format. The command-line and runtime configuration names
are:

```python
{
    "oopsie_recording": bool,          # --oopsie-recording; default False
    "oopsie_output_dir": str,          # --oopsie-output-dir; logs/oopsie_rollouts
    "oopsie_operator_name": str,       # --oopsie-operator-name or OOPSIE_OPERATOR_NAME
    "oopsie_lab_id": str,              # --oopsie-lab-id or OOPSIE_LAB_ID
    "oopsie_policy_name": str,         # --oopsie-policy-name; openpi_pi05_dsrl
}
```

When enabled, the lab id must be a registered non-placeholder id and the
operator and policy names must be nonempty. One completed episode publishes:

```text
<oopsie_output_dir>/<episode_id>.h5
<oopsie_output_dir>/<episode_id>_main_image.mp4
<oopsie_output_dir>/<episode_id>_wrist_image.mp4
```

The HDF5 file must have root attribute `schema="oopsiedata_format_v1"` and root
attributes for `language_instruction`, `episode_id`, `lab_id`,
`operator_name`, `timestamp`, and a JSON `robot_profile`. The profile identifies
at least the policy, robot, gripper, controller, control frequency, joint names,
and camera names. Its `orientation_representation` and
`robot_state_orientation_representation` fields must both be `quat`. The
required datasets are:

```text
observations/video_paths/main_image                 scalar relative basename
observations/video_paths/wrist_image                scalar relative basename
observations/robot_states/cartesian_position        float64, [N, 7]
observations/robot_states/gripper_position           float64, [N, 1]
observations/robot_states/joint_position             float64, [N, 6]
actions/cartesian_position                           float64, [N, 7]
actions/gripper_position                             float64, [N, 1]
```

The standard but undeclared action modalities `joint_position`,
`joint_velocity`, `gripper_binary`, `gripper_velocity`, `base_position`,
`base_velocity`, and `cartesian_velocity` must also exist under `actions` as
HDF5 empty `float64` datasets.

Cartesian entries are `x, y, z, qx, qy, qz, qw` (scalar-last quaternion). The
service converts its `xyzrpy` state and target values when exporting. The action
is the absolute, unnormalized controller target after motion smoothing, not the
incoming policy delta. The gripper entry is the absolute unsmoothed gripper
target. Unexecuted chunk tail actions must never appear in the export.
Oopsie recording is currently valid only for pose control. Enabling it while
`control_mode` is `absolute_joint` must be rejected before an episode begins.

The camera capture path must provide both RGB images continuously at 30 Hz from
the same single-reader streams used for policy observations. The first completed
primitive action starts an independent fixed-30-Hz sampling timeline. Sampling
continues during chunk execution and during RPC or inference gaps. Each tick
acquires the current camera snapshots and robot state and records the most
recently completed absolute execution target with zero-order hold. Completing
an action only updates that held target and never waits for camera acquisition,
H.264 encoding, or HDF5 I/O. Both H.264 videos and every nonempty state/action
dataset must contain the same `N` samples. The configured encoder FPS must equal
the sampler's target rate.

The exporter normally finalizes on the explicit idempotent `finalize_episode`
RPC, on the next reset, when recording configuration changes, and during
graceful service shutdown. Robot-side truncation and operator termination must
freeze their boundary and cause VLARLKit to send `finalize_episode`. An
unlabeled operator-controlled max-step request obtains `1` or `2`, homes, and
publishes before that finalize RPC returns; configuration changes remain
rejected until the following reset clears the frozen boundary.

If a human success/failure value is known, finalization first commits every
fixed-cadence tick strictly before the captured episode-end boundary, then
writes an episode annotation with
`schema="oopsie_failure_taxonomy_v2"`,
`taxonomy_schema="oopsiedata_taxonomy_schema_v2"`, and canonical taxonomy JSON
key `failure_category`. Oopsie upload validation requires an annotation: if the
result is unknown, the exporter must abort and remove the partial Oopsie output
rather than guess a label or publish an upload-invalid HDF5 file. The separate
raw review MP4 may still be finalized.

Operator episode control must not be enabled unless Oopsie recording is also
enabled. Enter during an episode (early success), max-step `1` (success), and
max-step `2` (failure) must all atomically publish the same independent label
sidecar before the input is accepted:

```text
<oopsie_output_dir>_operator_labels/<robot_id>_episode_<episode_id>.label.json
```

The recovery directory must be a sibling of, not inside, the uploadable Oopsie
session directory. The sidecar must identify the episode, human success value, exact input kind,
end/finalize reason, instruction, and label timestamp. Finalization must put the
same value in `episode_annotations/<operator>/success` with `source="human"`.
A label-sidecar write failure must leave the in-memory label unset. An incomplete
Oopsie publish must be aborted and reported, while the durable label is returned
to the caller and a safely settled recorder permits the next reset to continue.
If sampler or writer shutdown has not safely settled, finalization must remain a
hard error and must not permit another episode to start.

HDF5 and both MP4 streams must first be written in a tokenized `.partial`
directory. Only after HDF5 and both `libx264`/`yuv420p` encoders close
successfully may the completed video names be published, followed by the HDF5
file as the episode completion marker. Repeated finalization must return the
original result without re-encoding. A failure must publish no completed HDF5
episode, roll back any video name already published by that finalization
attempt, and remove partial output.

### Shared Camera Capture Requirement

Exactly one owner may call `read`, `grab`, reconnect, or `release` on each
physical OpenCV `VideoCapture`. That owner continuously publishes immutable
frames with monotonically increasing source sequence numbers and monotonic
receive timestamps. Policy observations, raw video, VLM sampling, and Oopsie
export consume those published frames and must never create a second reader for
the same device.

Reset flushing is a logical sequence barrier: after operator confirmation the
service waits for the configured number of newly published valid frames, rather
than calling `grab` from the request thread. Camera reconnect increments a
generation counter and actions remain fail-closed until a fresh frame from the
new generation has appeared in an observation. On close, synchronized sampling
stops and its writer queue drains before capture workers are stopped and joined;
each worker releases only its own capture.

## Observation Schema

Every `reset`, `observe`, `step`, and `chunk_step` result must include:

```python
observation = {
    "main_image": np.ndarray,             # [H, W, 3], uint8
    "wrist_image": np.ndarray,            # [H, W, 3], uint8
    "state": np.ndarray | list[float],    # single-arm robot state vector
    "instruction": str,                   # natural-language task instruction
}
```

Required fields:

- `main_image`: primary RGB observation.
- `wrist_image`: the single wrist RGB observation for the current
  `pi05_arx_tube` policy.
- `state`: proprioception/state consumed by the policy or action transforms.
- `instruction`: task language. VLARLKit maps this to
  `obs["task_descriptions"]`.

VLAC ARX single-arm currently supports exactly one wrist camera. If the service
returns `wrist_images`, it must be a single image or a length-1 list/array.
Multiple wrist cameras are rejected by the VLARLKit adapter.

For the current `pi05_arx_tube` setup, `state` must be 7D:

```text
ee_x, ee_y, ee_z, ee_roll, ee_pitch, ee_yaw, gripper_pos
```

`instruction` is required. If the robot stack currently uses the key `instruct`,
rename it to `instruction` before returning the observation.

The reference robot service also exposes an HTTP control API on port `7001`:

- `GET /health`: service health and robot id.
- `GET /instruction`: current task instruction.
- `PUT /instruction` or `POST /instruction`: update the instruction using either
  `{"instruction": "..."}` JSON or a plain-text request body.

The updated instruction is used by all subsequent observation-bearing RPC
responses. This HTTP port is independent of the ZMQ robot-control port.

Compatibility aliases accepted by VLARLKit:

- `full_image` may be used instead of `main_image`.
- `wrist_images` with exactly one image, `left_wrist_image`, or `rgb.wrist` may
  be used instead of `wrist_image`.
- `rgb.front` may be used instead of `main_image`.

VLARLKit normalizes multiple robot observations to:

```python
{
    "main_images": np.ndarray,         # [B, H, W, 3], uint8
    "wrist_images": np.ndarray,        # [B, H, W, 3], uint8
    "extra_view_images": None,
    "states": np.ndarray,              # [B, state_dim], float32
    "task_descriptions": list[str],    # len == B
}
```

For stable batching, all robots in one VLARLKit env should return the same image
sizes and same state dimension.

## Action Requirements

- VLARLKit rollout sends `chunk_step(action_chunk)` where `action_chunk` is a
  two-dimensional float array `[chunk_size, action_dim]`.
- `step(action)` may still be implemented for single-action smoke tests.
- For the current `pi05_arx_tube` setup, the service action is 7D:

```text
delta_x, delta_y, delta_z,
delta_roll, delta_pitch, delta_yaw,
gripper_abs.pos
```

- The service must interpret the 7D action in the same units and frame used by
  the dataset/policy. VLARLKit does not convert units or coordinate frames after
  model inference.
- RLT residual training does not change this wire format: VLARLKit sends a 7D
  primitive action, and the robot service does not perform action-dimension
  conversion internally.
- The service must validate workspace limits and reject unsafe commands before
  sending anything to hardware.
- If an action is rejected for safety, return `ok=False` with an explanatory
  error message.


## DSRL tube configuration

The supplied tube preset executes 16 actions per chunk, with 7 robot action
dimensions and a maximum of 512 primitive steps per episode. The OpenPI base
predicts 20 actions; DSRL executes the first 16. See
[the model configuration](../../server/examples/configs/models/pi05_arx_tube_color_hil_pastmix_for_dsrl.yaml).
