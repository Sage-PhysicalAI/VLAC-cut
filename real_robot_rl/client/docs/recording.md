# Recording and Oopsie export

## Raw Rollout Video Recording

The training-side runtime `configure` request can enable a review-quality raw
video for each episode:

```python
{
    "raw_video_recording": False,
    "raw_video_fps": 30.0,
    "raw_video_output_dir": "logs/raw_rollout_videos",
    "raw_video_camera": "main_image",  # or "wrist_image"
}
```

The equivalent robot-service flags are
`--raw-video-recording`, `--raw-video-fps`, `--raw-video-output-dir`, and
`--raw-video-camera`. `raw_video_fps` must be positive and equal to
`control_freq`; the standard deployment sets both to `30`. Enforcing one shared
timeline prevents the encoder FPS from disagreeing with the sampler's target
rate.

The selected camera's capture worker is the only code that reads its OpenCV
device. It publishes a latest-frame snapshot shared by policy observations and
the rollout sampler, so enabling recording does not introduce a competing
camera reader. The first completed primitive action starts an independent
fixed-cadence sampler at `control_freq`. It keeps sampling while a chunk is
executing and while the service is idle between RPCs. Each tick uses the most
recent completed absolute execution target with zero-order hold; completing an
action only updates that target and does not itself force a sample. The robot
control path never waits for camera acquisition, video encoding, or HDF5 I/O.
Reset and policy-startup waiting before the first completed action are excluded.
The recorder writes H.264 with `libx264`, `yuv420p`, and MP4 `faststart`. A
rollout is stored locally as:

```text
<raw_video_output_dir>/<robot_id>_episode_<episode_id>/raw_video.mp4
<raw_video_output_dir>/<robot_id>_episode_<episode_id>/raw_video.json
```

The recorder normally finalizes the current MP4 synchronously when VLARLKit
sends the idempotent `finalize_episode` RPC. With operator episode control,
an unlabeled `max_episode_steps` request freezes the boundary, waits for the
mandatory label, homes the robot, and settles the recording before returning.
An incomplete Oopsie export remains unpublished but does not suppress the
persisted human label or block the next episode. The following `reset` therefore
only performs the separate scene-confirmation prompt and starts the next
episode. Repeated finalize calls do not move the boundary, replace its original
reason, accept a second label, or home twice.

The matching training-side integration sends `finalize_episode` as soon as a
rollout boundary is reached, and may send it again when EnvServer closes after
normal training completion, an error, or Ctrl-C. Repetition is harmless.
Robot-side truncation, the next `reset`, disabling recording through
`configure`, and graceful robot-service shutdown remain fallback finalization
paths when no operator label is pending. An uncatchable process kill, machine
loss, or network failure can still prevent final publication.

The first finalization request captures a monotonic episode-end boundary. The
sampler commits every fixed-cadence tick strictly before that boundary before
the writers close (with tick zero retained for a nonempty episode), and never
synthesizes samples at or after it. On the pending max-step path, the sampler is
guaranteed stopped before home begins, so reset motion cannot leak into the old
episode even though writer closing is deferred until after the label.

Episode directories are created exclusively. If a service restart would reuse
an existing ID, the recorder advances to the next free ID and returns that ID
from `reset`, preserving all earlier videos. `raw_video.json` includes sample
timestamps, effective FPS, error state, and a `playable` flag. While recording,
the growing timestamp list is checkpointed periodically instead of being
rewritten on every frame. The background sampler uses a bounded queue; overflow
is returned as
`recording_dropped_samples` by `finalize_episode` instead of being hidden. A
late sampler deadline that still produces a sample is reported separately as
`sampling_deadline_miss_count` and `max_sampling_lateness_sec`; it is timing
jitter, not a dropped sample, and does not abort publication. A
zero-action episode has no samples and is non-playable. A setup failure detected
during `reset` rejects the reset before any rollout action. A failure while
the independent recording worker is sampling or writing is reported without
invalidating an already executed action transition, so that action cannot be
accidentally retried.

Raw rollout video is independent of the 2 FPS JPEG/manifest stream used for VLM
reward inference. It is intended for local human review, and neither its frames
nor its MP4 payload are included in ZMQ responses.

## Oopsie v1 Rollout Export

Oopsie export is disabled by default. The robot-service CLI exposes:

```text
--oopsie-recording
--oopsie-output-dir PATH          # default: logs/oopsie_rollouts
--oopsie-operator-name NAME       # or OOPSIE_OPERATOR_NAME
--oopsie-lab-id ID                # or OOPSIE_LAB_ID
--oopsie-policy-name NAME         # default: openpi_pi05_dsrl
```

When recording is enabled, a registered lab id and nonempty operator and policy
names are required. Oopsie export currently requires `--control-mode pose`; the
service rejects enabling it for absolute-joint control because those targets do
not have Cartesian `xyzrpy` semantics.

The same settings can be supplied by VLARLKit through the runtime `configure`
keys `oopsie_recording`, `oopsie_output_dir`, `oopsie_operator_name`,
`oopsie_lab_id`, and `oopsie_policy_name`.

Each completed episode publishes one Oopsie v1 HDF5 file and two sibling H.264
videos:

```text
<oopsie_output_dir>/<episode_id>.h5
<oopsie_output_dir>/<episode_id>_main_image.mp4
<oopsie_output_dir>/<episode_id>_wrist_image.mp4
```

The HDF5 root has `schema="oopsiedata_format_v1"` plus the episode id,
instruction, timestamp, lab/operator provenance, and a JSON robot profile. It
stores relative video basenames under `observations/video_paths`, synchronized
robot state under `observations/robot_states`, and executed actions under
`actions`. Both orientation fields in the robot profile are `quat`:

```text
observations/video_paths/main_image
observations/video_paths/wrist_image
observations/robot_states/cartesian_position   # [N, 7], xyz + quaternion xyzw
observations/robot_states/gripper_position     # [N, 1]
observations/robot_states/joint_position       # [N, J]
actions/cartesian_position                     # [N, 7], xyz + quaternion xyzw
actions/gripper_position                       # [N, 1]
```

The seven undeclared standard action modalities (`joint_position`,
`joint_velocity`, `gripper_binary`, `gripper_velocity`, `base_position`,
`base_velocity`, and `cartesian_velocity`) remain present as HDF5 empty
`float64` datasets for Oopsie schema compatibility.

The recorded action is the controller's absolute, unnormalized execution target
after EMA smoothing; it is not the policy's pose delta. The gripper target is
already absolute and is not smoothed. Euler `xyzrpy` state and target poses are
converted to scalar-last `xyzw` quaternions in the export.

The first completed primitive action starts an independent 30 Hz sampler. It
continues on fixed ticks during chunk execution and during RPC or inference
gaps. At each tick it acquires the current camera snapshots and robot state and
stores the most recently completed absolute action target with zero-order hold.
An action completion only publishes a new held target; the robot control path
does not wait for camera acquisition, H.264 encoding, or HDF5 writes. Both
camera videos and every nonempty state/action dataset therefore have the same
`N` fixed-cadence samples. Tail actions that were not physically executed never
become the held target and are never exported.

`finalize_episode` normally finalizes both raw video and Oopsie output.
VLARLKit should send it for max steps, operator termination, normal completion,
errors, and Ctrl-C. With operator control and no existing label, the max-step
call freezes out all remaining sampler work, repeatedly prompts for exactly
`1` (success) or `2` (failure), homes the robot, publishes the labelled episode,
and returns that label to VLARLKit. The next reset uses a separate Enter prompt
to admit the next episode and does not home twice.

An operator may still press Enter during an executing episode to mark an early
success; Enter, max-step `1`, and max-step `2` all first atomically publish the
same local label record:

```text
<oopsie_output_dir>_operator_labels/<robot_id>_episode_<episode_id>.label.json
```

For the default output this is `logs/oopsie_rollouts_operator_labels/`. The
sidecar stays outside the uploadable Oopsie session directory. It records the episode id, instruction, human success value, input
kind, end reason, and label time. The same value is then stored in the matching
HDF5 `episode_annotations/<operator>/success` attribute with `source="human"`.
If the sidecar cannot be written, the input is not accepted. If the labelled
Oopsie HDF5/videos cannot be published completely after the recorder settles,
the export is aborted and excluded, the exact error is logged, and the durable
label is still returned so the next reset can continue. A sampler or writer
that cannot stop safely still blocks the next episode.
Oopsie upload always requires an explicit success/failure annotation. If another
boundary reaches finalization without a label, its temporary Oopsie files are discarded
instead of publishing an upload-invalid `.h5`; the independent raw review MP4
may still be finalized.

To inspect the persisted labels as a rolling success-rate dashboard, start the
read-only local page from the repository root:

```bash
bash scripts/run_human_success_dashboard.sh
```

Then open `http://127.0.0.1:7002`. The page refreshes every five seconds and
defaults to a complete rolling window of 10 labels, so the first rate is shown
only after 10 labels are available. By default, an episode-id reset or a
30-minute idle gap starts a new experiment; forward ID gaps remain in the same
experiment because recording may skip IDs to avoid existing artifacts.

To compare known runs without relying on automatic session detection, pass an
explicit name and comma-separated ID/range expression for each run:

```bash
bash scripts/run_human_success_dashboard.sh \
  --experiment "baseline" "1-100" \
  --experiment "candidate" "201-250,300-349"
```

Each curve then uses its own training order starting at 1. Run the script with
`--help` for all options. The same page also runs the official
`oopsie-data validate` check
against `logs/oopsie_rollouts`, reports success/failure statistics for only the
validated HDF5 episodes, lists labels excluded because their HDF5 is absent,
and checks whether local upload credentials are configured. This inspection is
read-only; it never uploads data.

Before closing its writers, finalization commits all sampler ticks strictly
before the captured episode-end boundary (retaining tick zero for a nonempty
episode), without adding a tick at or after it.
Finalization is idempotent. The exporter writes into a tokenized `.partial`
directory and only publishes the two videos after both H.264 encoders and HDF5
close successfully; it publishes the HDF5 completion marker last. An encoder
or mid-publish rename failure rolls back published names and removes partial
output. The known human success/failure label is written as an Oopsie annotation
with
`schema="oopsie_failure_taxonomy_v2"`,
`taxonomy_schema="oopsiedata_taxonomy_schema_v2"`, and canonical taxonomy key
`failure_category`.

PPO and RLT-residual training both use the same service protocol. The policy
sends 7D primitive actions packed into chunks; the service forwards those 7D
commands to the controller without any robot-side dimension conversion.

The default instruction is:

```text
Move the test tube from the transparent rack to the yellow wooden rack
```
