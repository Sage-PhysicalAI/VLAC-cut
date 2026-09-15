"""Service regressions using dry-run robots and mocked ARX/camera backends."""

import unittest
import io
import json
import os
import pty
import termios
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from episode_artifacts import operator_label_output_dir
from vlac_arx_singlearm_robot_service import (
    ActionAdapter,
    ActionConfig,
    DryRunRobotController,
    EpisodeRawVideoRecorder,
    InstructionHttpServer,
    MotionSmoother,
    OopsieRecordingConfig,
    ObservationAdapter,
    ObservationConfig,
    PortableARXRobotController,
    RawVideoConfig,
    ResetUserConfirmationConfig,
    RTCConfig,
    VideoRewardConfig,
    VLACARXSingleArmService,
    _discard_pending_stdin_input,
    _read_stdin_line_with_timeout,
)


class CountingTaskStatus:
    def __init__(self, *, reward_after: int | None = None, truncated_after: int | None = None):
        self.reward_after = reward_after
        self.truncated_after = truncated_after

    def evaluate(self, observation, info):
        _ = observation
        episode_len = int(info["episode_len"])
        return {
            "reward": float(self.reward_after is not None and episode_len >= self.reward_after),
            "truncated": bool(self.truncated_after is not None and episode_len >= self.truncated_after),
            "info": {"task_step": episode_len},
        }


class FakeStdin:
    def __init__(self, *, is_tty: bool, fd: int | None = None):
        self._is_tty = is_tty
        self._fd = fd
        self.encoding = "utf-8"

    def isatty(self):
        return self._is_tty

    def fileno(self):
        if self._fd is None:
            raise OSError("no file descriptor")
        return self._fd


class BufferedFrameRobot(DryRunRobotController):
    def __init__(self):
        super().__init__(image_shape=(16, 12), instruction="move the tube")
        self.flush_count = 0

    def flush_camera_buffers(self):
        self.flush_count += 1

    def get_observation(self):
        observation = dict(super().get_observation())
        value = 200 if self.flush_count else 10
        observation["front"] = np.full((16, 12, 3), value, dtype=np.uint8)
        return observation


class ReconnectDuringObservationRobot(DryRunRobotController):
    def __init__(self):
        super().__init__(image_shape=(16, 12), instruction="move the tube")
        self.reconnect_generation = 0
        self.observation_calls = 0

    def ensure_cameras_ready_for_action(self):
        return None

    def camera_reconnect_state(self):
        return {"wrist": self.reconnect_generation}

    def get_observation(self):
        self.observation_calls += 1
        if self.observation_calls == 1:
            self.reconnect_generation += 1
        return super().get_observation()


class FakeVideoCapture:
    def __init__(self, *, opened=True, read_results=None, grab_results=None):
        self.opened = opened
        self.read_results = list(read_results or [])
        self.grab_results = list(grab_results or [])
        self.set_calls = []
        self.read_calls = 0
        self.grab_calls = 0
        self.release_calls = 0
        self.released = False

    def set(self, prop, value):
        self.set_calls.append((prop, value))
        return True

    def isOpened(self):
        return self.opened

    def read(self):
        self.read_calls += 1
        if self.read_results:
            result = self.read_results.pop(0)
            if isinstance(result, BaseException):
                raise result
            return result
        return True, np.zeros((4, 6, 3), dtype=np.uint8)

    def grab(self):
        self.grab_calls += 1
        if self.grab_results:
            result = self.grab_results.pop(0)
            if isinstance(result, BaseException):
                raise result
            return result
        return True

    def release(self):
        self.release_calls += 1
        self.released = True


class FakeVideoWriter:
    def __init__(self, path, fourcc, fps, frame_size, *args, opened=True):
        _ = args
        self.path = os.fspath(path)
        self.fourcc = fourcc
        self.fps = float(fps)
        self.frame_size = tuple(frame_size)
        self.opened = bool(opened)
        self.frames = []
        self.release_calls = 0
        self.released = False
        # OpenCV creates the output file when VideoWriter is opened. Mirroring
        # that behaviour lets tests also verify the documented on-disk layout.
        with open(self.path, "wb") as stream:
            stream.write(b"fake-mp4")

    def isOpened(self):
        return self.opened

    def write(self, frame):
        if self.released:
            raise RuntimeError("cannot write to a released VideoWriter")
        self.frames.append(np.asarray(frame).copy())

    def release(self):
        self.release_calls += 1
        self.released = True


class FakeVideoWriterBackend:
    COLOR_RGB2BGR = 1

    def __init__(self, *, writer_opened=True):
        self.writer_opened = bool(writer_opened)
        self.writers = []
        self.fourcc_calls = []

    def VideoWriter_fourcc(self, *chars):
        self.fourcc_calls.append(tuple(chars))
        return sum(ord(char) << (8 * index) for index, char in enumerate(chars))

    def VideoWriter(self, path, fourcc, fps, frame_size, *args):
        writer = FakeVideoWriter(
            path,
            fourcc,
            fps,
            frame_size,
            *args,
            opened=self.writer_opened,
        )
        self.writers.append(writer)
        return writer

    @staticmethod
    def cvtColor(frame, _):
        return np.asarray(frame)[..., ::-1].copy()


class FakePortableArm:
    def get_ee_pose_xyzrpy(self):
        return [0.0] * 6

    def get_joint_positions(self):
        return [0.0] * 7


class ColorFrameRobot(DryRunRobotController):
    def __init__(self):
        super().__init__(image_shape=(16, 12), instruction="move the tube")

    def get_observation(self):
        observation = dict(super().get_observation())
        main_image = np.empty((16, 12, 3), dtype=np.uint8)
        main_image[...] = [10, 20, 30]
        wrist_image = np.empty((16, 12, 3), dtype=np.uint8)
        wrist_image[...] = [40, 50, 60]
        observation["front"] = main_image
        observation["wrist"] = wrist_image
        return observation


class CameraSequenceSpyRobot(DryRunRobotController):
    """Expose accidental recording barriers without requiring camera workers."""

    def __init__(self):
        super().__init__(image_shape=(16, 12), instruction="move the tube")
        self.camera_sequence_state_calls = 0
        self.rollout_snapshot_calls = 0

    def camera_sequence_state(self):
        self.camera_sequence_state_calls += 1
        return {"front": self.camera_sequence_state_calls}

    def get_rollout_snapshot(self, *, after_camera_sequences=None):
        self.rollout_snapshot_calls += 1
        return super().get_rollout_snapshot(
            after_camera_sequences=after_camera_sequences,
        )


class TimedActionRobot(DryRunRobotController):
    """Complete each primitive after 2 real 30 Hz ticks."""

    def __init__(self):
        super().__init__(
            image_shape=(16, 12),
            instruction="move the tube",
            control_freq=30,
            chunk_action_mode="delta_step",
        )
        self.executed_action_count = 0

    def execute_action(self, action_7d, *, control_mode):
        threading.Event().wait(2.0 / 30.0)
        self.executed_action_count += 1
        return super().execute_action(action_7d, control_mode=control_mode)


class InMemoryRawVideoRecorder:
    """Minimal raw-video sink used to count synchronized samples."""

    def __init__(self, config):
        self.config = config
        self.enabled = bool(config.enabled)
        self.active = False
        self.samples = []
        self.error = None

    def start(self, *, episode_id, instruction, control_freq):
        _ = instruction, control_freq
        self.active = self.enabled
        self.samples = []
        return int(episode_id)

    def prepare(self, observation):
        _ = observation

    def record(self, observation, *, sampled_monotonic=None, sampled_unix_sec=None):
        if self.active:
            self.samples.append(
                {
                    "observation": observation,
                    "sampled_monotonic": float(sampled_monotonic),
                    "sampled_unix_sec": float(sampled_unix_sec),
                }
            )

    def mark_incomplete(self, message):
        self.error = str(message)

    def try_mark_incomplete(self, message):
        self.mark_incomplete(message)

    def finalize(self, *, reason):
        was_active = self.active
        self.active = False
        return {
            "finalized": bool(was_active),
            "complete": self.error is None,
            "frame_count": len(self.samples),
            "finalize_reason": reason,
            "error": self.error,
        }


class InMemoryOopsieExporter:
    """Minimal Oopsie sink sharing the synchronized writer queue."""

    def __init__(self):
        self.active = False
        self.samples = []
        self.aborted_reason = None

    @property
    def sample_count(self):
        return len(self.samples)

    def start(self, **kwargs):
        _ = kwargs
        self.active = True
        self.samples = []

    def prepare(self, **kwargs):
        _ = kwargs

    def record_sample(self, **kwargs):
        if self.active:
            self.samples.append(kwargs)

    def finalize(self, **kwargs):
        self.active = False
        return {
            "complete": True,
            "sample_count": len(self.samples),
            **kwargs,
        }

    def abort(self, reason):
        self.active = False
        self.aborted_reason = str(reason)


class ServiceTests(unittest.TestCase):
    def make_enabled_oopsie_config(self):
        output_root = tempfile.TemporaryDirectory()
        self.addCleanup(output_root.cleanup)
        return OopsieRecordingConfig(
            enabled=True,
            output_dir=str(Path(output_root.name) / "oopsie"),
            lab_id="test-lab",
            operator_name="test-operator",
        )

    def make_service(
        self,
        *,
        task_status=None,
        video_reward_config=None,
        raw_video_config=None,
        oopsie_config=None,
        reset_user_confirmation_config=None,
        robot=None,
        operator_episode_control=False,
    ):
        return VLACARXSingleArmService(
            robot_id="test_robot",
            robot=robot or DryRunRobotController(
                image_shape=(16, 12), instruction="move the tube"
            ),
            observation_adapter=ObservationAdapter(
                ObservationConfig(main_camera="front", wrist_camera="wrist", expected_state_dim=7)
            ),
            action_adapter=ActionAdapter(ActionConfig()),
            task_status=task_status,
            instruction="move the tube",
            rtc_config=RTCConfig(),
            video_reward_config=video_reward_config,
            raw_video_config=raw_video_config,
            oopsie_config=oopsie_config,
            reset_user_confirmation_config=reset_user_confirmation_config,
            operator_episode_control=operator_episode_control,
        )

    def make_portable_controller(self, captures, *, camera_mapping=None, **kwargs):
        capture_queue = list(captures)
        opened_paths = []

        def open_capture(path):
            opened_paths.append(path)
            if not capture_queue:
                raise RuntimeError("No fake capture remains")
            return capture_queue.pop(0)

        fake_cv2 = SimpleNamespace(
            CAP_PROP_BUFFERSIZE=1,
            CAP_PROP_FRAME_WIDTH=2,
            CAP_PROP_FRAME_HEIGHT=3,
            CAP_PROP_FPS=4,
            CAP_PROP_FOURCC=5,
            COLOR_BGR2RGB=6,
            VideoWriter_fourcc=lambda *chars: sum(
                ord(char) << (8 * index) for index, char in enumerate(chars)
            ),
            VideoCapture=open_capture,
            cvtColor=lambda frame, _: frame[..., ::-1].copy(),
        )
        fake_bimanual = SimpleNamespace(SingleArm=lambda _: FakePortableArm())
        controller_options = {
            "camera_warmup_frames": 0,
            "camera_read_retries": 0,
            "camera_reconnect_delay_sec": 0,
        }
        controller_options.update(kwargs)
        with patch.dict(
            "sys.modules",
            {"cv2": fake_cv2, "bimanual": fake_bimanual},
        ):
            controller = PortableARXRobotController(
                camera_mapping=camera_mapping
                or {
                    "front": {
                        "index_or_path": "/dev/v4l/by-id/front",
                        "fourcc": "YUYV",
                        "width": 6,
                        "height": 4,
                        "fps": 30,
                    }
                },
                **controller_options,
            )
        return controller, fake_cv2, opened_paths

    def test_home_settle_rejects_invalid_feedback_shape(self):
        controller = PortableARXRobotController.__new__(PortableARXRobotController)
        controller.get_joint_positions = lambda: [0.0] * 6
        controller.get_joint_velocities = lambda: [0.0] * 7

        with self.assertRaisesRegex(RuntimeError, "feedback shapes"):
            controller._wait_for_home_settled()

    def test_home_settle_rejects_non_finite_feedback(self):
        controller = PortableARXRobotController.__new__(PortableARXRobotController)
        controller.get_joint_positions = lambda: [0.0] * 6 + [float("nan")]
        controller.get_joint_velocities = lambda: [0.0] * 7

        with self.assertRaisesRegex(RuntimeError, "Non-finite joint feedback"):
            controller._wait_for_home_settled()

    def test_home_settle_timeout_is_fail_closed_and_reports_joint(self):
        controller = PortableARXRobotController.__new__(PortableARXRobotController)
        controller.HOME_WAIT_TIMEOUT = 1.0
        controller.HOME_VELOCITY_TOLERANCE = 0.02
        controller.get_joint_positions = lambda: [0.0] * 7
        controller.get_joint_velocities = lambda: [0.0] * 4 + [0.03, 0.0, 0.0]

        with (
            patch(
                "arx_robot_controller.time.monotonic",
                side_effect=[0.0, 0.0, 0.0, 0.1, 0.1, 2.0],
            ),
            patch("arx_robot_controller.time.sleep"),
            self.assertRaisesRegex(TimeoutError, "joint_index=4"),
        ):
            controller._wait_for_home_settled()

    def test_home_settle_accepts_valid_stationary_feedback(self):
        controller = PortableARXRobotController.__new__(PortableARXRobotController)
        controller.HOME_STABLE_SECONDS = 0.0
        controller.get_joint_positions = lambda: [0.0] * 7
        controller.get_joint_velocities = lambda: [0.0] * 7

        with (
            patch(
                "arx_robot_controller.time.monotonic",
                side_effect=[0.0, 0.0, 0.0, 0.1, 0.1],
            ),
            patch("arx_robot_controller.time.sleep"),
        ):
            controller._wait_for_home_settled()

    def test_health(self):
        service = self.make_service()
        self.assertEqual(service.handle_request({"method": "health", "kwargs": {}}), {"status": "ok", "robot_id": "test_robot"})

    def test_default_runtime_config(self):
        service = self.make_service()

        self.assertEqual(
            service.configure(),
            {
                "smoothing_alpha": 0.2,
                "control_freq": 30,
                "interpolation_steps": 3,
                "chunk_action_mode": "delta_chunk",
                "rtc_inference_delay": 4,
                "rtc_execute_horizon": 6,
                "video_reward_recording": False,
                "video_reward_sample_hz": 2.0,
                "video_reward_output_dir": "logs/vlm_reward_episodes",
                "video_reward_camera": "main_image",
                "raw_video_recording": False,
                "raw_video_fps": 30.0,
                "raw_video_output_dir": "logs/raw_rollout_videos",
                "raw_video_camera": "main_image",
                "oopsie_recording": False,
                "oopsie_output_dir": "logs/oopsie_rollouts",
                "oopsie_lab_id": "",
                "oopsie_operator_name": "",
                "oopsie_policy_name": "openpi_pi05_dsrl",
                "reset_user_confirmation_required": False,
                "reset_user_confirmation_timeout_sec": 1200.0,
                "reset_user_confirmation_prompt": None,
                "operator_episode_control": False,
            },
        )

    def test_reset_observation_schema(self):
        service = self.make_service()
        result = service.handle_request({"method": "reset", "kwargs": {"seed": 0, "options": {}}})
        obs = result["observation"]
        self.assertEqual(obs["main_image"].shape, (16, 12, 3))
        self.assertEqual(obs["wrist_image"].shape, (16, 12, 3))
        self.assertNotIn("wrist_images", obs)
        self.assertEqual(obs["state"].shape, (7,))
        self.assertEqual(obs["instruction"], "move the tube")
        self.assertEqual(result["info"]["episode_id"], 1)

    def test_reset_flushes_camera_before_initial_observation(self):
        robot = BufferedFrameRobot()
        service = self.make_service(robot=robot)

        result = service.reset(seed=0, options={})

        self.assertEqual(robot.flush_count, 1)
        self.assertTrue(np.all(result["observation"]["main_image"] == 200))

    def test_portable_controller_limits_and_flushes_camera_buffers(self):
        capture = FakeVideoCapture()
        fake_cv2 = SimpleNamespace(
            CAP_PROP_BUFFERSIZE=1,
            CAP_PROP_FRAME_WIDTH=2,
            CAP_PROP_FRAME_HEIGHT=3,
            CAP_PROP_FPS=4,
            VideoCapture=lambda _: capture,
        )
        fake_bimanual = SimpleNamespace(SingleArm=lambda _: object())
        with patch.dict(
            "sys.modules",
            {"cv2": fake_cv2, "bimanual": fake_bimanual},
        ):
            controller = PortableARXRobotController(
                camera_mapping={"front": {"index_or_path": 10}},
                camera_warmup_frames=0,
                camera_reset_flush_frames=3,
            )

        controller.flush_camera_buffers()
        controller.close()

        self.assertIn((fake_cv2.CAP_PROP_BUFFERSIZE, 1), capture.set_calls)
        # The capture worker is now the only VideoCapture consumer.  Reset
        # flushing waits for fresh published frames instead of racing it with
        # direct grab() calls.
        self.assertEqual(capture.grab_calls, 0)
        self.assertGreaterEqual(capture.read_calls, 4)
        self.assertTrue(capture.released)

    def test_portable_controller_reconnects_and_reapplies_camera_config(self):
        old_capture = FakeVideoCapture(read_results=[(False, None)])
        frame_bgr = np.zeros((4, 6, 3), dtype=np.uint8)
        frame_bgr[..., 0] = 10
        frame_bgr[..., 1] = 20
        frame_bgr[..., 2] = 30
        new_capture = FakeVideoCapture(read_results=[(True, frame_bgr)])
        controller, fake_cv2, opened_paths = self.make_portable_controller(
            [old_capture, new_capture],
            camera_reconnect_attempts=2,
        )

        with self.assertLogs("vlac_arx_singlearm_service", level="INFO"):
            observation = controller.get_observation()

        self.assertEqual(
            opened_paths,
            ["/dev/v4l/by-id/front", "/dev/v4l/by-id/front"],
        )
        self.assertEqual(old_capture.release_calls, 1)
        self.assertIs(controller.cameras["front"], new_capture)
        self.assertEqual(controller.camera_reconnect_state(), {"front": 1})
        # Continuous capture may already have advanced beyond the first frame
        # returned by the reopened fake device.
        self.assertEqual(observation["front"].shape, (4, 6, 3))
        self.assertEqual(observation["front"].dtype, np.uint8)
        fourcc_value = fake_cv2.VideoWriter_fourcc(*"YUYV")
        for capture in (old_capture, new_capture):
            self.assertIn((fake_cv2.CAP_PROP_FOURCC, fourcc_value), capture.set_calls)
            self.assertIn((fake_cv2.CAP_PROP_BUFFERSIZE, 1), capture.set_calls)
            self.assertIn((fake_cv2.CAP_PROP_FRAME_WIDTH, 6), capture.set_calls)
            self.assertIn((fake_cv2.CAP_PROP_FRAME_HEIGHT, 4), capture.set_calls)
            self.assertIn((fake_cv2.CAP_PROP_FPS, 30.0), capture.set_calls)

        controller.close()
        controller.close()
        self.assertEqual(old_capture.release_calls, 1)
        self.assertEqual(new_capture.release_calls, 1)
        opened_count = len(opened_paths)
        with self.assertRaisesRegex(RuntimeError, "controller is closed"):
            controller.get_observation()
        self.assertEqual(len(opened_paths), opened_count)

    def test_portable_controller_retries_reopen_until_camera_returns(self):
        old_capture = FakeVideoCapture(read_results=[(False, None)])
        unavailable_capture = FakeVideoCapture(opened=False)
        new_capture = FakeVideoCapture()
        controller, _, opened_paths = self.make_portable_controller(
            [old_capture, unavailable_capture, new_capture],
            camera_reconnect_attempts=2,
        )

        with self.assertLogs("vlac_arx_singlearm_service", level="INFO"):
            observation = controller.get_observation()

        self.assertEqual(len(opened_paths), 3)
        self.assertEqual(old_capture.release_calls, 1)
        self.assertEqual(unavailable_capture.release_calls, 1)
        self.assertIs(controller.cameras["front"], new_capture)
        self.assertEqual(observation["front"].shape, (4, 6, 3))
        controller.close()

    def test_portable_controller_reconnect_exhaustion_releases_candidates(self):
        old_capture = FakeVideoCapture(read_results=[(False, None)])
        unavailable_captures = [
            FakeVideoCapture(opened=False),
            FakeVideoCapture(
                read_results=[
                    (True, np.zeros((2, 2, 3), dtype=np.uint8)),
                ]
            ),
        ]
        controller, _, _ = self.make_portable_controller(
            [old_capture, *unavailable_captures],
            camera_reconnect_attempts=2,
        )

        with self.assertLogs("vlac_arx_singlearm_service", level="WARNING"):
            with self.assertRaisesRegex(
                RuntimeError,
                "Failed to reconnect camera 'front'.*after 2 attempts",
            ):
                controller.get_observation()

        self.assertNotIn("front", controller.cameras)
        self.assertEqual(old_capture.release_calls, 1)
        self.assertEqual(
            [capture.release_calls for capture in unavailable_captures],
            [1, 1],
        )
        controller.close()
        self.assertEqual(old_capture.release_calls, 1)

    def test_portable_controller_interrupt_releases_reconnect_candidate(self):
        old_capture = FakeVideoCapture(read_results=[(False, None)])
        interrupted_capture = FakeVideoCapture(
            read_results=[KeyboardInterrupt()]
        )
        controller, _, _ = self.make_portable_controller(
            [old_capture, interrupted_capture],
            camera_reconnect_attempts=1,
        )

        with self.assertLogs("vlac_arx_singlearm_service", level="WARNING"):
            with self.assertRaisesRegex(RuntimeError, "KeyboardInterrupt"):
                controller.get_observation()

        self.assertEqual(old_capture.release_calls, 1)
        self.assertEqual(interrupted_capture.release_calls, 1)
        controller.close()

    def test_portable_controller_tolerates_transient_read_failures(self):
        capture = FakeVideoCapture(
            read_results=[
                (False, None),
                (False, None),
                (True, np.zeros((4, 6, 3), dtype=np.uint8)),
            ]
        )
        controller, _, opened_paths = self.make_portable_controller(
            [capture],
            camera_read_retries=2,
        )

        observation = controller.get_observation()

        self.assertEqual(observation["front"].shape, (4, 6, 3))
        self.assertEqual(opened_paths, ["/dev/v4l/by-id/front"])
        self.assertEqual(controller.camera_reconnect_state(), {"front": 0})
        self.assertEqual(capture.release_calls, 0)
        controller.close()

    def test_portable_controller_blocks_action_until_fresh_observation(self):
        old_capture = FakeVideoCapture(read_results=[(False, None)])
        new_capture = FakeVideoCapture()
        controller, _, _ = self.make_portable_controller(
            [old_capture, new_capture],
            camera_reconnect_attempts=1,
        )

        with self.assertLogs("vlac_arx_singlearm_service", level="INFO"):
            with self.assertRaisesRegex(RuntimeError, "action was not executed"):
                controller.ensure_cameras_ready_for_action()
        with self.assertRaisesRegex(RuntimeError, "Fetch a fresh observation"):
            controller.ensure_cameras_ready_for_action()

        controller.get_observation()
        controller.ensure_cameras_ready_for_action()
        self.assertGreaterEqual(new_capture.read_calls, 1)
        controller.close()

    def test_instruction_http_api_updates_subsequent_observations(self):
        service = self.make_service()
        http_server = InstructionHttpServer(
            service,
            host="127.0.0.1",
            port=0,
        )
        http_server.start()
        host, port = http_server.address
        base_url = f"http://{host}:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        try:
            with opener.open(f"{base_url}/instruction") as response:
                self.assertEqual(
                    json.load(response),
                    {"instruction": "move the tube"},
                )

            request = urllib.request.Request(
                f"{base_url}/instruction",
                data=json.dumps({"instruction": "place the tube in the rack"}).encode(),
                headers={"Content-Type": "application/json"},
                method="PUT",
            )
            with opener.open(request) as response:
                self.assertEqual(
                    json.load(response),
                    {"instruction": "place the tube in the rack"},
                )

            self.assertEqual(
                service.observe()["observation"]["instruction"],
                "place the tube in the rack",
            )

            empty_request = urllib.request.Request(
                f"{base_url}/instruction",
                data=b" ",
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as error:
                opener.open(empty_request)
            self.assertEqual(error.exception.code, 400)
        finally:
            http_server.close()

    def test_step_accepts_clean_7d_robot_action(self):
        service = self.make_service()
        action = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0], dtype=np.float32)
        result = service.handle_request({"method": "step", "kwargs": {"action": action}})
        self.assertNotIn("success", result)
        self.assertNotIn("failure", result)
        self.assertEqual(result["reward"], 0.0)
        self.assertFalse(result["truncated"])
        self.assertEqual(result["info"]["episode_len"], 1)
        self.assertEqual(result["info"]["executed_action"], [0.10000000149011612, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0])
        self.assertEqual(result["info"]["execution"]["raw_action"], action.tolist())
        self.assertEqual(result["info"]["execution"]["action_7d"], result["info"]["executed_action"])
        self.assertEqual(result["info"]["execution"]["smoothing_alpha"], 0.2)
        self.assertEqual(result["info"]["execution"]["control_freq"], 30)
        self.assertEqual(result["info"]["execution"]["interpolation_steps"], 3)
        self.assertEqual(result["info"]["rtc"]["enabled"], False)
        self.assertEqual(result["info"]["rtc"]["mode"], "executor_metadata")
        self.assertEqual(result["info"]["rtc"]["inference_delay"], 4)
        self.assertEqual(result["info"]["rtc"]["execute_horizon"], 6)
        self.assertEqual(result["info"]["rtc"]["prefix_len"], 4)
        self.assertEqual(result["info"]["rtc"]["suffix_len"], 2)
        self.assertEqual(result["info"]["rtc"]["cycle_index"], 1)
        np.testing.assert_allclose(result["observation"]["state"], [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0])

    def test_rejects_nonfinite_action(self):
        service = self.make_service()
        action = np.array([np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            service.handle_request({"method": "step", "kwargs": {"action": action}})

    def test_rejects_8d_action_from_client(self):
        service = self.make_service()
        action = np.zeros(8, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Expected 7D action"):
            service.handle_request({"method": "step", "kwargs": {"action": action}})

    def test_configure_updates_runtime_config_and_subsequent_step(self):
        service = self.make_service()

        config = service.handle_request(
            {
                "method": "configure",
                "kwargs": {
                    "smoothing_alpha": 0.8,
                    "control_freq": 10,
                    "interpolation_steps": 3,
                    "chunk_action_mode": "delta_step",
                    "rtc_inference_delay": 5,
                    "rtc_execute_horizon": 6,
                    "video_reward_recording": True,
                    "video_reward_sample_hz": 2.0,
                    "video_reward_output_dir": "logs/vlm_reward_episodes",
                    "video_reward_camera": "main_image",
                    "raw_video_recording": True,
                    "raw_video_fps": 10.0,
                    "raw_video_output_dir": "logs/raw_rollout_videos_test",
                    "raw_video_camera": "wrist_image",
                },
            }
        )

        self.assertEqual(
            config,
            {
                "smoothing_alpha": 0.8,
                "control_freq": 10,
                "interpolation_steps": 3,
                "chunk_action_mode": "delta_step",
                "rtc_inference_delay": 5,
                "rtc_execute_horizon": 6,
                "video_reward_recording": True,
                "video_reward_sample_hz": 2.0,
                "video_reward_output_dir": "logs/vlm_reward_episodes",
                "video_reward_camera": "main_image",
                "raw_video_recording": True,
                "raw_video_fps": 10.0,
                "raw_video_output_dir": "logs/raw_rollout_videos_test",
                "raw_video_camera": "wrist_image",
                "oopsie_recording": False,
                "oopsie_output_dir": "logs/oopsie_rollouts",
                "oopsie_lab_id": "",
                "oopsie_operator_name": "",
                "oopsie_policy_name": "openpi_pi05_dsrl",
                "reset_user_confirmation_required": False,
                "reset_user_confirmation_timeout_sec": 1200.0,
                "reset_user_confirmation_prompt": None,
                "operator_episode_control": False,
            },
        )

        action = np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0], dtype=np.float32)
        result = service.step(action=action)

        self.assertEqual(result["info"]["executed_action"], [0.6000000238418579, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0])
        self.assertEqual(result["info"]["execution"]["smoothing_alpha"], 0.8)
        self.assertEqual(result["info"]["execution"]["control_freq"], 10)
        self.assertEqual(result["info"]["execution"]["interpolation_steps"], 3)
        self.assertEqual(result["info"]["rtc"]["inference_delay"], 5)
        self.assertEqual(result["info"]["rtc"]["execute_horizon"], 6)

    def test_configure_partial_update_preserves_other_fields(self):
        service = self.make_service()
        initial = service.configure()

        config = service.configure(smoothing_alpha=0.8)

        expected = dict(initial)
        expected["smoothing_alpha"] = 0.8
        self.assertEqual(config, expected)

    def test_configure_rejects_unknown_or_invalid_values(self):
        service = self.make_service()
        cases = [
            ({"unknown": 1}, "Unknown configure keys"),
            ({"smoothing_alpha": 0.0}, "smoothing_alpha"),
            ({"control_freq": 0}, "control_freq"),
            ({"interpolation_steps": 0}, "interpolation_steps"),
            ({"chunk_delta_accumulation": True}, "Unknown configure keys"),
            ({"chunk_action_mode": "bad"}, "chunk_action_mode"),
            ({"gripper_source": "last"}, "Unknown configure keys"),
            ({"max_abs_motion": 0.5}, "Unknown configure keys"),
            ({"rtc_inference_delay": -1}, "rtc_inference_delay"),
            ({"rtc_execute_horizon": 0}, "rtc_execute_horizon"),
            ({"rtc_inference_delay": 7}, "rtc_execute_horizon"),
            ({"rtc_execute_horizon": 2}, "rtc_execute_horizon"),
            ({"video_reward_sample_hz": 0.0}, "video_reward_sample_hz"),
            ({"video_reward_output_dir": ""}, "video_reward_output_dir"),
            ({"video_reward_camera": "side"}, "video_reward_camera"),
            ({"raw_video_fps": 0.0}, "raw_video_fps"),
            ({"raw_video_fps": float("nan")}, "raw_video_fps"),
            ({"raw_video_fps": float("inf")}, "raw_video_fps"),
            ({"raw_video_output_dir": ""}, "raw_video_output_dir"),
            ({"raw_video_camera": "side"}, "raw_video_camera"),
            (
                {"raw_video_recording": True, "raw_video_fps": 31.0},
                "raw_video_fps",
            ),
            (
                {"raw_video_recording": True, "raw_video_fps": 20.0},
                "raw_video_fps",
            ),
            ({"reset_user_confirmation_timeout_sec": -1.0}, "reset_user_confirmation_timeout_sec"),
            ({"reset_user_confirmation_timeout_sec": float("nan")}, "reset_user_confirmation_timeout_sec"),
        ]
        for kwargs, error in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, error):
                    service.configure(**kwargs)

    def test_configure_raw_video_validation_is_atomic(self):
        service = self.make_service()
        initial = service.configure()

        with self.assertRaisesRegex(ValueError, "raw_video_fps"):
            service.configure(
                smoothing_alpha=0.8,
                raw_video_recording=True,
                raw_video_fps=31.0,
            )

        self.assertEqual(service.configure(), initial)

        enabled = service.configure(
            raw_video_recording=True,
            raw_video_fps=30.0,
        )
        with self.assertRaisesRegex(ValueError, "raw_video_fps"):
            service.configure(control_freq=10)
        self.assertEqual(service.configure(), enabled)

    def test_operator_episode_control_requires_oopsie_recording(self):
        with self.assertRaisesRegex(ValueError, "Oopsie recording"):
            self.make_service(operator_episode_control=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            service = self.make_service(
                oopsie_config=OopsieRecordingConfig(
                    enabled=True,
                    output_dir=str(Path(tmpdir) / "oopsie"),
                    lab_id="test-lab",
                    operator_name="test-operator",
                ),
                operator_episode_control=True,
            )
            self.addCleanup(service.close)
            initial = service.configure()

            with self.assertRaisesRegex(ValueError, "Oopsie recording"):
                service.configure(
                    oopsie_recording=False,
                    smoothing_alpha=0.8,
                )

            self.assertEqual(service.configure(), initial)

    def test_early_and_max_step_labels_use_same_atomic_sidecar(self):
        cases = (
            ("enter", True, "operator_success_enter", "operator_success"),
            ("1", True, "operator_success_label", "max_episode_steps"),
            ("2", False, "operator_failure_label", "max_episode_steps"),
        )
        for label_value, success, end_reason, finalize_reason in cases:
            with self.subTest(label_value=label_value), tempfile.TemporaryDirectory() as tmpdir:
                service = self.make_service(
                    oopsie_config=OopsieRecordingConfig(
                        enabled=True,
                        output_dir=str(Path(tmpdir) / "oopsie"),
                        lab_id="test-lab",
                        operator_name="test-operator",
                    ),
                    operator_episode_control=True,
                )
                self.addCleanup(service.close)
                service.episode_id = 42

                label_path = service._set_operator_label(
                    success=success,
                    end_reason=end_reason,
                    label_value=label_value,
                    finalize_reason=finalize_reason,
                )

                payload = json.loads(Path(label_path).read_text(encoding="utf-8"))
                self.assertEqual(payload["schema"], "arx_operator_episode_label_v1")
                self.assertEqual(payload["episode_id"], 42)
                self.assertEqual(payload["robot_id"], "test_robot")
                self.assertEqual(payload["human_label"], int(success))
                self.assertIs(payload["human_success"], success)
                self.assertEqual(payload["episode_end_reason"], end_reason)
                self.assertEqual(payload["finalize_reason"], finalize_reason)
                self.assertEqual(payload["label_value"], label_value)
                self.assertEqual(payload["source"], "human")
                self.assertIsInstance(payload["labeled_at_unix_sec"], float)
                self.assertEqual(service._operator_label_path, str(Path(label_path).resolve()))
                self.assertEqual(list(Path(tmpdir).rglob(".*.tmp")), [])

    def test_operator_label_atomic_write_failure_does_not_accept_label(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            service = self.make_service(
                oopsie_config=OopsieRecordingConfig(
                    enabled=True,
                    output_dir=str(Path(tmpdir) / "oopsie"),
                    lab_id="test-lab",
                    operator_name="test-operator",
                ),
                operator_episode_control=True,
            )
            self.addCleanup(service.close)
            service.episode_id = 7

            with (
                patch(
                    "operator_episode_control.os.replace",
                    side_effect=OSError("simulated label publish failure"),
                ),
                self.assertRaisesRegex(RuntimeError, "persist operator label"),
            ):
                service._set_operator_label(
                    success=False,
                    end_reason="operator_failure_label",
                    label_value="2",
                    finalize_reason="max_episode_steps",
                )

            self.assertIsNone(service._operator_human_success)
            self.assertIsNone(service._operator_label_path)
            self.assertEqual(list(Path(tmpdir).rglob("*.label.json")), [])
            self.assertEqual(list(Path(tmpdir).rglob(".*.tmp")), [])

    def test_early_success_enter_persists_the_operator_label(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            service = self.make_service(
                oopsie_config=OopsieRecordingConfig(
                    enabled=True,
                    output_dir=str(Path(tmpdir) / "oopsie"),
                    lab_id="test-lab",
                    operator_name="test-operator",
                ),
                operator_episode_control=True,
            )
            service.episode_id = 13
            try:
                with (
                    patch(
                        "vlac_arx_singlearm_robot_service.sys.stdin",
                        FakeStdin(is_tty=True, fd=77),
                    ),
                    patch(
                        "vlac_arx_singlearm_robot_service.select.select",
                        return_value=([77], [], []),
                    ),
                    patch(
                        "vlac_arx_singlearm_robot_service.os.read",
                        return_value=b"\n",
                    ),
                    patch.object(
                        service.synchronized_recorder,
                        "pending_status",
                        return_value={"oopsie": {"sample_count": 30}},
                    ),
                ):
                    self.assertTrue(service._poll_for_early_success())

                payload = json.loads(
                    Path(service._operator_label_path).read_text(encoding="utf-8")
                )
                self.assertEqual(payload["label_value"], "enter")
                self.assertEqual(payload["human_label"], 1)
                self.assertEqual(payload["episode_end_reason"], "operator_success_enter")
            finally:
                service.close()

    def test_early_success_enter_before_one_second_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            service = self.make_service(
                oopsie_config=OopsieRecordingConfig(
                    enabled=True,
                    output_dir=str(Path(tmpdir) / "oopsie"),
                    lab_id="test-lab",
                    operator_name="test-operator",
                ),
                operator_episode_control=True,
            )
            self.addCleanup(service.close)
            service.episode_id = 14

            with (
                patch(
                    "vlac_arx_singlearm_robot_service.sys.stdin",
                    FakeStdin(is_tty=True, fd=77),
                ),
                patch(
                    "vlac_arx_singlearm_robot_service.select.select",
                    return_value=([77], [], []),
                ),
                patch(
                    "vlac_arx_singlearm_robot_service.os.read",
                    return_value=b"\n",
                ),
                patch.object(
                    service.synchronized_recorder,
                    "pending_status",
                    return_value={"oopsie": {"sample_count": 1}},
                ),
            ):
                self.assertFalse(service._poll_for_early_success())

            self.assertIsNone(service._operator_human_success)
            self.assertIsNone(service._operator_label_path)
            self.assertEqual(list(Path(tmpdir).rglob("*.label.json")), [])

    def test_max_step_one_and_two_persist_through_the_same_input_path(self):
        for label, expected_success in (("1", True), ("2", False)):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmpdir:
                service = self.make_service(
                    oopsie_config=OopsieRecordingConfig(
                        enabled=True,
                        output_dir=str(Path(tmpdir) / "oopsie"),
                        lab_id="test-lab",
                        operator_name="test-operator",
                    ),
                    operator_episode_control=True,
                )
                service.episode_id = 14
                try:
                    with (
                        patch(
                            "vlac_arx_singlearm_robot_service.sys.stdin",
                            FakeStdin(is_tty=True),
                        ),
                        patch(
                            "vlac_arx_singlearm_robot_service._discard_pending_stdin_input"
                        ),
                        patch(
                            "vlac_arx_singlearm_robot_service._read_stdin_line_with_timeout",
                            return_value=f"{label}\n",
                        ),
                    ):
                        service._wait_for_max_step_label()

                    payload = json.loads(
                        Path(service._operator_label_path).read_text(encoding="utf-8")
                    )
                    self.assertEqual(payload["label_value"], label)
                    self.assertIs(payload["human_success"], expected_success)
                    self.assertEqual(payload["human_label"], int(expected_success))
                finally:
                    service.close()

    def test_incomplete_oopsie_publish_returns_label_and_excludes_recording(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            service = self.make_service(
                oopsie_config=OopsieRecordingConfig(
                    enabled=True,
                    output_dir=str(Path(tmpdir) / "oopsie"),
                    lab_id="test-lab",
                    operator_name="test-operator",
                ),
                operator_episode_control=True,
            )
            service.episode_id = 15
            label_path = service._set_operator_label(
                success=True,
                end_reason="operator_success_enter",
                label_value="enter",
                finalize_reason="operator_success",
            )
            incomplete = {
                "raw_video": {"finalized": True, "complete": True},
                "oopsie": {"complete": False, "error": "simulated disk failure"},
                "oopsie_error": "simulated disk failure",
                "dropped_samples": 0,
            }
            try:
                with (
                    patch.object(
                        service.synchronized_recorder,
                        "finalize",
                        return_value=incomplete,
                    ),
                    self.assertLogs(
                        "vlac_arx_singlearm_service",
                        level="ERROR",
                    ) as logs,
                ):
                    result = service.finalize_episode(reason="operator_success")

                self.assertTrue(Path(label_path).is_file())
                self.assertTrue(service._operator_human_success)
                self.assertEqual(result["human_label"], 1)
                self.assertFalse(result["oopsie"]["complete"])
                self.assertEqual(result["status"], "finalized")
                self.assertIn("simulated disk failure", "\n".join(logs.output))
                self.assertIn("excluded", "\n".join(logs.output))
            finally:
                service._operator_human_success = None
                service._operator_label_path = None
                service.close()

    def test_incomplete_oopsie_publish_does_not_block_next_episode(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            service = self.make_service(
                oopsie_config=OopsieRecordingConfig(
                    enabled=True,
                    output_dir=str(Path(tmpdir) / "oopsie"),
                    lab_id="test-lab",
                    operator_name="test-operator",
                ),
                operator_episode_control=True,
            )
            service.episode_id = 16

            def persist_failure_label(pending):
                service._set_operator_label(
                    success=False,
                    end_reason="operator_failure_label",
                    label_value="2",
                    finalize_reason=pending.reason,
                    episode_id=pending.episode_id,
                    instruction=pending.instruction,
                )

            incomplete = {
                "raw_video": {"finalized": True, "complete": True},
                "oopsie": {"complete": False, "error": "simulated disk failure"},
                "oopsie_error": "simulated disk failure",
                "dropped_samples": 0,
                "sampling_deadline_miss_count": 3,
                "max_sampling_lateness_sec": 0.08,
            }
            try:
                with (
                    patch.object(service.synchronized_recorder, "request_stop"),
                    patch.object(
                        service.synchronized_recorder,
                        "wait_for_sampler_boundary",
                    ),
                    patch.object(
                        service,
                        "_wait_for_max_step_label",
                        side_effect=persist_failure_label,
                    ),
                    patch.object(
                        service.synchronized_recorder,
                        "finalize",
                        return_value=incomplete,
                    ),
                    self.assertLogs(
                        "vlac_arx_singlearm_service",
                        level="ERROR",
                    ),
                ):
                    finalize_result = service.finalize_episode(
                        reason="max_episode_steps"
                    )

                pending = service._pending_episode_finalize
                self.assertIsNotNone(pending)
                self.assertIs(pending.human_success, False)
                self.assertTrue(pending.home_completed)
                self.assertTrue(Path(service._operator_label_path).is_file())
                self.assertEqual(finalize_result["human_label"], 0)
                self.assertFalse(finalize_result["oopsie"]["complete"])
                self.assertEqual(finalize_result["status"], "pending_reset")
                self.assertEqual(
                    finalize_result["sampling_deadline_miss_count"],
                    3,
                )
                self.assertEqual(finalize_result["max_sampling_lateness_sec"], 0.08)

                with (
                    patch.object(
                        service.synchronized_recorder,
                        "wait_for_sampler_boundary",
                    ),
                    patch.object(
                        service,
                        "_wait_for_max_step_label",
                        side_effect=AssertionError("persisted label must be reused"),
                    ),
                    patch.object(
                        service.synchronized_recorder,
                        "finalize",
                        return_value=incomplete,
                    ),
                    patch.object(
                        service.synchronized_recorder,
                        "select_available_episode_id",
                        return_value=17,
                    ) as select_episode_id,
                    patch.object(
                        service.synchronized_recorder,
                        "start",
                        return_value=17,
                    ) as start_episode,
                    self.assertLogs(
                        "vlac_arx_singlearm_service",
                        level="ERROR",
                    ),
                ):
                    reset_result = service.reset(seed=0, options={})

                self.assertEqual(service.robot.reset_count, 1)
                self.assertIsNone(service._pending_episode_finalize)
                self.assertEqual(service.episode_id, 17)
                previous = reset_result["info"]["previous_episode_finalize"]
                self.assertEqual(previous["human_label"], 0)
                self.assertFalse(previous["oopsie"]["complete"])
                select_episode_id.assert_called_once_with(17)
                start_episode.assert_called_once()
            finally:
                service._pending_episode_finalize = None
                service.close()

    def test_pending_label_uses_frozen_episode_id_and_instruction(self):
        service = self.make_service(
            oopsie_config=self.make_enabled_oopsie_config(),
            operator_episode_control=True,
        )
        service.episode_id = 41
        service._episode_instruction = "old episode instruction"
        with patch.object(service.synchronized_recorder, "request_stop"):
            pending = service._freeze_episode_for_operator_label("max_episode_steps")
        service.episode_id = 99
        service.set_instruction("next episode instruction")

        try:
            with (
                patch(
                    "vlac_arx_singlearm_robot_service.sys.stdin",
                    FakeStdin(is_tty=True),
                ),
                patch(
                    "vlac_arx_singlearm_robot_service._discard_pending_stdin_input"
                ),
                patch(
                    "vlac_arx_singlearm_robot_service._read_stdin_line_with_timeout",
                    return_value="1\n",
                ),
            ):
                service._wait_for_max_step_label(pending)

            payload = json.loads(
                Path(pending.label_path).read_text(encoding="utf-8")
            )
            self.assertEqual(payload["episode_id"], 41)
            self.assertEqual(payload["instruction"], "old episode instruction")
            self.assertEqual(payload["human_label"], 1)
        finally:
            service._pending_episode_finalize = None
            service._operator_human_success = None
            service._operator_label_path = None
            service.close()

    def test_robot_side_truncation_freezes_until_human_label(self):
        service = self.make_service(
            task_status=CountingTaskStatus(truncated_after=1),
            oopsie_config=self.make_enabled_oopsie_config(),
            operator_episode_control=True,
        )
        service.episode_id = 23
        service._episode_instruction = "move the tube"
        try:
            with (
                patch.object(service.synchronized_recorder, "request_stop") as stop,
                patch.object(
                    service.synchronized_recorder,
                    "finalize",
                    side_effect=AssertionError("unlabeled truncation must not publish"),
                ),
            ):
                result = service.step(
                    action=np.array(
                        [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                        dtype=np.float32,
                    )
                )

            self.assertTrue(result["truncated"])
            self.assertTrue(result["info"]["pending_human_label"])
            self.assertEqual(service._pending_episode_finalize.episode_id, 23)
            self.assertEqual(service._pending_episode_finalize.reason, "robot_truncated")
            stop.assert_called_once_with()
        finally:
            service._pending_episode_finalize = None
            service._operator_episode_control = False
            service.close()

    def test_dropped_samples_are_reported_without_blocking_progress(self):
        service = self.make_service(
            oopsie_config=self.make_enabled_oopsie_config(),
            operator_episode_control=True,
        )
        try:
            with self.assertLogs(
                "vlac_arx_singlearm_service",
                level="ERROR",
            ) as logs:
                published = service._report_operator_oopsie_publication(
                    {
                        "oopsie": {"complete": True},
                        "oopsie_error": "fixed-rate sampler missed its deadline",
                        "dropped_samples": 1,
                    },
                    episode_id=5,
                )
            self.assertFalse(published)
            message = "\n".join(logs.output)
            self.assertIn("fixed-rate sampler missed its deadline", message)
            self.assertIn("dropped_samples=1", message)
            self.assertIn("excluded", message)
        finally:
            service.close()

    def test_configuration_change_is_blocked_after_persisted_label(self):
        service = self.make_service(
            oopsie_config=self.make_enabled_oopsie_config(),
            operator_episode_control=True,
        )
        service.episode_id = 24
        service._set_operator_label(
            success=True,
            end_reason="operator_success_enter",
            label_value="enter",
            finalize_reason="operator_success",
        )
        with service.synchronized_recorder._condition:
            service.synchronized_recorder._active = True
        try:
            current = service.configure()
            self.assertEqual(service.configure(**current), current)
            with self.assertRaisesRegex(RuntimeError, "persisted operator label"):
                service.configure(smoothing_alpha=0.8)
        finally:
            with service.synchronized_recorder._condition:
                service.synchronized_recorder._active = False
            service._operator_human_success = None
            service._operator_label_path = None
            service.close()

    def test_close_logs_incomplete_oopsie_for_a_persisted_label(self):
        service = self.make_service(
            oopsie_config=self.make_enabled_oopsie_config(),
            operator_episode_control=True,
        )
        service.episode_id = 25
        label_path = service._set_operator_label(
            success=False,
            end_reason="operator_failure_label",
            label_value="2",
            finalize_reason="service_close",
        )
        incomplete = {
            "raw_video": {"finalized": True, "complete": True},
            "oopsie": {"complete": False, "error": "simulated disk failure"},
            "oopsie_error": "simulated disk failure",
            "dropped_samples": 0,
        }

        with (
            patch.object(
                service.synchronized_recorder,
                "finalize",
                return_value=incomplete,
            ),
            self.assertLogs("vlac_arx_singlearm_service", level="ERROR") as logs,
        ):
            service.close()

        self.assertTrue(Path(label_path).is_file())
        self.assertIn("operator_label_path", "\n".join(logs.output))

    def test_configure_updates_reset_user_confirmation(self):
        service = self.make_service()

        config = service.configure(
            reset_user_confirmation_required=True,
            reset_user_confirmation_timeout_sec=30.0,
            reset_user_confirmation_prompt="ready?",
        )

        self.assertTrue(config["reset_user_confirmation_required"])
        self.assertEqual(config["reset_user_confirmation_timeout_sec"], 30.0)
        self.assertEqual(config["reset_user_confirmation_prompt"], "ready?")

        config = service.configure(reset_user_confirmation_timeout_sec=0.0)
        self.assertEqual(config["reset_user_confirmation_timeout_sec"], 0.0)

    def test_reset_waits_for_user_confirmation_when_enabled(self):
        service = self.make_service(
            reset_user_confirmation_config=ResetUserConfirmationConfig(
                required=True,
                timeout_sec=30.0,
                prompt="ready?",
            )
        )

        with (
            patch("vlac_arx_singlearm_robot_service.sys.stdin", FakeStdin(is_tty=True)),
            patch("vlac_arx_singlearm_robot_service.sys.stderr", io.StringIO()),
            patch(
                "vlac_arx_singlearm_robot_service._read_stdin_line_with_timeout",
                return_value="\n",
            ) as read_line,
        ):
            result = service.reset(seed=0, options={})

        read_line.assert_called_once_with(30.0)
        self.assertEqual(result["info"]["episode_id"], 1)
        self.assertEqual(result["observation"]["state"].shape, (7,))

    def test_reset_discards_pending_input_before_and_after_confirmation(self):
        service = self.make_service(
            reset_user_confirmation_config=ResetUserConfirmationConfig(
                required=True,
                timeout_sec=30.0,
            )
        )

        with (
            patch("vlac_arx_singlearm_robot_service.sys.stdin", FakeStdin(is_tty=True)),
            patch("vlac_arx_singlearm_robot_service.sys.stderr", io.StringIO()),
            patch(
                "vlac_arx_singlearm_robot_service._read_stdin_line_with_timeout",
                return_value="\n",
            ),
            patch(
                "vlac_arx_singlearm_robot_service._discard_pending_stdin_input"
            ) as discard_input,
        ):
            service.reset(seed=0, options={})

        self.assertEqual(discard_input.call_count, 2)

    def test_reset_confirmation_requires_interactive_stdin(self):
        service = self.make_service(
            reset_user_confirmation_config=ResetUserConfirmationConfig(required=True)
        )

        with patch("vlac_arx_singlearm_robot_service.sys.stdin", FakeStdin(is_tty=False)):
            with self.assertRaisesRegex(RuntimeError, "interactive stdin"):
                service.reset(seed=0, options={})

    def test_reset_confirmation_timeout_refuses_to_start_episode(self):
        service = self.make_service(
            reset_user_confirmation_config=ResetUserConfirmationConfig(
                required=True,
                timeout_sec=1.0,
            )
        )

        with (
            patch("vlac_arx_singlearm_robot_service.sys.stdin", FakeStdin(is_tty=True)),
            patch("vlac_arx_singlearm_robot_service.sys.stderr", io.StringIO()),
            patch(
                "vlac_arx_singlearm_robot_service._read_stdin_line_with_timeout",
                return_value=None,
            ),
        ):
            with self.assertRaisesRegex(
                TimeoutError,
                "refusing to start the episode",
            ):
                service.reset(seed=0, options={})

        self.assertEqual(service.episode_id, 0)

    def test_reset_confirmation_zero_timeout_waits_indefinitely(self):
        service = self.make_service(
            reset_user_confirmation_config=ResetUserConfirmationConfig(
                required=True,
                timeout_sec=0.0,
            )
        )

        with (
            patch("vlac_arx_singlearm_robot_service.sys.stdin", FakeStdin(is_tty=True)),
            patch("vlac_arx_singlearm_robot_service.sys.stderr", io.StringIO()),
            patch(
                "vlac_arx_singlearm_robot_service._read_stdin_line_with_timeout",
                return_value="\n",
            ) as read_line,
        ):
            result = service.reset(seed=0, options={})

        read_line.assert_called_once_with(0.0)
        self.assertEqual(result["info"]["episode_id"], 1)

    def test_zero_timeout_uses_blocking_stdin_select(self):
        stdin = io.StringIO("\n")
        with (
            patch("vlac_arx_singlearm_robot_service.sys.stdin", stdin),
            patch(
                "vlac_arx_singlearm_robot_service.select.select",
                return_value=([stdin], [], []),
            ) as select_call,
        ):
            line = _read_stdin_line_with_timeout(0.0)

        self.assertEqual(line, "\n")
        self.assertIsNone(select_call.call_args.args[3])

    def test_tty_reader_bypasses_buffered_stdin(self):
        stdin = FakeStdin(is_tty=True, fd=42)
        stdin.encoding = "utf-8"
        with (
            patch("vlac_arx_singlearm_robot_service.sys.stdin", stdin),
            patch(
                "vlac_arx_singlearm_robot_service.select.select",
                return_value=([42], [], []),
            ) as select_call,
            patch("vlac_arx_singlearm_robot_service.os.read", return_value=b"\n") as read,
        ):
            line = _read_stdin_line_with_timeout(5.0)

        self.assertEqual(line, "\n")
        select_call.assert_called_once_with([42], [], [], 5.0)
        read.assert_called_once_with(42, 4096)

    def test_discard_pending_stdin_flushes_tty_input(self):
        stdin = FakeStdin(is_tty=True, fd=42)
        with (
            patch("vlac_arx_singlearm_robot_service.sys.stdin", stdin),
            patch("vlac_arx_singlearm_robot_service.termios.tcflush") as tcflush,
        ):
            _discard_pending_stdin_input()

        tcflush.assert_called_once_with(42, termios.TCIFLUSH)

    def test_repeated_enter_does_not_confirm_the_next_reset(self):
        master_fd, slave_fd = pty.openpty()
        stdin = os.fdopen(slave_fd, "r", encoding="utf-8", buffering=1)
        try:
            with patch("vlac_arx_singlearm_robot_service.sys.stdin", stdin):
                _discard_pending_stdin_input()
                os.write(master_fd, b"\n\n")

                self.assertEqual(_read_stdin_line_with_timeout(1.0), "\n")
                _discard_pending_stdin_input()

                self.assertIsNone(_read_stdin_line_with_timeout(0.01))
        finally:
            stdin.close()
            os.close(master_fd)

    def test_chunk_step_uses_delta_chunk_from_chunk_start_by_default(self):
        service = self.make_service()
        actions = np.array(
            [
                [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
                [-0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0],
            ],
            dtype=np.float32,
        )

        result = service.handle_request({"method": "chunk_step", "kwargs": {"action_chunk": actions}})

        self.assertEqual(result["executed_count"], 3)
        self.assertEqual(result["rewards"], [0.0, 0.0, 0.0])
        self.assertEqual(result["truncations"], [False, False, False])
        np.testing.assert_allclose(result["observation"]["state"], [-0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0])
        step_infos = result["info"]["step_infos"]
        np.testing.assert_allclose(
            step_infos[0]["execution"]["target_before_smoothing"],
            [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        )
        np.testing.assert_allclose(
            step_infos[1]["execution"]["target_before_smoothing"],
            [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
        )
        np.testing.assert_allclose(
            step_infos[2]["execution"]["target_before_smoothing"],
            [-0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0],
        )
        self.assertEqual(step_infos[0]["execution"]["chunk_action_mode"], "delta_chunk")

    def test_chunk_step_accumulates_pose_delta_when_configured(self):
        service = self.make_service()
        service.configure(chunk_action_mode="delta_accumulation")
        actions = np.array(
            [
                [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
                [-0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0],
            ],
            dtype=np.float32,
        )

        result = service.chunk_step(action_chunk=actions)

        np.testing.assert_allclose(result["observation"]["state"], [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0])
        step_infos = result["info"]["step_infos"]
        np.testing.assert_allclose(
            step_infos[1]["execution"]["target_before_smoothing"],
            [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
        )
        self.assertEqual(step_infos[0]["execution"]["chunk_action_mode"], "delta_accumulation")

    def test_chunk_step_uses_delta_step_when_configured(self):
        service = self.make_service()
        service.configure(chunk_action_mode="delta_step")
        actions = np.array(
            [
                [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
                [-0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0],
            ],
            dtype=np.float32,
        )

        result = service.chunk_step(action_chunk=actions)

        np.testing.assert_allclose(result["observation"]["state"], [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0])
        step_infos = result["info"]["step_infos"]
        np.testing.assert_allclose(
            step_infos[1]["execution"]["target_before_smoothing"],
            [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
        )
        self.assertEqual(step_infos[0]["execution"]["chunk_action_mode"], "delta_step")

    def test_chunk_step_stops_tail_actions_after_truncation(self):
        service = self.make_service(task_status=CountingTaskStatus(reward_after=2, truncated_after=2))
        actions = np.array(
            [
                [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
                [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
                [0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0],
            ],
            dtype=np.float32,
        )

        result = service.chunk_step(action_chunk=actions)

        self.assertEqual(result["executed_count"], 2)
        self.assertEqual(result["rewards"], [0.0, 1.0, 0.0, 0.0])
        self.assertEqual(result["truncations"], [False, True, True, True])
        np.testing.assert_allclose(result["observation"]["state"], [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0])
        self.assertIsNone(result["info"]["step_infos"][2])

    def test_chunk_step_stops_tail_actions_after_camera_reconnect(self):
        service = self.make_service(robot=ReconnectDuringObservationRobot())
        actions = np.array(
            [
                [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
                [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
            ],
            dtype=np.float32,
        )

        result = service.chunk_step(action_chunk=actions)

        self.assertEqual(result["executed_count"], 1)
        self.assertEqual(result["truncations"], [False, True, True])
        self.assertTrue(result["info"]["step_infos"][0]["camera_reconnected"])
        self.assertEqual(
            result["info"]["step_infos"][0]["reconnected_cameras"],
            ["wrist"],
        )
        self.assertIsNone(result["info"]["step_infos"][1])

    def test_video_reward_recording_writes_manifest_and_chunk_trace(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            service = self.make_service(
                video_reward_config=VideoRewardConfig(
                    enabled=True,
                    sample_hz=2.0,
                    output_dir=tmpdir,
                    camera="main_image",
                )
            )
            reset_result = service.reset(seed=0, options={})
            reset_trace = reset_result["info"]["vlm_trace"]
            self.assertTrue(reset_trace["enabled"])
            self.assertEqual(reset_trace["frame_count"], 1)
            self.assertNotIn("frames", reset_trace)

            actions = np.array(
                [
                    [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
                ],
                dtype=np.float32,
            )
            result = service.chunk_step(action_chunk=actions)
            trace = result["info"]["vlm_trace"]
            self.assertTrue(trace["enabled"])
            self.assertEqual(trace["chunk"]["chunk_size"], 2)
            self.assertEqual(trace["chunk"]["executed_count"], 2)
            self.assertGreaterEqual(len(trace["frames"]), 1)
            self.assertIsInstance(trace["frames"][0]["jpeg_bytes"], bytes)

            manifest_path = trace["manifest_path"]
            self.assertIsNotNone(manifest_path)
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertEqual(manifest["episode_id"], 1)
            self.assertGreaterEqual(len(manifest["frames"]), 1)
            self.assertEqual(len(manifest["chunks"]), 1)
            self.assertEqual(manifest["chunks"][0]["executed_count"], 2)

    def test_recording_disabled_step_and_chunk_skip_camera_sequence_barrier(self):
        action = np.array(
            [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            dtype=np.float32,
        )
        for request_name in ("step", "chunk_step"):
            with self.subTest(request_name=request_name):
                robot = CameraSequenceSpyRobot()
                service = self.make_service(robot=robot)
                service.reset(seed=0, options={})
                robot.camera_sequence_state_calls = 0
                robot.rollout_snapshot_calls = 0

                if request_name == "step":
                    service.step(action=action)
                else:
                    service.chunk_step(action_chunk=np.stack([action, action]))

                self.assertFalse(service.synchronized_recorder.active)
                self.assertEqual(robot.camera_sequence_state_calls, 0)
                self.assertEqual(robot.rollout_snapshot_calls, 0)
                service.close()

    def test_raw_video_recorder_writes_bgr_mp4_and_complete_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            backend = FakeVideoWriterBackend()
            recorder = EpisodeRawVideoRecorder(
                RawVideoConfig(
                    enabled=True,
                    fps=30.0,
                    output_dir=tmpdir,
                    camera="wrist_image",
                ),
                robot_id="test_robot",
                cv2_module=backend,
            )
            main_image = np.empty((16, 12, 3), dtype=np.uint8)
            main_image[...] = [10, 20, 30]
            wrist_image = np.empty((16, 12, 3), dtype=np.uint8)
            wrist_image[...] = [40, 50, 60]
            observation = {
                "main_image": main_image,
                "wrist_image": wrist_image,
            }

            recorder.start(
                episode_id=7,
                instruction="put the tennis ball into the box",
                control_freq=30,
            )
            recorder.prepare(observation)
            self.assertEqual(len(backend.writers), 1)
            writer = backend.writers[0]
            self.assertEqual(writer.frame_size, (12, 16))
            self.assertEqual(writer.fps, 30.0)
            self.assertEqual(writer.frames, [])

            recorder.record(observation)
            np.testing.assert_array_equal(
                writer.frames[0],
                wrist_image[..., ::-1],
            )
            self.assertTrue(writer.frames[0].flags.c_contiguous)
            recorder.finalize(reason="unit_test")
            recorder.finalize(reason="ignored_second_finalize")

            episode_dir = os.path.join(tmpdir, "test_robot_episode_000007")
            video_path = os.path.join(episode_dir, "raw_video.mp4")
            metadata_path = os.path.join(episode_dir, "raw_video.json")
            self.assertTrue(os.path.isfile(video_path))
            self.assertTrue(os.path.isfile(metadata_path))
            self.assertEqual(writer.release_calls, 1)
            with open(metadata_path, "r", encoding="utf-8") as stream:
                metadata = json.load(stream)

            self.assertEqual(metadata["version"], 1)
            self.assertTrue(metadata["complete"])
            self.assertEqual(metadata["episode_id"], 7)
            self.assertEqual(metadata["robot_id"], "test_robot")
            self.assertEqual(
                metadata["instruction"],
                "put the tennis ball into the box",
            )
            self.assertEqual(metadata["camera"], "wrist_image")
            self.assertEqual(metadata["fps"], 30.0)
            self.assertEqual(metadata["control_freq"], 30.0)
            self.assertEqual(metadata["codec"], "h264/libx264-yuv420p")
            self.assertEqual(metadata["width"], 12)
            self.assertEqual(metadata["height"], 16)
            self.assertEqual(metadata["frame_count"], 1)
            self.assertTrue(metadata["playable"])
            self.assertEqual(metadata["finalize_reason"], "unit_test")
            self.assertIsNone(metadata["error"])
            self.assertIsNotNone(metadata["ended_at_unix_sec"])
            self.assertEqual(len(metadata["frames"]), 1)
            self.assertEqual(metadata["frames"][0]["frame_index"], 0)
            self.assertGreaterEqual(
                metadata["frames"][0]["episode_elapsed_sec"],
                0.0,
            )

    def test_raw_video_never_overwrites_episode_from_previous_service(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RawVideoConfig(
                enabled=True,
                fps=30.0,
                output_dir=tmpdir,
                camera="main_image",
            )
            observation = {
                "main_image": np.zeros((16, 12, 3), dtype=np.uint8),
                "wrist_image": np.zeros((16, 12, 3), dtype=np.uint8),
            }
            first_backend = FakeVideoWriterBackend()
            first = EpisodeRawVideoRecorder(
                config,
                robot_id="test_robot",
                cv2_module=first_backend,
            )
            self.assertEqual(
                first.start(episode_id=1, instruction="first", control_freq=30),
                1,
            )
            first.prepare(observation)
            first.record(observation)
            first.finalize(reason="first_service_close")

            first_metadata_path = os.path.join(
                tmpdir,
                "test_robot_episode_000001",
                "raw_video.json",
            )
            with open(first_metadata_path, "r", encoding="utf-8") as stream:
                first_metadata_before_restart = json.load(stream)

            second_backend = FakeVideoWriterBackend()
            second = EpisodeRawVideoRecorder(
                config,
                robot_id="test_robot",
                cv2_module=second_backend,
            )
            with self.assertLogs("vlac_arx_singlearm_service", level="WARNING"):
                selected_episode_id = second.start(
                    episode_id=1,
                    instruction="second",
                    control_freq=30,
                )
            self.assertEqual(selected_episode_id, 2)
            second.prepare(observation)
            second.record(observation)
            second.finalize(reason="second_service_close")

            with open(first_metadata_path, "r", encoding="utf-8") as stream:
                first_metadata_after_restart = json.load(stream)
            self.assertEqual(
                first_metadata_after_restart,
                first_metadata_before_restart,
            )
            self.assertTrue(
                os.path.isfile(
                    os.path.join(
                        tmpdir,
                        "test_robot_episode_000002",
                        "raw_video.mp4",
                    )
                )
            )

    def test_raw_video_service_records_post_action_frames_and_rolls_over(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RawVideoConfig(
                enabled=True,
                fps=30.0,
                output_dir=tmpdir,
                camera="main_image",
            )
            backend = FakeVideoWriterBackend()
            service = self.make_service(
                raw_video_config=config,
                robot=ColorFrameRobot(),
            )
            service.raw_video_recorder = EpisodeRawVideoRecorder(
                config,
                robot_id="test_robot",
                cv2_module=backend,
            )
            try:
                reset_result = service.reset(seed=0, options={})
                self.assertEqual(len(backend.writers), 1)
                first_writer = backend.writers[0]
                # reset() only prepares the writer; raw frames begin once the
                # first executed target establishes the 30 Hz timeline.
                self.assertEqual(first_writer.frames, [])
                self.assertNotIn("raw_video", reset_result)
                self.assertNotIn("raw_video", reset_result["info"])
                self.assertNotIn("raw_video_frames", reset_result["info"])

                actions = np.array(
                    [
                        [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                        [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
                    ],
                    dtype=np.float32,
                )
                result = service.chunk_step(action_chunk=actions)
                self.assertEqual(result["executed_count"], 2)
                self.assertNotIn("raw_video", result)
                self.assertNotIn("raw_video", result["info"])
                self.assertNotIn("raw_video_frames", result["info"])

                first_metadata_path = os.path.join(
                    tmpdir,
                    "test_robot_episode_000001",
                    "raw_video.json",
                )
                with open(first_metadata_path, "r", encoding="utf-8") as stream:
                    in_progress_metadata = json.load(stream)
                self.assertFalse(in_progress_metadata["complete"])
                self.assertFalse(in_progress_metadata["playable"])

                # reset() is the episode boundary: it joins the sampler and
                # drains the writer before publishing complete metadata.
                service.reset(seed=1, options={})
                self.assertEqual(first_writer.release_calls, 1)
                self.assertEqual(len(backend.writers), 2)
                second_writer = backend.writers[1]
                self.assertEqual(second_writer.frames, [])
                self.assertGreaterEqual(len(first_writer.frames), 1)
                np.testing.assert_array_equal(
                    first_writer.frames[0][0, 0],
                    [30, 20, 10],
                )
                with open(first_metadata_path, "r", encoding="utf-8") as stream:
                    completed_metadata = json.load(stream)
                self.assertTrue(completed_metadata["complete"])
                self.assertTrue(completed_metadata["playable"])
                self.assertEqual(
                    completed_metadata["frame_count"],
                    len(first_writer.frames),
                )

                service.close()
                service.close()
                self.assertEqual(first_writer.release_calls, 1)
                self.assertEqual(second_writer.release_calls, 1)
                second_metadata_path = os.path.join(
                    tmpdir,
                    "test_robot_episode_000002",
                    "raw_video.json",
                )
                with open(second_metadata_path, "r", encoding="utf-8") as stream:
                    second_metadata = json.load(stream)
                self.assertTrue(second_metadata["complete"])
                self.assertEqual(second_metadata["frame_count"], 0)
                self.assertFalse(second_metadata["playable"])
            finally:
                service.close()

    def test_raw_video_service_reset_returns_collision_safe_episode_id(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            os.mkdir(os.path.join(tmpdir, "test_robot_episode_000001"))
            config = RawVideoConfig(
                enabled=True,
                fps=30.0,
                output_dir=tmpdir,
                camera="main_image",
            )
            backend = FakeVideoWriterBackend()
            service = self.make_service(
                raw_video_config=config,
                robot=ColorFrameRobot(),
            )
            service.raw_video_recorder = EpisodeRawVideoRecorder(
                config,
                robot_id="test_robot",
                cv2_module=backend,
            )

            with self.assertLogs("vlac_arx_singlearm_service", level="WARNING"):
                result = service.reset(seed=0, options={})

            self.assertEqual(result["info"]["episode_id"], 2)
            self.assertEqual(service.episode_id, 2)
            metadata_path = os.path.join(
                tmpdir,
                "test_robot_episode_000002",
                "raw_video.json",
            )
            with open(metadata_path, "r", encoding="utf-8") as stream:
                metadata = json.load(stream)
            self.assertEqual(metadata["episode_id"], 2)
            service.close()

    def test_oopsie_only_reset_skips_existing_episode_id(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "test_robot_episode_000001.h5").touch()
            service = self.make_service(
                oopsie_config=OopsieRecordingConfig(
                    enabled=True,
                    output_dir=tmpdir,
                    lab_id="westlake-test",
                    operator_name="test-operator",
                    policy_name="test-policy",
                ),
                robot=DryRunRobotController(
                    image_shape=(240, 320),
                    instruction="move the tube",
                ),
            )
            fake_exporter = SimpleNamespace(
                active=False,
                start=lambda **_: setattr(fake_exporter, "active", True),
                prepare=lambda **_: None,
                abort=lambda _reason: setattr(fake_exporter, "active", False),
                finalize=lambda **_: {"complete": True},
            )
            with (
                patch.object(
                    service.synchronized_recorder,
                    "_make_oopsie_exporter",
                    return_value=fake_exporter,
                ),
                self.assertLogs("vlac_arx_singlearm_service", level="WARNING"),
            ):
                result = service.reset(seed=0, options={})

            self.assertEqual(result["info"]["episode_id"], 2)
            service.close()

    def test_oopsie_episode_id_skips_a_label_without_published_data(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "oopsie"
            label_dir = operator_label_output_dir(str(output_dir))
            label_dir.mkdir(parents=True)
            (label_dir / "test_robot_episode_000001.label.json").touch()
            service = self.make_service(
                oopsie_config=OopsieRecordingConfig(
                    enabled=True,
                    output_dir=str(output_dir),
                    lab_id="westlake-test",
                    operator_name="test-operator",
                    policy_name="test-policy",
                ),
            )

            with self.assertLogs(
                "vlac_arx_singlearm_service",
                level="WARNING",
            ):
                selected = (
                    service.synchronized_recorder.select_available_episode_id(1)
                )

            self.assertEqual(selected, 2)
            service.close()

    def test_unlabeled_oopsie_episode_is_aborted_not_published(self):
        service = self.make_service()
        aborted = []
        fake_exporter = SimpleNamespace(
            active=True,
            abort=lambda reason: aborted.append(reason),
        )
        service.synchronized_recorder._oopsie_exporter = fake_exporter

        result = service.synchronized_recorder._finalize_oopsie(
            reason="training_complete",
            success=None,
        )

        self.assertFalse(result["complete"])
        self.assertIn("no explicit human", result["error"])
        self.assertEqual(len(aborted), 1)

    def test_dropped_oopsie_episode_is_aborted_not_published(self):
        service = self.make_service()
        fake_exporter = InMemoryOopsieExporter()
        fake_exporter.active = True
        recorder = service.synchronized_recorder
        recorder._oopsie_exporter = fake_exporter
        recorder._oopsie_error = "fixed-rate sampler missed its deadline"
        recorder._dropped_samples = 1

        result = recorder._finalize_oopsie(
            reason="max_episode_steps",
            success=False,
        )

        self.assertFalse(result["complete"])
        self.assertEqual(result["dropped_samples"], 1)
        self.assertEqual(
            fake_exporter.aborted_reason,
            "fixed-rate sampler missed its deadline",
        )
        service.close()

    def test_sampler_deadline_miss_is_diagnostic_not_a_dropped_sample(self):
        service = self.make_service()
        fake_exporter = InMemoryOopsieExporter()
        fake_exporter.active = True
        recorder = service.synchronized_recorder
        recorder._oopsie_exporter = fake_exporter
        recorder._active = True
        recorder._sampling_deadline_miss_count = 2
        recorder._max_sampling_lateness_sec = 0.075

        with self.assertLogs(
            "vlac_arx_singlearm_service",
            level="WARNING",
        ) as logs:
            result = recorder.finalize(
                reason="max_episode_steps",
                success=False,
            )

        self.assertTrue(result["oopsie"]["complete"])
        self.assertEqual(result["dropped_samples"], 0)
        self.assertEqual(result["sampling_deadline_miss_count"], 2)
        self.assertEqual(result["max_sampling_lateness_sec"], 0.075)
        self.assertIn("No samples were dropped", "\n".join(logs.output))
        service.close()

    def test_synchronized_raw_and_oopsie_follow_30hz_timeline_not_action_count(self):
        robot = TimedActionRobot()
        raw_config = RawVideoConfig(
            enabled=True,
            fps=30.0,
            output_dir="unused-by-in-memory-recorder",
            camera="main_image",
        )
        oopsie_config = OopsieRecordingConfig(
            enabled=True,
            output_dir="unused-by-in-memory-exporter",
            lab_id="westlake-test",
            operator_name="test-operator",
            policy_name="test-policy",
        )
        raw_recorder = InMemoryRawVideoRecorder(raw_config)
        oopsie_exporter = InMemoryOopsieExporter()
        service = self.make_service(
            raw_video_config=raw_config,
            oopsie_config=oopsie_config,
            robot=robot,
        )
        service.raw_video_recorder = raw_recorder
        actions = np.zeros((10, 7), dtype=np.float32)
        actions[:, 0] = 0.001
        actions[:, 6] = 1.0

        with patch.object(
                service.synchronized_recorder,
                "_make_oopsie_exporter",
                return_value=oopsie_exporter,
            ):
            service.reset(seed=0, options={})
            step_result = service.chunk_step(action_chunk=actions)
            recording = service.synchronized_recorder.finalize(
                reason="unit_test",
                success=True,
            )

        raw_count = len(raw_recorder.samples)
        oopsie_count = len(oopsie_exporter.samples)
        self.assertEqual(step_result["executed_count"], 10)
        self.assertEqual(robot.executed_action_count, 10)
        self.assertGreater(raw_count, 10)
        self.assertGreaterEqual(raw_count, 18)
        self.assertLessEqual(raw_count, 21)
        self.assertEqual(raw_count, oopsie_count)
        self.assertEqual(recording["raw_video"]["frame_count"], raw_count)
        self.assertEqual(recording["oopsie"]["sample_count"], oopsie_count)
        np.testing.assert_allclose(
            np.diff(
                [sample["sampled_monotonic"] for sample in raw_recorder.samples]
            ),
            1.0 / 30.0,
            rtol=0.0,
            atol=1e-9,
        )
        service.close()

    def test_finalize_episode_rpc_seals_last_video_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RawVideoConfig(
                enabled=True,
                fps=30.0,
                output_dir=tmpdir,
                camera="main_image",
            )
            backend = FakeVideoWriterBackend()
            service = self.make_service(
                raw_video_config=config,
                robot=ColorFrameRobot(),
            )
            service.raw_video_recorder = EpisodeRawVideoRecorder(
                config,
                robot_id="test_robot",
                cv2_module=backend,
            )
            service.reset(seed=0, options={})
            service.step(
                action=np.array(
                    [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    dtype=np.float32,
                )
            )

            first = service.handle_request(
                {
                    "method": "finalize_episode",
                    "kwargs": {"reason": "max_episode_steps"},
                }
            )
            second = service.handle_request(
                {
                    "method": "finalize_episode",
                    "kwargs": {"reason": "env_server_close"},
                }
            )

            self.assertEqual(first["episode_id"], 1)
            self.assertEqual(first["robot_id"], "test_robot")
            self.assertTrue(first["raw_video"]["finalized"])
            self.assertEqual(first["raw_video"]["frame_count"], 1)
            self.assertTrue(first["raw_video"]["complete"])
            self.assertIsNone(first["raw_video"]["error"])
            self.assertNotIn("frames", first["raw_video"])
            self.assertFalse(second["raw_video"]["finalized"])
            self.assertTrue(second["raw_video"]["complete"])
            self.assertEqual(backend.writers[0].release_calls, 1)
            metadata_path = os.path.join(
                tmpdir,
                "test_robot_episode_000001",
                "raw_video.json",
            )
            with open(metadata_path, "r", encoding="utf-8") as stream:
                metadata = json.load(stream)
            self.assertTrue(metadata["complete"])
            self.assertTrue(metadata["playable"])
            self.assertEqual(metadata["finalize_reason"], "max_episode_steps")
            service.close()

    def test_finalize_episode_rejects_invalid_reason(self):
        service = self.make_service()
        for reason in ("", " " * 2, "x" * 129):
            with self.subTest(reason_length=len(reason)):
                with self.assertRaisesRegex(ValueError, "reason"):
                    service.finalize_episode(reason=reason)

    def test_max_step_finalize_waits_for_label_homes_and_returns_label(self):
        service = self.make_service()
        service._operator_episode_control = True
        service.episode_id = 17
        events = []

        original_reset = service.robot.reset

        def label_episode(pending):
            events.append("label")
            self.assertFalse(pending.home_completed)
            service._operator_human_success = False
            service._operator_end_reason = "operator_failure_label"

        def home_robot(*, seed=None, options=None):
            events.append("home")
            return original_reset(seed=seed, options=options)

        recording = {
            "raw_video": {
                "finalized": True,
                "complete": True,
                "frame_count": 12,
                "error": None,
            },
            "oopsie": None,
            "dropped_samples": 0,
        }

        try:
            with (
                patch.object(
                    service.synchronized_recorder,
                    "request_stop",
                    side_effect=lambda: events.append("stop"),
                ),
                patch.object(
                    service.synchronized_recorder,
                    "wait_for_sampler_boundary",
                    side_effect=lambda: events.append("boundary"),
                ),
                patch.object(
                    service,
                    "_wait_for_max_step_label",
                    side_effect=label_episode,
                ),
                patch.object(service.robot, "reset", side_effect=home_robot),
                patch.object(
                    service.synchronized_recorder,
                    "finalize",
                    side_effect=lambda **kwargs: (
                        events.append(("finalize", kwargs["success"])) or recording
                    ),
                ),
            ):
                result = service.finalize_episode(reason="max_episode_steps")

            self.assertEqual(
                events,
                ["stop", "boundary", "label", "home", ("finalize", False)],
            )
            self.assertIs(result["human_success"], False)
            self.assertEqual(result["human_label"], 0)
            self.assertFalse(result["pending_human_label"])
            self.assertTrue(result["raw_video"]["complete"])
            self.assertEqual(service.robot.reset_count, 1)
        finally:
            service._pending_episode_finalize = None
            service._operator_episode_control = False
            service.close()

    def test_repeated_finalize_keeps_first_pending_episode_and_reason(self):
        service = self.make_service()
        service._operator_episode_control = True
        service.episode_id = 41
        completed_recording = {
            "raw_video": {
                "finalized": True,
                "pending": False,
                "complete": True,
                "frame_count": 12,
                "error": None,
            },
            "oopsie": {
                "complete": True,
                "pending": False,
                "sample_count": 12,
            },
            "dropped_samples": 0,
        }

        def label_episode(_pending):
            service._operator_human_success = False
            service._operator_end_reason = "operator_failure_label"

        try:
            with (
                patch.object(service.synchronized_recorder, "request_stop"),
                patch.object(
                    service.synchronized_recorder,
                    "wait_for_sampler_boundary",
                ),
                patch.object(service, "_wait_for_max_step_label", side_effect=label_episode) as label,
                patch.object(service.robot, "reset", wraps=service.robot.reset) as home,
                patch.object(
                    service.synchronized_recorder,
                    "finalize",
                    return_value=completed_recording,
                ) as finalize,
            ):
                first = service.finalize_episode(reason="max_episode_steps")
                # A later notification must report the immutable pending
                # context, even if mutable service state has moved on.
                service.episode_id = 99
                repeated = service.finalize_episode(reason="env_server_close")

            for result in (first, repeated):
                self.assertEqual(result["episode_id"], 41)
                self.assertEqual(result["status"], "pending_reset")
                self.assertTrue(result["boundary_frozen"])
                self.assertFalse(result["pending_human_label"])
                self.assertEqual(result["episode_end_reason"], "operator_failure_label")
                self.assertTrue(result["raw_video"]["complete"])
                self.assertEqual(result["human_label"], 0)
            label.assert_called_once()
            home.assert_called_once()
            self.assertEqual(finalize.call_count, 2)
            self.assertEqual(service._pending_episode_finalize.episode_id, 41)
            self.assertEqual(
                service._pending_episode_finalize.reason,
                "max_episode_steps",
            )
        finally:
            service._pending_episode_finalize = None
            service._operator_episode_control = False
            service.close()

    def test_pending_episode_rejects_step_and_chunk_before_robot_motion(self):
        service = self.make_service()
        service._operator_episode_control = True
        service.episode_id = 7
        with patch.object(service.synchronized_recorder, "request_stop"):
            service._freeze_episode_for_operator_label("max_episode_steps")
        action = np.array(
            [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            dtype=np.float32,
        )

        try:
            with (
                patch.object(
                    service.robot,
                    "execute_action",
                    wraps=service.robot.execute_action,
                ) as execute_action,
                patch.object(
                    service.robot,
                    "execute_action_chunk",
                    wraps=service.robot.execute_action_chunk,
                ) as execute_action_chunk,
            ):
                with self.assertRaisesRegex(RuntimeError, "(?i)pending"):
                    service.step(action=action)
                with self.assertRaisesRegex(RuntimeError, "(?i)pending"):
                    service.chunk_step(action_chunk=np.stack([action, action]))

            execute_action.assert_not_called()
            execute_action_chunk.assert_not_called()
            self.assertEqual(service.episode_len, 0)
        finally:
            service._pending_episode_finalize = None
            service._operator_episode_control = False
            service.close()

    def test_pending_episode_rejects_recorder_changing_configure(self):
        recorder_changes = (
            {"raw_video_output_dir": "logs/pending-raw-video-change"},
            {"oopsie_output_dir": "logs/pending-oopsie-change"},
            {"video_reward_output_dir": "logs/pending-vlm-video-change"},
            {"control_freq": 29},
        )
        for update in recorder_changes:
            with self.subTest(update=update):
                service = self.make_service(
                    oopsie_config=self.make_enabled_oopsie_config(),
                    operator_episode_control=True,
                )
                service.episode_id = 8
                initial = service.configure()
                with patch.object(service.synchronized_recorder, "request_stop"):
                    service._freeze_episode_for_operator_label("max_episode_steps")
                try:
                    # A read-only configuration query remains safe while the
                    # old rollout waits for its label.
                    self.assertEqual(service.configure(), initial)
                    with self.assertRaisesRegex(RuntimeError, "(?i)pending"):
                        service.configure(**update)
                    self.assertEqual(service.configure(), initial)
                finally:
                    service._pending_episode_finalize = None
                    service._operator_episode_control = False
                    service.close()

    def test_labeled_homed_episode_skips_second_home_after_operator_control_disabled(self):
        service = self.make_service()
        service._operator_episode_control = True
        service.episode_id = 73
        events = []

        def collect_previous_label(_pending):
            events.append("label")
            service._operator_human_success = False
            service._operator_end_reason = "operator_failure_label"

        def finalize_previous(*, reason, success):
            events.append(("finalize", reason, success))
            return {
                "raw_video": {
                    "finalized": True,
                    "complete": True,
                    "frame_count": 4,
                    "error": None,
                },
                "oopsie": {"complete": True, "sample_count": 4},
                "dropped_samples": 0,
            }

        with (
            patch.object(service.synchronized_recorder, "request_stop"),
            patch.object(service, "_wait_for_max_step_label", side_effect=collect_previous_label) as wait_label,
            patch.object(service.synchronized_recorder, "wait_for_sampler_boundary"),
            patch.object(
                service.synchronized_recorder,
                "finalize",
                side_effect=finalize_previous,
            ),
            patch.object(
                service.synchronized_recorder,
                "select_available_episode_id",
                return_value=74,
            ),
            patch.object(service.synchronized_recorder, "start", return_value=74),
        ):
            finalize_result = service.finalize_episode(reason="max_episode_steps")
            config = service.configure(operator_episode_control=False)
            self.assertFalse(config["operator_episode_control"])
            reset_result = service.reset(seed=9, options={})

        wait_label.assert_called_once()
        self.assertEqual(
            events,
            [
                "label",
                ("finalize", "max_episode_steps", False),
                ("finalize", "max_episode_steps", False),
            ],
        )
        self.assertEqual(finalize_result["human_label"], 0)
        self.assertEqual(service.robot.reset_count, 1)
        self.assertEqual(reset_result["info"]["episode_id"], 74)
        self.assertTrue(reset_result["info"]["previous_episode_finalize"]["raw_video"]["complete"])
        service.close()

    def test_next_reset_labels_frozen_episode_before_separate_scene_confirmation(self):
        events = []

        class OrderedResetRobot(DryRunRobotController):
            def reset(inner_self, *, seed=None, options=None):
                events.append("robot.reset")
                return super().reset(seed=seed, options=options)

        service = self.make_service(
            robot=OrderedResetRobot(
                image_shape=(16, 12),
                instruction="move the tube",
            ),
            oopsie_config=self.make_enabled_oopsie_config(),
            reset_user_confirmation_config=ResetUserConfirmationConfig(
                required=True,
                timeout_sec=30.0,
                prompt="scene ready? ",
            ),
            operator_episode_control=True,
        )
        self.addCleanup(service.close)
        service.episode_id = 1
        service.episode_len = 512
        stderr = io.StringIO()
        input_lines = iter(("\n", "not-a-label\n", "2\n", "\n"))

        def read_line(timeout_sec):
            line = next(input_lines)
            events.append(("read", float(timeout_sec), line))
            return line

        def finalize_old_episode(*, reason, success):
            events.append(("finalize", reason, success))
            return {
                "raw_video": {
                    "finalized": True,
                    "complete": True,
                    "frame_count": 20,
                    "error": None,
                },
                "oopsie": {"complete": True, "sample_count": 20},
                "dropped_samples": 0,
            }

        def start_new_episode(
            *,
            episode_id,
            instruction,
            control_freq,
            initial_observation,
        ):
            _ = instruction, control_freq, initial_observation
            events.append(("start", int(episode_id)))
            return int(episode_id)

        with (
            patch("vlac_arx_singlearm_robot_service.sys.stdin", FakeStdin(is_tty=True)),
            patch("vlac_arx_singlearm_robot_service.sys.stderr", stderr),
            patch(
                "vlac_arx_singlearm_robot_service._read_stdin_line_with_timeout",
                side_effect=read_line,
            ),
            patch(
                "vlac_arx_singlearm_robot_service._discard_pending_stdin_input"
            ),
            patch.object(
                service.synchronized_recorder,
                "request_stop",
                side_effect=lambda: events.append("freeze"),
            ),
            patch.object(
                service.synchronized_recorder,
                "finalize",
                side_effect=finalize_old_episode,
            ),
            patch.object(
                service.synchronized_recorder,
                "select_available_episode_id",
                return_value=2,
            ),
            patch.object(
                service.synchronized_recorder,
                "start",
                side_effect=start_new_episode,
            ),
        ):
            max_result = service.finalize_episode(reason="max_episode_steps")
            reset_result = service.reset(seed=7, options={})

        self.assertEqual(
            events,
            [
                "freeze",
                ("read", 0.0, "\n"),
                ("read", 0.0, "not-a-label\n"),
                ("read", 0.0, "2\n"),
                "robot.reset",
                ("finalize", "max_episode_steps", False),
                ("finalize", "max_episode_steps", False),
                ("read", 30.0, "\n"),
                ("start", 2),
            ],
        )
        self.assertGreaterEqual(
            stderr.getvalue().count("Please enter 1 (success) or 2 (failure)"),
            2,
        )
        self.assertEqual(max_result["human_label"], 0)
        self.assertFalse(max_result["pending_human_label"])
        self.assertEqual(reset_result["info"]["episode_id"], 2)
        self.assertEqual(service.robot.reset_count, 1)
        self.assertIsNone(service._operator_human_success)
        with self.assertRaises(StopIteration):
            next(input_lines)

    def test_max_step_labels_then_homes_and_seals_video_before_returning(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RawVideoConfig(
                enabled=True,
                fps=30.0,
                output_dir=tmpdir,
                camera="main_image",
            )
            backend = FakeVideoWriterBackend()
            service = self.make_service(
                raw_video_config=config,
                robot=ColorFrameRobot(),
            )
            service.raw_video_recorder = EpisodeRawVideoRecorder(
                config,
                robot_id="test_robot",
                cv2_module=backend,
            )
            service._operator_episode_control = True
            service.reset(seed=0, options={})
            service.step(action=np.array([0.01, 0, 0, 0, 0, 0, 1], dtype=np.float32))

            def label_previous_episode(_pending):
                service._operator_human_success = False
                service._operator_end_reason = "operator_failure_label"

            with patch.object(
                service,
                "_wait_for_max_step_label",
                side_effect=label_previous_episode,
            ):
                pending = service.finalize_episode(reason="max_episode_steps")

            self.assertEqual(pending["human_label"], 0)
            self.assertFalse(pending["pending_human_label"])
            self.assertTrue(pending["raw_video"]["complete"])
            self.assertEqual(backend.writers[0].release_calls, 1)
            self.assertEqual(service.robot.reset_count, 2)

            with patch.object(service.robot, "reset", wraps=service.robot.reset) as reset:
                reset_result = service.reset(seed=1, options={})

            self.assertEqual(reset_result["info"]["episode_id"], 2)
            reset.assert_not_called()
            self.assertEqual(backend.writers[0].release_calls, 1)
            metadata_path = Path(tmpdir) / "test_robot_episode_000001" / "raw_video.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertTrue(metadata["complete"])
            self.assertEqual(metadata["finalize_reason"], "max_episode_steps")
            self.assertIsNone(service._operator_human_success)
            service.close()

    def test_finalize_episode_reports_video_writer_release_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RawVideoConfig(
                enabled=True,
                fps=30.0,
                output_dir=tmpdir,
                camera="main_image",
            )
            backend = FakeVideoWriterBackend()
            service = self.make_service(
                raw_video_config=config,
                robot=ColorFrameRobot(),
            )
            service.raw_video_recorder = EpisodeRawVideoRecorder(
                config,
                robot_id="test_robot",
                cv2_module=backend,
            )
            service.reset(seed=0, options={})
            service.step(
                action=np.array(
                    [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    dtype=np.float32,
                )
            )

            def fail_release():
                raise OSError("simulated release failure")

            backend.writers[0].release = fail_release
            with self.assertLogs("vlac_arx_singlearm_service", level="ERROR"):
                result = service.finalize_episode(reason="training_complete")

            # A concurrent 30 Hz sample may be the call that observes the
            # metadata failure and closes the recorder first.
            self.assertIn(result["raw_video"]["finalized"], (True, False))
            self.assertFalse(result["raw_video"]["complete"])
            self.assertIn("simulated release failure", result["raw_video"]["error"])
            metadata_path = os.path.join(
                tmpdir,
                "test_robot_episode_000001",
                "raw_video.json",
            )
            with open(metadata_path, "r", encoding="utf-8") as stream:
                metadata = json.load(stream)
            self.assertFalse(metadata["complete"])
            self.assertFalse(metadata["playable"])
            self.assertIn("simulated release failure", metadata["error"])
            service.close()

    def test_finalize_episode_reports_final_metadata_write_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RawVideoConfig(
                enabled=True,
                fps=30.0,
                output_dir=tmpdir,
                camera="main_image",
            )
            backend = FakeVideoWriterBackend()
            service = self.make_service(
                raw_video_config=config,
                robot=ColorFrameRobot(),
            )
            recorder = EpisodeRawVideoRecorder(
                config,
                robot_id="test_robot",
                cv2_module=backend,
            )
            service.raw_video_recorder = recorder
            service.reset(seed=0, options={})
            service.step(
                action=np.array(
                    [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    dtype=np.float32,
                )
            )

            def fail_metadata(*, complete):
                _ = complete
                raise OSError("simulated metadata failure")

            recorder._write_metadata_locked = fail_metadata
            with self.assertLogs("vlac_arx_singlearm_service", level="ERROR"):
                result = service.finalize_episode(reason="training_complete")

            self.assertIn(result["raw_video"]["finalized"], (True, False))
            self.assertFalse(result["raw_video"]["complete"])
            self.assertIn("simulated metadata failure", result["raw_video"]["error"])
            service.close()

    def test_raw_video_write_failure_does_not_fail_executed_action_rpc(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RawVideoConfig(
                enabled=True,
                fps=30.0,
                output_dir=tmpdir,
                camera="main_image",
            )
            backend = FakeVideoWriterBackend()
            service = self.make_service(
                raw_video_config=config,
                robot=ColorFrameRobot(),
            )
            service.raw_video_recorder = EpisodeRawVideoRecorder(
                config,
                robot_id="test_robot",
                cv2_module=backend,
            )
            try:
                service.reset(seed=0, options={})

                def fail_write(_frame):
                    raise OSError("simulated disk failure")

                backend.writers[0].write = fail_write
                # The action RPC is intentionally independent from the async
                # encoder. Finalization is the synchronization point where a
                # writer failure must be visible in recorder status.
                with self.assertLogs(
                    "vlac_arx_singlearm_service",
                    level="ERROR",
                ):
                    result = service.step(
                        action=np.array(
                            [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                            dtype=np.float32,
                        )
                    )
                    recording = service.finalize_episode(reason="unit_test")

                self.assertEqual(result["info"]["episode_len"], 1)
                np.testing.assert_allclose(
                    result["observation"]["state"],
                    [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                )
                self.assertFalse(recording["raw_video"]["complete"])
                self.assertIn(
                    "simulated disk failure",
                    recording["raw_video"]["error"],
                )
                self.assertEqual(backend.writers[0].release_calls, 1)
                metadata_path = os.path.join(
                    tmpdir,
                    "test_robot_episode_000001",
                    "raw_video.json",
                )
                with open(metadata_path, "r", encoding="utf-8") as stream:
                    metadata = json.load(stream)
                self.assertFalse(metadata["complete"])
                self.assertFalse(metadata["playable"])
                self.assertIn("simulated disk failure", metadata["error"])
            finally:
                service.close()

    def test_raw_video_records_only_actions_executed_before_truncation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RawVideoConfig(
                enabled=True,
                fps=30.0,
                output_dir=tmpdir,
                camera="main_image",
            )
            backend = FakeVideoWriterBackend()
            service = self.make_service(
                task_status=CountingTaskStatus(
                    reward_after=2,
                    truncated_after=2,
                ),
                raw_video_config=config,
                robot=ColorFrameRobot(),
            )
            service.raw_video_recorder = EpisodeRawVideoRecorder(
                config,
                robot_id="test_robot",
                cv2_module=backend,
            )
            try:
                service.reset(seed=0, options={})
                actions = np.array(
                    [
                        [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                        [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
                        [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
                        [0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0],
                    ],
                    dtype=np.float32,
                )

                result = service.chunk_step(action_chunk=actions)
                # Truncation already seals the episode; this idempotent call
                # also makes the async completion requirement explicit.
                recording = service.finalize_episode(reason="unit_test")

                self.assertEqual(result["executed_count"], 2)
                self.assertGreaterEqual(len(backend.writers[0].frames), 1)
                metadata_path = os.path.join(
                    tmpdir,
                    "test_robot_episode_000001",
                    "raw_video.json",
                )
                with open(metadata_path, "r", encoding="utf-8") as stream:
                    metadata = json.load(stream)
                self.assertEqual(
                    metadata["frame_count"],
                    len(backend.writers[0].frames),
                )
                self.assertEqual(
                    recording["raw_video"]["frame_count"],
                    metadata["frame_count"],
                )
                self.assertEqual(
                    [frame["frame_index"] for frame in metadata["frames"]],
                    list(range(metadata["frame_count"])),
                )
            finally:
                service.close()

    def test_motion_smoother_smooths_first_six_dims_only(self):
        smoother = MotionSmoother(alpha=0.5)
        first = smoother.smooth_target([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0])
        second = smoother.smooth_target([3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0])

        np.testing.assert_allclose(first, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0])
        np.testing.assert_allclose(second, [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0])

    def test_motion_smoother_reset_clears_state(self):
        smoother = MotionSmoother(alpha=0.5)
        smoother.smooth_target([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0])
        smoother.reset()
        target = smoother.smooth_target([3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0])

        np.testing.assert_allclose(target, [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0])

    def test_close_can_reset_robot_once_before_shutdown(self):
        service = self.make_service()
        service.step(action=np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0], dtype=np.float32))
        np.testing.assert_allclose(service.robot.state, [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0])

        service.close(reset_robot=True)
        service.close(reset_robot=True)

        np.testing.assert_allclose(service.robot.state, np.zeros(7, dtype=np.float32))
        self.assertEqual(service.robot.reset_count, 1)
        self.assertEqual(service.robot.close_count, 1)


if __name__ == "__main__":
    unittest.main()
