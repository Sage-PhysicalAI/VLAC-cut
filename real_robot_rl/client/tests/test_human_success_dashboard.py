"""Offline dashboard regression tests using synthetic experiment records."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

from tools.human_success_dashboard import (
    ExperimentSpec,
    build_dashboard_data,
    load_labels,
    parse_experiment_specs,
    rolling_success_rates,
    read_mp4_duration_seconds,
    select_latest_session,
    summarize_oopsie_readiness,
)


class HumanSuccessDashboardTests(unittest.TestCase):
    def write_mp4_duration(self, path: Path, *, timescale: int, duration: int) -> None:
        mvhd_payload = struct.pack(">B3xIIII", 0, 0, 0, timescale, duration)
        mvhd = struct.pack(">I4s", len(mvhd_payload) + 8, b"mvhd") + mvhd_payload
        path.write_bytes(struct.pack(">I4s", len(mvhd) + 8, b"moov") + mvhd)

    def write_label(
        self,
        directory: Path,
        *,
        episode_id: int,
        success: bool,
        timestamp: float,
        label_value: str,
    ) -> None:
        payload = {
            "schema": "arx_operator_episode_label_v1",
            "episode_id": episode_id,
            "oopsie_episode_id": f"episode_{episode_id:06d}",
            "instruction": "move the tube",
            "human_label": int(success),
            "human_success": success,
            "episode_end_reason": "operator_success_enter" if success else "operator_label",
            "label_value": label_value,
            "labeled_at_unix_sec": timestamp,
        }
        path = directory / f"episode_{episode_id:06d}.label.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_latest_session_keeps_forward_episode_gaps(self):
        with tempfile.TemporaryDirectory() as root:
            label_dir = Path(root)
            self.write_label(label_dir, episode_id=1, success=False, timestamp=10, label_value="2")
            self.write_label(label_dir, episode_id=2, success=True, timestamp=20, label_value="1")
            self.write_label(label_dir, episode_id=10, success=True, timestamp=30, label_value="enter")
            self.write_label(label_dir, episode_id=11, success=False, timestamp=40, label_value="2")

            labels, warnings = load_labels(label_dir)
            session = select_latest_session(labels, gap_seconds=1800)

            self.assertEqual(warnings, [])
            self.assertEqual([label.episode_id for label in session], [1, 2, 10, 11])

    def test_latest_session_splits_on_episode_reset(self):
        with tempfile.TemporaryDirectory() as root:
            label_dir = Path(root)
            self.write_label(label_dir, episode_id=10, success=False, timestamp=10, label_value="2")
            self.write_label(label_dir, episode_id=11, success=True, timestamp=20, label_value="1")
            self.write_label(label_dir, episode_id=1, success=True, timestamp=30, label_value="enter")
            self.write_label(label_dir, episode_id=2, success=False, timestamp=40, label_value="2")

            labels, warnings = load_labels(label_dir)
            session = select_latest_session(labels, gap_seconds=1800)

            self.assertEqual(warnings, [])
            self.assertEqual([label.episode_id for label in session], [1, 2])

    def test_latest_session_splits_on_time_gap(self):
        with tempfile.TemporaryDirectory() as root:
            label_dir = Path(root)
            self.write_label(label_dir, episode_id=7, success=True, timestamp=10, label_value="1")
            self.write_label(label_dir, episode_id=8, success=False, timestamp=2000, label_value="2")

            labels, _ = load_labels(label_dir)
            session = select_latest_session(labels, gap_seconds=1800)

            self.assertEqual([label.episode_id for label in session], [8])

    def test_zero_time_gap_keeps_contiguous_episodes_together(self):
        with tempfile.TemporaryDirectory() as root:
            label_dir = Path(root)
            self.write_label(label_dir, episode_id=7, success=True, timestamp=10, label_value="1")
            self.write_label(label_dir, episode_id=8, success=False, timestamp=2000, label_value="2")

            labels, _ = load_labels(label_dir)
            session = select_latest_session(labels, gap_seconds=0)

            self.assertEqual([label.episode_id for label in session], [7, 8])

    def test_rolling_window_starts_only_when_window_is_full(self):
        with tempfile.TemporaryDirectory() as root:
            label_dir = Path(root)
            for episode_id, success in enumerate((True, False, True, True), start=20):
                self.write_label(
                    label_dir,
                    episode_id=episode_id,
                    success=success,
                    timestamp=float(episode_id),
                    label_value="1" if success else "2",
                )
            labels, _ = load_labels(label_dir)

            rates = rolling_success_rates(labels, window=3)

            self.assertEqual(rates, [None, None, 200.0 / 3.0, 200.0 / 3.0])

    def test_dashboard_summary_and_invalid_file_warning(self):
        with tempfile.TemporaryDirectory() as root:
            label_dir = Path(root)
            self.write_label(label_dir, episode_id=30, success=True, timestamp=30, label_value="enter")
            self.write_label(label_dir, episode_id=31, success=False, timestamp=31, label_value="2")
            (label_dir / "broken.label.json").write_text("not-json", encoding="utf-8")

            data = build_dashboard_data(
                label_dir,
                window=10,
                session_gap_seconds=1800,
            )

            self.assertEqual(data["session"]["count"], 2)
            self.assertEqual(data["summary"]["success"], 1)
            self.assertEqual(data["summary"]["failure"], 1)
            self.assertEqual(data["summary"]["success_rate"], 50.0)
            self.assertIsNone(data["summary"]["current_rolling_success_rate"])
            self.assertEqual(data["skipped_files"], 1)

    def test_successful_episode_lengths_come_from_main_video(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            label_dir = root_path / "labels"
            oopsie_dir = root_path / "oopsie"
            label_dir.mkdir()
            oopsie_dir.mkdir()
            self.write_label(label_dir, episode_id=1, success=True, timestamp=1, label_value="1")
            self.write_label(label_dir, episode_id=2, success=False, timestamp=2, label_value="2")
            self.write_mp4_duration(
                oopsie_dir / "episode_000001_main_image.mp4",
                timescale=30,
                duration=90,
            )

            data = build_dashboard_data(
                label_dir,
                window=10,
                session_gap_seconds=1800,
                oopsie_dir=oopsie_dir,
            )

            self.assertEqual(read_mp4_duration_seconds(oopsie_dir / "episode_000001_main_image.mp4"), 3.0)
            self.assertEqual(data["points"][0]["episode_length_seconds"], 3.0)
            self.assertIsNone(data["points"][1]["episode_length_seconds"])
            self.assertEqual(
                data["summary"]["successful_episode_lengths"],
                {"count": 1, "missing": 0, "mean_seconds": 3.0},
            )

    def test_parse_experiment_specs_supports_non_contiguous_episode_ids(self):
        specs = parse_experiment_specs(
            [
                ["VLAC reward", "103-123,454,460-461,512-597"],
                ["0/1 reward", "737-846"],
            ]
        )

        self.assertEqual(len(specs), 2)
        self.assertEqual(specs[0].name, "VLAC reward")
        self.assertEqual(len(specs[0].episode_ids), 110)
        self.assertIn(454, specs[0].episode_ids)
        self.assertNotIn(455, specs[0].episode_ids)
        self.assertEqual(len(specs[1].episode_ids), 110)

    def test_explicit_experiments_are_isolated_and_compared(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            label_dir = root_path / "labels"
            oopsie_dir = root_path / "oopsie"
            label_dir.mkdir()
            oopsie_dir.mkdir()
            outcomes = {
                1: True,
                2: True,
                3: False,  # Unrelated retry data between the two experiments.
                6: False,
                7: True,
            }
            for episode_id, success in outcomes.items():
                self.write_label(
                    label_dir,
                    episode_id=episode_id,
                    success=success,
                    timestamp=float(episode_id),
                    label_value="1" if success else "2",
                )
            for episode_id, duration in ((1, 3), (2, 5), (7, 2)):
                self.write_mp4_duration(
                    oopsie_dir / f"episode_{episode_id:06d}_main_image.mp4",
                    timescale=1,
                    duration=duration,
                )
            specs = (
                ExperimentSpec("VLAC reward", frozenset({1, 2}), "1-2"),
                ExperimentSpec("0/1 reward", frozenset({6, 7}), "6-7"),
            )

            data = build_dashboard_data(
                label_dir,
                window=2,
                session_gap_seconds=0,
                oopsie_dir=oopsie_dir,
                experiment_specs=specs,
            )

            self.assertEqual([item["session"]["count"] for item in data["experiments"]], [2, 2])
            self.assertEqual(
                [[point["episode_id"] for point in item["points"]] for item in data["experiments"]],
                [[1, 2], [6, 7]],
            )
            self.assertEqual(data["experiments"][0]["summary"]["current_rolling_success_rate"], 100.0)
            self.assertEqual(data["experiments"][1]["summary"]["current_rolling_success_rate"], 50.0)
            self.assertEqual(data["points"][0]["episode_id"], 6)
            self.assertEqual(data["comparison"]["success_count_delta"], -1)
            self.assertEqual(data["comparison"]["success_rate_delta_pp"], -50.0)
            self.assertEqual(data["comparison"]["mean_successful_episode_length_delta_seconds"], -2.0)
            self.assertTrue(data["task_consistent"])
            self.assertEqual(data["task_instructions"], ["move the tube"])

    def test_oopsie_readiness_separates_validated_and_excluded_labels(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            label_dir = root_path / "labels"
            oopsie_dir = root_path / "oopsie"
            label_dir.mkdir()
            oopsie_dir.mkdir()
            self.write_label(label_dir, episode_id=1, success=True, timestamp=1, label_value="1")
            self.write_label(label_dir, episode_id=2, success=False, timestamp=2, label_value="2")
            self.write_label(label_dir, episode_id=3, success=True, timestamp=3, label_value="enter")
            (oopsie_dir / "episode_000001.h5").touch()
            (oopsie_dir / "episode_000002.h5").touch()
            labels, _ = load_labels(label_dir)
            validation = {
                "total": 2,
                "passed": 2,
                "failed": 0,
                "episodes": [
                    {"episode": "episode_000001.h5", "passed": True},
                    {"episode": "episode_000002.h5", "passed": True},
                ],
            }

            result = summarize_oopsie_readiness(
                labels,
                oopsie_dir=oopsie_dir,
                validation=validation,
                validation_error=None,
                validation_returncode=0,
                config={
                    "credentials": {
                        "lab_id": "test-lab",
                        "hf_token": "masked",
                    }
                },
                config_error=None,
            )

            self.assertTrue(result["data_ready"])
            self.assertTrue(result["ready_to_upload"])
            self.assertEqual(result["validated_labels"]["count"], 2)
            self.assertEqual(result["validated_labels"]["success"], 1)
            self.assertEqual(result["validated_labels"]["failure"], 1)
            self.assertEqual(result["validated_labels"]["success_rate"], 50.0)
            self.assertEqual(
                [item["episode_id"] for item in result["excluded_labels"]],
                [3],
            )

    def test_valid_data_without_credentials_is_not_upload_ready(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            label_dir = root_path / "labels"
            oopsie_dir = root_path / "oopsie"
            label_dir.mkdir()
            oopsie_dir.mkdir()
            self.write_label(label_dir, episode_id=4, success=True, timestamp=4, label_value="1")
            (oopsie_dir / "episode_000004.h5").touch()
            labels, _ = load_labels(label_dir)

            result = summarize_oopsie_readiness(
                labels,
                oopsie_dir=oopsie_dir,
                validation={
                    "total": 1,
                    "passed": 1,
                    "failed": 0,
                    "episodes": [
                        {"episode": "episode_000004.h5", "passed": True},
                    ],
                },
                validation_error=None,
                validation_returncode=0,
                config={"credentials": {"lab_id": None, "hf_token": None}},
                config_error=None,
            )

            self.assertTrue(result["data_ready"])
            self.assertFalse(result["ready_to_upload"])
            self.assertEqual(result["status"], "credentials_required")


if __name__ == "__main__":
    unittest.main()
