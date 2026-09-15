"""Atomic operator-label persistence tests; all output is temporary."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from operator_episode_control import OperatorLabelStore


class OperatorLabelStoreTests(unittest.TestCase):
    def make_store(self, root: str) -> OperatorLabelStore:
        return OperatorLabelStore(
            robot_id="arx left/table",
            oopsie_output_dir=str(Path(root) / "oopsie_rollouts"),
        )

    def persist(self, store: OperatorLabelStore, *, success: bool, value: str):
        return store.persist(
            episode_id=12,
            instruction="move the tube",
            success=success,
            end_reason="operator_success_enter" if value == "enter" else "operator_label",
            label_value=value,
            finalize_reason="operator_success" if value == "enter" else "max_episode_steps",
        )

    def test_publishes_a_sibling_recovery_label_atomically(self):
        with tempfile.TemporaryDirectory() as root:
            label = self.persist(self.make_store(root), success=True, value="enter")

            path = Path(label.path)
            self.assertEqual(path.parent.name, "oopsie_rollouts_operator_labels")
            self.assertFalse((Path(root) / "oopsie_rollouts").exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["episode_id"], 12)
            self.assertEqual(payload["human_label"], 1)
            self.assertEqual(payload["source"], "human")
            self.assertEqual(list(path.parent.glob(".*.tmp")), [])

    def test_same_label_is_idempotent_and_conflict_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            store = self.make_store(root)
            first = self.persist(store, success=False, value="2")
            original = Path(first.path).read_bytes()

            second = self.persist(store, success=False, value="2")
            self.assertEqual(second.path, first.path)
            self.assertEqual(Path(first.path).read_bytes(), original)

            with self.assertRaisesRegex(RuntimeError, "conflicting operator label"):
                self.persist(store, success=True, value="1")
            self.assertEqual(Path(first.path).read_bytes(), original)

    def test_publish_failure_leaves_no_label_or_temp_file(self):
        with tempfile.TemporaryDirectory() as root:
            store = self.make_store(root)
            with (
                patch(
                    "operator_episode_control.os.replace",
                    side_effect=OSError("disk failure"),
                ),
                self.assertRaisesRegex(RuntimeError, "Failed to persist operator label"),
            ):
                self.persist(store, success=False, value="2")

            label_dir = Path(root) / "oopsie_rollouts_operator_labels"
            self.assertEqual(list(label_dir.glob("*.label.json")), [])
            self.assertEqual(list(label_dir.glob(".*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
