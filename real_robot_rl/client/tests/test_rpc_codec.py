"""Default pickle compatibility and optional MessagePack validation tests."""

import unittest
from unittest.mock import patch

import msgpack
import numpy as np

from rpc_codec import decode_message, encode_message
from vlac_arx_singlearm_robot_service import parse_args


class RpcCodecTests(unittest.TestCase):
    def test_msgpack_round_trip_preserves_numpy_arrays(self):
        value = {
            "method": "chunk_step",
            "kwargs": {
                "action_chunk": np.arange(21, dtype=np.float32).reshape(3, 7),
                "enabled": np.bool_(True),
            },
        }

        decoded = decode_message(
            encode_message(value, codec="msgpack"),
            codec="msgpack",
        )

        self.assertEqual(decoded["method"], "chunk_step")
        self.assertIs(decoded["kwargs"]["enabled"], True)
        np.testing.assert_array_equal(
            decoded["kwargs"]["action_chunk"],
            value["kwargs"]["action_chunk"],
        )

    def test_msgpack_rejects_object_arrays(self):
        with self.assertRaisesRegex(TypeError, "Unsupported ndarray dtype"):
            encode_message(
                {"value": np.asarray([object()], dtype=object)},
                codec="msgpack",
            )

    def test_msgpack_rejects_malformed_array_payload(self):
        payload = msgpack.packb(
            {
                "__arx_ndarray__": True,
                "dtype": "<f4",
                "shape": [2],
                "data": b"short",
            },
            use_bin_type=True,
        )

        with self.assertRaisesRegex(ValueError, "byte length mismatch"):
            decode_message(payload, codec="msgpack")

    def test_msgpack_rejects_invalid_array_dtype(self):
        payload = msgpack.packb(
            {
                "__arx_ndarray__": True,
                "dtype": "not-a-dtype",
                "shape": [1],
                "data": b"x",
            },
            use_bin_type=True,
        )

        with self.assertRaisesRegex(ValueError, "Malformed RPC ndarray dtype"):
            decode_message(payload, codec="msgpack")

    def test_msgpack_rejects_non_string_mapping_keys(self):
        payload = msgpack.packb({1: "value"}, use_bin_type=True)

        with self.assertRaises(ValueError):
            decode_message(payload, codec="msgpack")

    def test_message_size_is_bounded_before_decode(self):
        with self.assertRaisesRegex(ValueError, "maximum is 4"):
            decode_message(b"12345", max_message_bytes=4)

    def test_default_pickle_round_trip_matches_vlarlkit(self):
        value = {"method": "health", "kwargs": {}}

        self.assertEqual(decode_message(encode_message(value)), value)


class RpcCliTests(unittest.TestCase):
    def test_cli_defaults_to_vlarlkit_codec(self):
        with patch("sys.argv", ["vlac_arx_singlearm_robot_service.py"]):
            args = parse_args()

        self.assertEqual(args.bind_host, "127.0.0.1")
        self.assertEqual(args.instruction_http_host, "127.0.0.1")
        self.assertEqual(args.rpc_codec, "pickle")
        self.assertNotIn("allow_unsafe_pickle", vars(args))


if __name__ == "__main__":
    unittest.main()
