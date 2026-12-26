import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

from verify import collect, read_shapes


def packed(data):
    raw = json.dumps(data).encode()
    return struct.pack("<Q", len(raw)) + raw


class HeaderTests(unittest.TestCase):
    def test_read_stops_before_data(self):
        header = packed(
            {"a": {"shape": [3, 4]}, "limit": {"shape": []}, "__metadata__": {}}
        )
        stream = io.BytesIO(header + b"payload")
        self.assertEqual(read_shapes(stream), {"a": [3, 4], "limit": []})
        self.assertEqual(stream.tell(), len(header))

    def test_invalid_headers(self):
        for raw in (
            packed({"bad": {"shape": [-1]}}),
            packed({"bad": {"shape": [True]}}),
            packed({"bad": {"shape": []}})[:-1],
            struct.pack("<Q", 1 << 40),
        ):
            with self.assertRaises(ValueError):
                read_shapes(io.BytesIO(raw))

    def test_shard_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            index = directory / "model.safetensors.index.json"
            files = {"x": "one.safetensors", "y": "two.safetensors"}
            index.write_text(json.dumps({"weight_map": files}))
            for key, name in files.items():
                (directory / name).write_bytes(packed({key: {"shape": [4]}}))
            self.assertEqual(collect(directory), {"x": [4], "y": [4]})
            (directory / files["y"]).write_bytes(packed({"x": {"shape": [4]}}))
            with self.assertRaisesRegex(ValueError, "duplicate or misplaced"):
                collect(directory)
            (directory / files["y"]).write_bytes(packed({}))
            with self.assertRaisesRegex(ValueError, "disagree"):
                collect(directory)
            index.write_text(json.dumps({"weight_map": {"x": "../bad.safetensors"}}))
            with self.assertRaisesRegex(ValueError, "invalid shard"):
                collect(directory)


if __name__ == "__main__":
    unittest.main()
