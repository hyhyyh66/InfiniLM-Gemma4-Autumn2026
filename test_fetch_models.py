"""Exercise transfers without a live mirror or model files."""

import hashlib
import io
import tempfile
import unittest
from contextlib import ExitStack
from http.client import IncompleteRead
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fetch_models as fetch


class TransferTests(unittest.TestCase):
    data = b"0123456789"
    name = "sample.safetensors"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.state = self.root / ".transfer"
        self.state.mkdir()
        self.target = self.root / "gemma-4-E2B-it" / self.name
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.partial = self.state / f"E2B-{self.digest}.partial"
        self.journal = self.partial.with_suffix(".blocks")
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(fetch, "BLOCK", 4))
        stack.enter_context(patch.object(fetch, "log"))
        stack.enter_context(patch.object(fetch.time, "sleep"))
        stack.enter_context(
            patch.object(
                fetch.shutil, "disk_usage", return_value=SimpleNamespace(free=10**11)
            )
        )
        self.open = stack.enter_context(patch.object(fetch, "urlopen"))

    def transfer(self):
        fetch.download(self.root, "E2B", self.name, len(self.data), self.digest, 1)

    def reply(self, start, stop):
        stream = io.BytesIO(self.data[start:stop])
        stream.status = 206
        stream.headers = {"Content-Range": f"bytes {start}-{stop - 1}/{len(self.data)}"}
        return stream

    def test_resume_skips_recorded_blocks_and_verifies_final_file(self):
        self.partial.write_bytes(b"0123xxxx89")
        self.journal.write_text("0\n8\n")
        self.open.return_value = self.reply(4, 8)
        self.transfer()
        self.assertEqual(self.open.call_args.args[0].get_header("Range"), "bytes=4-7")
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertFalse(self.journal.exists())
        self.assertFalse(self.partial.exists())
        self.transfer()
        self.open.assert_called_once()

    def test_retry_after_short_and_incomplete_http_responses(self):
        short = self.reply(0, 4)
        short.truncate(2)
        self.open.side_effect = [
            short,
            IncompleteRead(b""),
            self.reply(2, 4),
            self.reply(4, 8),
            self.reply(8, 10),
        ]
        self.transfer()
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertEqual(
            [c.args[0].get_header("Range") for c in self.open.call_args_list],
            ["bytes=0-3", "bytes=2-3", "bytes=2-3", "bytes=4-7", "bytes=8-9"],
        )

    def test_bad_range_is_rejected_before_writing(self):
        self.open.return_value = self.reply(4, 8)
        with io.BytesIO() as out:
            with self.assertRaisesRegex(ValueError, "wrong range"):
                fetch.read_range("https://example.test/file", out, 4, 10)
            self.assertEqual(out.getvalue(), b"")

    def test_corrupt_partial_is_never_published(self):
        self.partial.write_bytes(b"xxxx456789")
        self.journal.write_text("0\n4\n8\n")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.transfer()
        self.assertFalse(self.target.exists())
        self.assertFalse(self.journal.exists())
        self.open.assert_not_called()

    def test_unexpected_existing_file_is_preserved(self):
        self.target.parent.mkdir()
        self.target.write_bytes(b"unexpected")
        with self.assertRaises(FileExistsError):
            self.transfer()
        self.assertEqual(self.target.read_bytes(), b"unexpected")
        self.open.assert_not_called()

    def test_git_blob_digest_for_small_files(self):
        self.partial.write_bytes(self.data)
        digest = hashlib.sha1(b"blob 10\x00" + self.data).hexdigest()
        self.assertTrue(fetch.valid(self.partial, 10, digest))
