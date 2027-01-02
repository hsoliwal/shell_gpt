"""Offline chat-session publication contract, no provider calls."""

import json
import os
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from sgpt.handlers.chat_handler import ChatSession


class ChatPublicationTest(TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.session = ChatSession(3, self.root)
        self.file = self.root / "conversation"
        self.before = [
            {"role": "system", "content": "Plain"},
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "answer"},
        ]
        self.next = self.before + [
            {"role": "user", "content": "café"},
            {"role": "assistant", "content": "東京"},
        ]
        self.session._write(self.before, "conversation")
        self.saved = self.file.read_bytes()

    def test_failure_preserves_prior_complete_history(self) -> None:
        def failed_dump(value, stream):
            stream.write("[")
            stream.flush()
            if os.environ.get("M3_CHAT_TRACE") == "1":
                print(
                    "CHAT stage_failure previous_visible="
                    + str(self.file.read_bytes() == self.saved),
                    flush=True,
                )
            raise OSError("synthetic write failure")

        with patch.object(json, "dump", failed_dump):
            with self.assertRaisesRegex(OSError, "synthetic write failure"):
                self.session._write(self.next, "conversation")
        self.assertEqual(self.file.read_bytes(), self.saved)
        self.assertEqual(self.session._read("conversation"), self.before)
        self.assertEqual(list(self.root.iterdir()), [self.file])

    def test_new_history_failure_does_not_publish_partial(self) -> None:
        def failed_dump(value, stream):
            stream.write("[")
            raise OSError("synthetic write failure")

        with patch.object(json, "dump", failed_dump):
            with self.assertRaisesRegex(OSError, "synthetic write failure"):
                self.session._write(self.next, "new")
        self.assertFalse((self.root / "new").exists())
        self.assertEqual(list(self.root.iterdir()), [self.file])

    def test_interrupt_preserves_prior_history(self) -> None:
        def interrupted(value, stream):
            stream.write("[")
            stream.flush()
            raise KeyboardInterrupt()

        with patch.object(json, "dump", interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.session._write(self.next, "conversation")
        self.assertEqual(self.file.read_bytes(), self.saved)
        self.assertEqual(list(self.root.iterdir()), [self.file])

    def test_stage_is_private_until_success_and_not_listed(self) -> None:
        real = json.dump
        visible = []
        listed = []

        def observe(value, stream):
            stream.write("[")
            stream.flush()
            visible.append(self.file.read_bytes())
            listed.append(self.session.list())
            stream.seek(0)
            stream.truncate()
            return real(value, stream)

        with patch.object(json, "dump", observe):
            self.session._write(self.next, "conversation")
        self.assertEqual(visible, [self.saved])
        self.assertEqual(listed, [[self.file]])
        expected = self.next[:1] + self.next[-2:]
        self.assertEqual(self.session._read("conversation"), expected)
        self.assertEqual(self.file.read_bytes(), json.dumps(expected).encode("utf-8"))
        self.assertEqual(list(self.root.iterdir()), [self.file])

    def test_replace_failure_keeps_previous_and_cleans_stage(self) -> None:
        with patch.object(Path, "replace", side_effect=OSError("publication refused")):
            with self.assertRaisesRegex(OSError, "publication refused"):
                self.session._write(self.next, "conversation")
        self.assertEqual(self.file.read_bytes(), self.saved)
        self.assertEqual(list(self.root.iterdir()), [self.file])

    def test_retention_and_permission_bits(self) -> None:
        self.file.chmod(0o600)
        self.session._write(self.next, "conversation")
        self.assertEqual(
            self.session._read("conversation"), self.next[:1] + self.next[-2:]
        )
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(self.file.stat().st_mode) & 0o777, 0o600)

    def test_read_only_history_is_not_replaced(self) -> None:
        if os.name != "posix":
            self.skipTest("POSIX write permission control")
        self.file.chmod(0o400)
        try:
            if os.access(self.file, os.W_OK):
                self.skipTest("runner bypasses permission bits")
            with self.assertRaises(PermissionError):
                self.session._write(self.next, "conversation")
            self.assertEqual(self.file.read_bytes(), self.saved)
        finally:
            self.file.chmod(0o600)

    def test_prefix_named_regular_history_still_lists(self) -> None:
        self.session._write(self.before, ".chat-render-example")
        self.assertEqual(
            {p.name for p in self.session.list()}, {"conversation", ".chat-render-example"}
        )

    def test_observed_nonregular_destination_is_refused(self) -> None:
        target = self.root / "directory"
        target.mkdir()
        with self.assertRaises(OSError):
            self.session._write(self.next, "directory")
        self.assertTrue(target.is_dir())

    def test_observed_symlink_does_not_change_other_history(self) -> None:
        alias = self.root / "alias"
        try:
            alias.symlink_to(self.file)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(str(exc))
        with self.assertRaises(OSError):
            self.session._write(self.next, "alias")
        self.assertTrue(alias.is_symlink())
        self.assertEqual(self.file.read_bytes(), self.saved)

    def test_stream_completion_publishes_only_at_exhaustion(self) -> None:
        def provider(**kwargs):
            yield "new "
            yield "answer"

        stream = self.session(provider)(
            chat_id="conversation", messages=[{"role": "user", "content": "query"}]
        )
        self.assertEqual(next(stream), "new ")
        self.assertEqual(self.file.read_bytes(), self.saved)
        self.assertEqual(list(stream), ["answer"])
        self.assertEqual(
            self.session._read("conversation"),
            [
                self.before[0],
                {"role": "user", "content": "query"},
                {"role": "assistant", "content": "new answer"},
            ],
        )
