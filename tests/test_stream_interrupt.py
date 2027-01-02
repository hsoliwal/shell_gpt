"""Cancellation must not masquerade as a successfully completed response."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from sgpt.handlers import handler
from sgpt.handlers.chat_handler import ChatHandler
from sgpt.handlers.default_handler import DefaultHandler
from sgpt.role import DefaultRoles, SystemRole


class Delta(dict):
    def __init__(self, content, tool_calls=None):
        super().__init__(tool_calls=tool_calls)
        self.content = content
        self.tool_calls = tool_calls


def chunk(content, reason=None, calls=None):
    return SimpleNamespace(choices=[
        SimpleNamespace(delta=Delta(content, calls), finish_reason=reason)
    ])


class Stream:
    def __init__(self, chunks, cancelled=False):
        self.chunks = iter(chunks)
        self.cancelled = cancelled
        self.closed = 0

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self.chunks)
        except StopIteration:
            if self.cancelled:
                raise KeyboardInterrupt()
            raise

    def close(self):
        self.closed += 1


class StreamInterruptTest(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name) / "cache"
        self.cache.mkdir()
        self.history = Path(folder.name) / "history"
        self.history.mkdir()
        for obj, name, value in (
            (handler.Handler.cache, "cache_path", self.cache),
            (handler.Handler.cache, "length", 1),
            (ChatHandler.chat_session, "storage_path", self.history),
            (handler, "additional_kwargs", {}),
        ):
            target = patch.object(obj, name, value)
            target.start()
            self.addCleanup(target.stop)
        self.role = SystemRole(DefaultRoles.DEFAULT.value, "You are ShellGPT\nPlain")

    def snapshot(self, folder):
        return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}

    def args(self, caching=True, functions=None):
        return dict(model="synthetic", temperature=0, top_p=1, caching=caching,
                    functions=functions, messages=[{"role": "user", "content": "probe"}])

    def observe(self, generator, expected_prefix, stream, label):
        seen = []
        cancelled = False
        try:
            for word in generator:
                seen.append(word)
        except KeyboardInterrupt:
            cancelled = True
        if os.getenv("M3_INTERRUPT_TRACE") == "1":
            print(f"LDD {label} words={len(seen)} cancelled={cancelled} "
                  f"closed={stream.closed} cache={len(self.snapshot(self.cache))} "
                  f"history={len(self.snapshot(self.history))}", flush=True)
        self.assertEqual("".join(seen), expected_prefix)
        self.assertTrue(cancelled, "cancellation appeared as successful EOF")
        self.assertEqual(stream.closed, 1)

    def test_enabled_cache_preserves_existing_entry_and_retries(self):
        prior = self.cache / ("a" * 32)
        prior.write_text("previous", encoding="utf-8")
        before = self.snapshot(self.cache)
        for lite in (False, True):
            for prefix in ("", "partial"):
                with self.subTest(lite=lite, prefix=prefix):
                    self.cache.mkdir(exist_ok=True)
                    for path in self.cache.iterdir():
                        path.unlink()
                    prior.write_text("previous", encoding="utf-8")
                    interrupted = Stream([chunk(prefix)] if prefix else [], True)
                    complete = Stream([chunk("complete", "stop")])
                    receiver = DefaultHandler(self.role, False)
                    with patch.object(handler, "use_litellm", lite), patch.object(
                        handler, "completion", side_effect=[interrupted, complete]
                    ) as provider:
                        # Preserve observations independently of the cancellation assertion.
                        stream = receiver.get_completion(**self.args())
                        try:
                            self.observe(stream, prefix, interrupted, "enabled")
                        finally:
                            self.assertEqual(self.snapshot(self.cache), before)
                        self.assertEqual(list(receiver.get_completion(**self.args())), ["complete"])
                        self.assertEqual(list(receiver.get_completion(**self.args())), ["complete"])
                        self.assertEqual(provider.call_count, 2)
                        self.assertEqual(list(self.snapshot(self.cache).values()), [b"complete"])

    def test_disabled_cache_cancellation_propagates(self):
        receiver = DefaultHandler(self.role, False)
        for lite in (False, True):
            with self.subTest(lite=lite):
                interrupted = Stream([chunk("partial")], True)
                with patch.object(handler, "use_litellm", lite), patch.object(
                    handler, "completion", return_value=interrupted
                ):
                    self.observe(receiver.get_completion(**self.args(False)),
                                 "partial", interrupted, "disabled")
                    self.assertEqual(self.snapshot(self.cache), {})

    def test_chat_turn_not_committed_on_interrupt(self):
        for existing in (False, True):
            for caching in (False, True):
                with self.subTest(existing=existing, caching=caching):
                    chat_id = f"chat-{int(existing)}-{int(caching)}"
                    if existing:
                        ChatHandler.chat_session._write([
                            {"role": "system", "content": self.role.role},
                            {"role": "user", "content": "old"},
                            {"role": "assistant", "content": "answer"},
                        ], chat_id)
                    before = self.snapshot(self.history)
                    # Use a named role to avoid lookup of the synthetic saved default.
                    with patch.object(SystemRole, "get", return_value=self.role):
                        receiver = ChatHandler(chat_id, self.role, False)
                    interrupted = Stream([chunk("partial")], True)
                    with patch.object(handler, "completion", return_value=interrupted):
                        args = self.args(caching)
                        args["messages"] = receiver.make_messages("probe")
                        try:
                            self.observe(receiver.get_completion(chat_id=chat_id, **args),
                                         "partial", interrupted, "chat")
                        finally:
                            self.assertEqual(self.snapshot(self.history), before)
                            self.assertEqual(self.snapshot(self.cache), {})
                    complete = Stream([chunk("complete", "stop")])
                    with patch.object(handler, "completion", return_value=complete):
                        args = self.args(False)
                        args["messages"] = receiver.make_messages("probe")
                        self.assertEqual(list(receiver.get_completion(chat_id=chat_id, **args)),
                                         ["complete"])
                    messages = ChatHandler.chat_session._read(chat_id)
                    self.assertEqual(messages[-2:], [
                        {"role": "user", "content": "probe"},
                        {"role": "assistant", "content": "complete"},
                    ])
                    self.assertEqual(len(messages), 5 if existing else 3)

    def test_shell_handler_never_returns_partial_command(self):
        role = SystemRole(DefaultRoles.SHELL.value, "Plain")
        for static in ("true", "false"):
            with self.subTest(disable_streaming=static):
                receiver = DefaultHandler(role, False)
                interrupted = Stream([chunk("partial command")], True)
                with patch.dict(os.environ, {"DISABLE_STREAMING": static}), patch.object(
                    handler, "completion", return_value=interrupted
                ), patch("sgpt.printer.secho"):
                    with self.assertRaises(KeyboardInterrupt):
                        receiver.handle(prompt="probe", model="synthetic",
                                        temperature=0, top_p=1, caching=True)
                self.assertEqual(interrupted.closed, 1)
                self.assertEqual(self.snapshot(self.cache), {})

    def test_recursive_tool_cancellation_closes_both_streams(self):
        for lite in (False, True):
            with self.subTest(lite=lite):
                tool = {"id": "synthetic-id", "function": {"name": "probe", "arguments": "{}"}}
                if not lite:
                    tool = SimpleNamespace(id=tool["id"], function=SimpleNamespace(**tool["function"]))
                outer = Stream([chunk("", "tool_calls", [tool])])
                inner = Stream([chunk("partial")], True)
                receiver = DefaultHandler(self.role, False)
                with patch.object(handler, "use_litellm", lite), patch.object(
                    handler, "completion", side_effect=[outer, inner]
                ), patch.object(handler, "get_function", return_value=lambda: "synthetic"):
                    cancelled = False
                    seen = []
                    try:
                        for word in receiver.get_completion(**self.args(
                            True, [{"type": "function", "function": {"name": "probe"}}]
                        )):
                            seen.append(word)
                    except KeyboardInterrupt:
                        cancelled = True
                    if os.getenv("M3_INTERRUPT_TRACE") == "1":
                        print(f"LDD recursive lite={lite} cancelled={cancelled} "
                              f"outer_closed={outer.closed} inner_closed={inner.closed} "
                              f"cache={len(self.snapshot(self.cache))}", flush=True)
                    self.assertTrue("".join(seen).endswith("partial"))
                    self.assertTrue(cancelled)
                    self.assertEqual((outer.closed, inner.closed), (1, 1))
                    self.assertEqual(self.snapshot(self.cache), {})
