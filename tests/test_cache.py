"""Offline completion-cache contract tests; never import an API client."""

import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, Generator
from unittest.mock import patch

# Load the actual standard-library-only owner without sgpt.__init__ importing
# the CLI, requesting API configuration or initializing a live provider.
SPEC = importlib.util.spec_from_file_location(
    "sgpt_cache_under_test", Path(__file__).resolve().parents[1] / "sgpt/cache.py"
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("cannot load the cache owner")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
Cache = MODULE.Cache


def legacy_key(prompt: str, caching: bool) -> str:
    """Original lookup format, including the caching flag and argument order."""
    return hashlib.md5(
        json.dumps(((prompt,), {"caching": caching})).encode("utf-8")
    ).hexdigest()


class CacheContractTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)
        self.cache = Cache(2, self.path)
        self.calls: list[tuple[str, dict[str, Any]]] = []

        def completion(
            _handler: object, prompt: str, **kwargs: Any
        ) -> Generator[str, None, None]:
            self.calls.append((prompt, kwargs))
            yield prompt
            yield " café"

        self.complete = self.cache(completion)
        self.handler = object()

    def snapshot(self) -> dict[str, tuple[bytes, int]]:
        return {
            p.name: (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(self.path.iterdir())
        }

    def trace(self, phase: str) -> None:
        if os.environ.get("M3_CACHE_TRACE") == "1":
            print(
                f"CACHE case={self._testMethodName} phase={phase} "
                f"provider_calls={len(self.calls)} entries={len(self.snapshot())}",
                flush=True,
            )

    def collect(self, prompt: str, caching: bool, **kwargs: Any) -> list[str]:
        self.trace("entry")
        try:
            return list(self.complete(self.handler, prompt, caching=caching, **kwargs))
        finally:
            self.trace("exit")

    def test_bypass_never_creates_entry(self) -> None:
        self.assertEqual(["fresh", " café"], self.collect("fresh", False))
        self.assertEqual([("fresh", {})], self.calls)
        self.assertEqual({}, self.snapshot())

    def test_bypass_never_overwrites_existing_entry(self) -> None:
        file = self.path / legacy_key("same", False)
        file.write_bytes(b"existing")
        before = self.snapshot()
        self.assertEqual(["same", " café"], self.collect("same", False))
        self.assertEqual([("same", {})], self.calls)
        self.assertEqual(before, self.snapshot())

    def test_bypass_does_not_evict_existing_entries(self) -> None:
        for i, prompt in enumerate(("first", "second")):
            file = self.path / legacy_key(prompt, True)
            file.write_text(prompt, encoding="utf-8")
            os.utime(file, (100 + i, 100 + i))
        before = self.snapshot()
        self.assertEqual(["third", " café"], self.collect("third", False))
        self.assertEqual(before, self.snapshot())

    def test_bypass_does_not_serialize_unused_key(self) -> None:
        opaque = object()
        self.assertEqual(
            ["opaque", " café"], self.collect("opaque", False, opaque=opaque)
        )
        self.assertEqual([("opaque", {"opaque": opaque})], self.calls)
        self.assertEqual({}, self.snapshot())

    def test_bypass_preserves_partial_stream_and_exception(self) -> None:
        events: list[str] = []

        def interrupted(_handler: object) -> Generator[str, None, None]:
            try:
                events.append("enter")
                yield "first"
                raise RuntimeError("synthetic interruption")
            finally:
                events.append("exit")

        wrapped = self.cache(interrupted)
        stream = wrapped(self.handler, caching=False)
        self.assertEqual("first", next(stream))
        self.assertEqual(["enter"], events)
        with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
            next(stream)
        self.assertEqual(["enter", "exit"], events)
        self.assertEqual({}, self.snapshot())

        second = wrapped(self.handler, caching=False)
        self.assertEqual("first", next(second))
        second.close()
        self.assertEqual(["enter", "exit", "enter", "exit"], events)
        self.assertEqual({}, self.snapshot())

    def test_hit_decodes_utf8_even_with_legacy_default(self) -> None:
        file = self.path / legacy_key("prior", True)
        expected = "café 東京"
        file.write_bytes(expected.encode("utf-8"))
        before = self.snapshot()
        read = Path.read_text

        def legacy_read(path: Path, encoding: str | None = None) -> str:
            return read(path, encoding=encoding or "latin-1")

        with patch.object(Path, "read_text", legacy_read):
            self.assertEqual([expected], self.collect("prior", True))
        self.assertEqual([], self.calls)
        self.assertEqual(before, self.snapshot())

    def test_enabled_reads_legacy_key(self) -> None:
        file = self.path / legacy_key("old", True)
        file.write_bytes(b"prior")
        before = self.snapshot()
        self.assertEqual(["prior"], self.collect("old", True))
        self.assertEqual([], self.calls)
        self.assertEqual(before, self.snapshot())

    def test_enabled_preserves_utf8_and_stream_hit(self) -> None:
        self.assertEqual(["fresh", " café"], self.collect("fresh", True))
        file = self.path / legacy_key("fresh", True)
        self.assertEqual("fresh café".encode("utf-8"), file.read_bytes())
        self.assertEqual(["fresh café"], self.collect("fresh", True))
        self.assertEqual([("fresh", {})], self.calls)

    def test_enabled_does_not_store_function_call(self) -> None:
        self.assertEqual(["@FunctionCall", " café"], self.collect("@FunctionCall", True))
        self.assertEqual({}, self.snapshot())

    def test_enabled_retains_existing_eviction_policy(self) -> None:
        for i, prompt in enumerate(("first", "second")):
            file = self.path / legacy_key(prompt, True)
            file.write_text(prompt, encoding="utf-8")
            os.utime(file, (100 + i, 100 + i))
        self.collect("third", True)
        self.assertEqual(
            {legacy_key("second", True), legacy_key("third", True)},
            set(self.snapshot()),
        )

    def test_enabled_failed_stream_does_not_store_partial(self) -> None:
        def interrupted(_handler: object) -> Generator[str, None, None]:
            yield "partial"
            raise RuntimeError("synthetic failure")

        stream = self.cache(interrupted)(self.handler, caching=True)
        self.assertEqual("partial", next(stream))
        with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
            next(stream)
        self.assertEqual({}, self.snapshot())


if __name__ == "__main__":
    unittest.main()
