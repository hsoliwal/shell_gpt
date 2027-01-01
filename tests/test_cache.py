"""Offline completion-cache contract tests; never import an API client."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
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
                f"provider_calls={len(self.calls)} entries={len(list(self.path.iterdir()))}",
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

    def test_evicted_after_hit_check_is_a_miss(self) -> None:
        file = self.path / legacy_key("prior", True)
        file.write_bytes(b"old")
        real_read = Path.read_text

        def evicted(path, *args, **kwargs):
            self.assertEqual(file, path)
            self.assertTrue(path.exists())
            path.unlink()
            self.trace("evicted-before-read")
            return real_read(path, *args, **kwargs)

        with patch.object(Path, "read_text", evicted):
            self.assertEqual(["prior", " café"], self.collect("prior", True))
        self.assertEqual([("prior", {})], self.calls)
        self.assertEqual("prior café", file.read_text(encoding="utf-8"))
        self.assertEqual(["prior café"], self.collect("prior", True))
        self.assertEqual([("prior", {})], self.calls)

    def test_hit_permission_error_is_not_a_miss(self) -> None:
        file = self.path / legacy_key("prior", True)
        file.write_bytes(b"old")
        with patch.object(Path, "read_text", side_effect=PermissionError("denied")):
            with self.assertRaisesRegex(PermissionError, "denied"):
                self.collect("prior", True)
        self.assertEqual([], self.calls)
        self.assertEqual(b"old", file.read_bytes())

    def test_hit_corrupt_utf8_is_not_a_miss(self) -> None:
        file = self.path / legacy_key("prior", True)
        file.write_bytes(bytes([255]))
        with self.assertRaises(UnicodeDecodeError):
            self.collect("prior", True)
        self.assertEqual([], self.calls)
        self.assertEqual(bytes([255]), file.read_bytes())

    def test_hit_consumer_exception_is_not_a_miss(self) -> None:
        file = self.path / legacy_key("prior", True)
        file.write_bytes(b"old")
        stream = self.complete(self.handler, "prior", caching=True)
        self.assertEqual("old", next(stream))
        with self.assertRaisesRegex(FileNotFoundError, "consumer"):
            stream.throw(FileNotFoundError("consumer"))
        self.assertEqual([], self.calls)
        self.assertEqual(b"old", file.read_bytes())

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


    def test_utf8_hit_in_non_utf8_process(self) -> None:
        file = self.path / legacy_key("old", True)
        file.write_bytes("café 日本語".encode("utf-8"))
        # Exercise the actual owner in a fresh process, not a mocked decoder.
        code = """
import importlib.util, pathlib, sys
spec = importlib.util.spec_from_file_location("cache", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
def unexpected(*args, **kwargs):
    raise RuntimeError("cache miss")
    yield ""
out = list(module.Cache(2, pathlib.Path(sys.argv[2]))(unexpected)(object(), "old", caching=True))
sys.stdout.buffer.write(out[0].encode("utf-8"))
"""
        env = dict(os.environ, LC_ALL="C", PYTHONUTF8="0",
                   PYTHONCOERCECLOCALE="0", PYTHONIOENCODING="utf-8")
        proc = subprocess.run([sys.executable, "-B", "-c", code,
                               str(SPEC.origin), str(self.path)],
                              env=env, capture_output=True)
        self.assertEqual(0, proc.returncode, proc.stderr.decode("utf-8", "replace"))
        self.assertEqual("café 日本語".encode("utf-8"), proc.stdout)

    def test_eviction_only_counts_regular_legacy_keys(self) -> None:
        witness = self.path / "independent.txt"
        witness.write_bytes(b"keep independent data")
        os.utime(witness, (1, 1))
        for i, prompt in enumerate(("first", "second")):
            file = self.path / legacy_key(prompt, True)
            file.write_text(prompt, encoding="utf-8")
            os.utime(file, (100 + i, 100 + i))
        self.collect("third", True)
        self.assertTrue(witness.is_file(), "unowned file was deleted")
        self.assertEqual(b"keep independent data", witness.read_bytes())
        self.assertEqual({witness.name, legacy_key("second", True),
                          legacy_key("third", True)}, set(self.snapshot()))

    def make_alias(self, path: Path, victim: Path) -> None:
        try:
            path.symlink_to(victim)
        except (OSError, NotImplementedError) as exc:
            self.skipTest("symlinks unavailable: " + str(exc))

    def test_eviction_ignores_digest_directory_alias_and_other_stage(self) -> None:
        directory = self.path / legacy_key("directory", True)
        directory.mkdir()
        (directory / "witness").write_bytes(b"directory data")
        victim = self.path / "unrelated"
        victim.write_bytes(b"independent")
        alias = self.path / legacy_key("alias", True)
        self.make_alias(alias, victim)
        dangling = self.path / legacy_key("dangling", True)
        self.make_alias(dangling, self.path / "absent")
        other_stage = self.path / ".cache-render-other"
        other_stage.mkdir()
        (other_stage / "output").write_bytes(b"other in-flight output")
        for i, prompt in enumerate(("first", "second")):
            file = self.path / legacy_key(prompt, True)
            file.write_text(prompt, encoding="utf-8")
            os.utime(file, (100 + i, 100 + i))
        self.collect("third", True)
        self.assertEqual(b"directory data", (directory / "witness").read_bytes())
        self.assertTrue(alias.is_symlink())
        self.assertTrue(dangling.is_symlink())
        self.assertEqual(b"independent", victim.read_bytes())
        self.assertEqual(b"other in-flight output", (other_stage / "output").read_bytes())
        self.assertFalse((self.path / legacy_key("first", True)).exists())
        self.assertTrue((self.path / legacy_key("second", True)).is_file())
        self.assertTrue((self.path / legacy_key("third", True)).is_file())

    def test_failed_publish_preserves_competing_complete_entry(self) -> None:
        final = self.path / legacy_key("fresh", True)
        original_write = Path.write_text
        def fault(path, text, *args, **kwargs):
            final.write_bytes(b"other complete")
            path.write_bytes(b"partial")
            if os.environ.get("M3_CACHE_TRACE") == "1":
                print("CACHE phase=injected_write_failure final_is_write_path=" + str(path == final), flush=True)
            raise OSError("synthetic write failure")
        with patch.object(Path, "write_text", fault):
            with self.assertRaisesRegex(OSError, "synthetic write failure"):
                self.collect("fresh", True)
        self.assertEqual(b"other complete", final.read_bytes())
        self.assertEqual({final.name}, set(self.snapshot()))
        self.assertIs(Path.write_text, original_write)

    def test_success_publishes_only_after_complete_write(self) -> None:
        final = self.path / legacy_key("fresh", True)
        original_write = Path.write_text
        observed = []
        def during_write(path, text, *args, **kwargs):
            path.write_bytes(b"partial")
            observed.append(final.exists())
            if os.environ.get("M3_CACHE_TRACE") == "1":
                print("CACHE phase=partial_write visible=" + str(observed[-1]), flush=True)
            return original_write(path, text, *args, **kwargs)
        with patch.object(Path, "write_text", during_write):
            self.assertEqual(["fresh", " café"], self.collect("fresh", True))
        self.assertEqual([False], observed)
        self.assertEqual("fresh café".encode("utf-8"), final.read_bytes())
        self.assertEqual({final.name}, set(self.snapshot()))

    def test_late_alias_is_not_followed(self) -> None:
        final = self.path / legacy_key("fresh", True)
        victim = self.path / "independent"
        victim.write_bytes(b"independent")
        def completion(_handler, prompt, **kwargs):
            yield prompt
            self.make_alias(final, victim)
        with self.assertRaises(OSError):
            list(self.cache(completion)(self.handler, "fresh", caching=True))
        self.assertTrue(final.is_symlink())
        self.assertEqual(b"independent", victim.read_bytes())
        self.assertEqual({final.name, victim.name}, {p.name for p in self.path.iterdir()})

    def test_existing_alias_is_not_a_cache_hit(self) -> None:
        final = self.path / legacy_key("fresh", True)
        victim = self.path / "independent"
        victim.write_bytes(b"independent")
        self.make_alias(final, victim)
        with self.assertRaises(OSError):
            self.collect("fresh", True)
        self.assertEqual([], self.calls)
        self.assertEqual(b"independent", victim.read_bytes())

    def test_exact_rename_refuses_directory_at_publish_entry(self) -> None:
        final = self.path / legacy_key("fresh", True)
        original_replace = Path.replace
        def install_directory(path, target):
            final.mkdir()
            (final / "witness").write_bytes(b"independent directory")
            if os.environ.get("M3_CACHE_TRACE") == "1":
                print("CACHE phase=publisher_entry destination_is_directory=True", flush=True)
            return original_replace(path, target)
        with patch.object(Path, "replace", install_directory):
            with self.assertRaises(OSError):
                self.collect("fresh", True)
        self.assertEqual(b"independent directory", (final / "witness").read_bytes())
        self.assertEqual(["witness"], [p.name for p in final.iterdir()])
        self.assertEqual({final.name}, {p.name for p in self.path.iterdir()})


if __name__ == "__main__":
    unittest.main()
