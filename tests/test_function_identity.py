"""Offline registry and dispatch contracts for the actual function loader."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sgpt import function as loader

# A synthetic Pydantic function that resolves module-local data through Python's
# actual registry. No external provider, command execution, or real tool calls.
FIXTURE = """
import sys
from pydantic import BaseModel

MARKER = {marker!r}

class Function(BaseModel):
    value: str

    @classmethod
    def execute(cls, value: str) -> str:
        return sys.modules[cls.__module__].MARKER + ":" + value

    @classmethod
    def openai_schema(cls):
        return {{
            "type": "function",
            "function": {{"name": {marker!r}, "parameters": cls.model_json_schema()}},
        }}
"""


class FunctionIdentityTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.folder = Path(self.home.name) / "tools.py"
        self.folder.mkdir()
        self.prefix = self.folder.as_posix().replace("/", ".") + "."
        self.addCleanup(self.clear_registry)

    def clear_registry(self):
        for name in list(sys.modules):
            if name.startswith(self.prefix):
                del sys.modules[name]

    def load(self, stem):
        path = self.folder / f"{stem}.py"
        path.write_text(FIXTURE.format(marker=stem), encoding="utf-8")
        return loader.Function(path.as_posix())

    def test_distinct_exact_stems(self):
        for stem in ("copy", "cop", "happy", "toolpy", "tool", "named.py", "ordinary"):
            with self.subTest(stem=stem):
                function = self.load(stem)
                actual = function.execute.__self__.__module__
                expected = self.prefix + stem
                print(f"LDD Function._read stem={stem!r} exact={actual == expected}")
                self.assertEqual(actual, expected)
                self.assertEqual(sys.modules[actual].MARKER, stem)

    def check_dispatch(self, first, second):
        functions = [self.load(first), self.load(second)]
        with patch.object(loader, "functions", functions):
            names = [s["function"]["name"] for s in loader.get_openai_schemas()]
            self.assertEqual(names, [first, second])
            for stem in (first, second):
                with self.subTest(stem=stem):
                    actual = loader.get_function(stem)("probe")
                    print(f"LDD get_function stem={stem!r} actual={actual!r}")
                    self.assertEqual(actual, f"{stem}:probe")

    def test_colliding_filename_dispatch(self):
        self.check_dispatch("tool", "toolpy")

    def test_reverse_load_order_dispatch(self):
        self.check_dispatch("toolpy", "tool")

    def test_noncolliding_dispatch_and_missing_name(self):
        self.check_dispatch("ordinary", "another")
        with patch.object(loader, "functions", []):
            with self.assertRaisesRegex(ValueError, "Function missing not found"):
                loader.get_function("missing")

    def test_schema_and_callable_still_bound_to_real_model(self):
        function = self.load("ordinary")
        schema = function.openai_schema["function"]
        self.assertEqual(schema["name"], "ordinary")
        self.assertEqual(schema["parameters"]["properties"]["value"]["type"], "string")
        self.assertEqual(function.execute("probe"), "ordinary:probe")
