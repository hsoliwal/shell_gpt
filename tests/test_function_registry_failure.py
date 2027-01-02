"""Failed module reads must not publish partial registry entries."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sgpt import function as loader

VALID = """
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
            "function": {{"name": "sample", "parameters": cls.model_json_schema()}},
        }}
"""


class FunctionRegistryFailureTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.path = Path(self.home.name) / "sample.py"
        self.name = self.path.as_posix().replace("/", ".").removesuffix(".py")
        self.addCleanup(sys.modules.pop, self.name, None)

    def write(self, source):
        self.path.write_text(source, encoding="utf-8")

    def check_rejected(self, source, error, message):
        self.write(source)
        with self.assertRaisesRegex(error, message):
            loader.Function._read(self.path.as_posix())

    def test_missing_registry_entry_after_execution_failure(self):
        for source, error, message in (
            ("MARKER = 'partial'\nraise RuntimeError('fixture failure')\n",
             RuntimeError, "fixture failure"),
            ("MARKER = 'partial'\nraise KeyboardInterrupt('fixture cancel')\n",
             KeyboardInterrupt, "fixture cancel"),
        ):
            with self.subTest(error=error.__name__):
                sys.modules.pop(self.name, None)
                self.check_rejected(source, error, message)
                present = self.name in sys.modules
                print(f"LDD Function._read exception={error.__name__} registry_present={present}")
                self.assertFalse(present)

    def test_missing_registry_entry_after_validation_failure(self):
        for source, error, message in (
            ("MARKER = 'missing class'\n", AttributeError, "Function"),
            ("class Function: pass\n", TypeError, "subclass"),
            ("from pydantic import BaseModel\nclass Function(BaseModel): pass\n",
             TypeError, "execute"),
            ("from pydantic import BaseModel\nclass Function(BaseModel):\n"
             "    @classmethod\n    def execute(cls, value): return value\n",
             TypeError, "openai_schema"),
        ):
            with self.subTest(message=message):
                sys.modules.pop(self.name, None)
                self.check_rejected(source, error, message)
                present = self.name in sys.modules
                print(f"LDD Function._read validation={message} registry_present={present}")
                self.assertFalse(present)

    def test_failed_reload_restores_previous_dispatch(self):
        for source, error, message in (
            ("MARKER = 'partial'\nraise RuntimeError('fixture failure')\n",
             RuntimeError, "fixture failure"),
            ("MARKER = 'invalid'\nclass Function: pass\n", TypeError, "subclass"),
        ):
            with self.subTest(error=error.__name__):
                self.write(VALID.format(marker="original"))
                function = loader.Function(self.path.as_posix())
                previous = sys.modules[self.name]
                self.check_rejected(source, error, message)
                restored = sys.modules.get(self.name) is previous
                with patch.object(loader, "functions", [function]):
                    actual = loader.get_function("sample")("probe")
                print(f"LDD Function._read reload={error.__name__} "
                      f"restored={restored} dispatch={actual!r}")
                self.assertTrue(restored)
                self.assertEqual(actual, "original:probe")

    def test_existing_none_registry_value_is_restored(self):
        # A preexisting Python import sentinel is distinct from absent state.
        sys.modules[self.name] = None
        self.check_rejected("raise RuntimeError('fixture failure')\n",
                            RuntimeError, "fixture failure")
        self.assertIn(self.name, sys.modules)
        self.assertIsNone(sys.modules[self.name])

    def test_successful_reload_publishes_new_module(self):
        self.write(VALID.format(marker="first"))
        first = loader.Function(self.path.as_posix())
        previous = sys.modules[self.name]
        self.assertEqual(first.execute("probe"), "first:probe")
        self.write(VALID.format(marker="second-longer"))
        second = loader.Function(self.path.as_posix())
        self.assertIsNot(sys.modules[self.name], previous)
        self.assertEqual(second.execute("probe"), "second-longer:probe")
        self.assertEqual(second.openai_schema["function"]["name"], "sample")
