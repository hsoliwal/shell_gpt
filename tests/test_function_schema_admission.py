"""Constructor admission must preserve the registry if schema extraction fails."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sgpt import function as loader

TEMPLATE = """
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
        {schema_body}
"""

GOOD = (
    'return {"type": "function", "function": {"name": "sample",'
    ' "parameters": cls.model_json_schema()}}'
)


class FunctionSchemaAdmissionTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.path = Path(self.home.name) / "schema_sample.py"
        self.name = self.path.as_posix().replace("/", ".").removesuffix(".py")
        self.addCleanup(sys.modules.pop, self.name, None)

    def write(self, marker, statement=GOOD):
        self.path.write_text(
            TEMPLATE.format(marker=marker, schema_body=statement), encoding="utf-8"
        )

    def construct(self):
        return loader.Function(self.path.as_posix())

    def reject(self, marker, statement, error, message):
        self.write(marker, statement)
        with self.assertRaisesRegex(error, message):
            self.construct()

    def test_failed_schema_does_not_publish_fresh_module(self):
        for statement, error, message in (
            ("raise RuntimeError('schema fixture')", RuntimeError, "schema fixture"),
            ("raise KeyboardInterrupt('schema cancel')", KeyboardInterrupt, "schema cancel"),
            ("return {}", KeyError, "function"),
            ('return {"function": {}}', KeyError, "name"),
            ("return None", TypeError, "subscriptable"),
        ):
            with self.subTest(statement=statement):
                sys.modules.pop(self.name, None)
                self.reject("rejected", statement, error, message)
                present = self.name in sys.modules
                print(f"LDD Function.__init__ schema={message} registry_present={present}")
                self.assertFalse(present)

    def test_failed_schema_reload_retains_previous_dispatch(self):
        for statement, error, message in (
            ("raise RuntimeError('schema fixture')", RuntimeError, "schema fixture"),
            ('return {"function": {}}', KeyError, "name"),
        ):
            with self.subTest(error=error.__name__):
                self.write("original")
                previous_function = self.construct()
                previous_module = sys.modules[self.name]
                self.reject("rejected-reload", statement, error, message)
                restored = sys.modules.get(self.name) is previous_module
                with patch.object(loader, "functions", [previous_function]):
                    output = loader.get_function("sample")("probe")
                print(f"LDD Function.__init__ reload={message} restored={restored} "
                      f"dispatch={output!r}")
                self.assertTrue(restored)
                self.assertEqual(output, "original:probe")

    def test_constructor_restores_existing_none_registry_value(self):
        sys.modules[self.name] = None
        self.reject("rejected", "return {}", KeyError, "function")
        self.assertIn(self.name, sys.modules)
        self.assertIsNone(sys.modules[self.name])

    def test_successful_constructor_keeps_schema_and_dispatch(self):
        self.write("accepted")
        function = self.construct()
        self.assertEqual(function.name, "sample")
        self.assertEqual(
            function.openai_schema["function"]["parameters"]["properties"]["value"]["type"],
            "string",
        )
        self.assertEqual(function.execute("probe"), "accepted:probe")
        self.assertEqual(sys.modules[self.name].MARKER, "accepted")

    def test_read_contract_does_not_evaluate_schema(self):
        # _read remains a structural qualification boundary, not a schema call.
        self.write("structural", "raise RuntimeError('not called by read')")
        module = loader.Function._read(self.path.as_posix())
        self.assertIs(sys.modules[self.name], module)
        self.assertEqual(module.MARKER, "structural")
        with self.assertRaisesRegex(RuntimeError, "not called by read"):
            module.Function.openai_schema()
