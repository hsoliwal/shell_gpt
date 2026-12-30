"""Exercise the real configuration bootstrap in an isolated synthetic home."""
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from click import UsageError

SOURCE = Path(__file__).resolve().parents[1] / "sgpt" / "config.py"


class ConfigBindingTest(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.path = Path(home.name) / ".config" / "shell_gpt" / ".sgptrc"
        env = patch.dict(
            os.environ,
            {
                "HOME": home.name,
                "USERPROFILE": home.name,
                "OPENAI_API_KEY": "synthetic-offline-key",
            },
            clear=True,
        )
        env.start()
        self.addCleanup(env.stop)

    def launch(self):
        cfg = runpy.run_path(str(SOURCE))["cfg"]
        self.assertEqual(cfg.config_path, self.path)
        self.assertNotIn("OPENAI_API_KEY=", self.path.read_text(encoding="utf-8"))
        return cfg

    def stored(self, cfg, key, expected):
        # Reload the actual file, without live environment masking the value.
        os.environ.pop(key, None)
        actual = type(cfg)(cfg.config_path).get(key)
        print(f"LDD {self._testMethodName} Config._read key={key} actual={actual}")
        self.assertEqual(actual, expected)

    def test_independent_cache_lengths(self):
        os.environ.update(CACHE_LENGTH="7", CHAT_CACHE_LENGTH="19")
        cfg = self.launch()
        self.assertEqual(cfg.get("CACHE_LENGTH"), "7")
        self.stored(cfg, "CHAT_CACHE_LENGTH", "19")
        self.stored(cfg, "CACHE_LENGTH", "7")

    def test_chat_only_does_not_change_request_cache(self):
        os.environ["CHAT_CACHE_LENGTH"] = "19"
        self.stored(self.launch(), "CACHE_LENGTH", "100")

    def test_zero_request_cache_is_persisted(self):
        os.environ["CACHE_LENGTH"] = "0"
        self.stored(self.launch(), "CACHE_LENGTH", "0")

    def test_shell_interaction_false_persists(self):
        os.environ["SHELL_INTERACTION"] = "false"
        cfg = self.launch()
        self.assertEqual(cfg.get("SHELL_INTERACTION"), "false")
        self.stored(cfg, "SHELL_INTERACTION", "false")

    def test_canonical_shell_key_not_whitespace_alias(self):
        os.environ.update({"SHELL_INTERACTION": "false", "SHELL_INTERACTION ": "true"})
        self.stored(self.launch(), "SHELL_INTERACTION", "false")

    def test_missing_keys_backfill_without_replacing_explicit_values(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            "CHAT_CACHE_LENGTH=37\nSAMPLE_SETTING=kept\n", encoding="utf-8"
        )
        os.environ.update(
            CACHE_LENGTH="7", CHAT_CACHE_LENGTH="19", SHELL_INTERACTION="false"
        )
        cfg = self.launch()
        self.stored(cfg, "CHAT_CACHE_LENGTH", "37")
        self.assertEqual(cfg.get("SAMPLE_SETTING"), "kept")
        self.stored(cfg, "CACHE_LENGTH", "7")
        self.stored(cfg, "SHELL_INTERACTION", "false")

    def test_complete_configuration_not_rewritten_by_live_override(self):
        cfg = self.launch()
        before = self.path.read_bytes()
        os.environ.update(CACHE_LENGTH="17", SHELL_INTERACTION="false")
        existing = self.launch()
        self.assertEqual(existing.get("CACHE_LENGTH"), "17")
        self.assertEqual(existing.get("SHELL_INTERACTION"), "false")
        self.assertEqual(self.path.read_bytes(), before)
        self.stored(cfg, "CACHE_LENGTH", "100")
        self.stored(cfg, "SHELL_INTERACTION", "true")

    def test_unset_defaults_and_zero_getter_contract(self):
        cfg = self.launch()
        for key, expected in (
            ("CACHE_LENGTH", "100"),
            ("CHAT_CACHE_LENGTH", "100"),
            ("SHELL_INTERACTION", "true"),
            ("DEFAULT_TEMPERATURE", "0.0"),
        ):
            self.assertEqual(cfg.get(key), expected)
            self.stored(cfg, key, expected)
        cfg["SAMPLE_SETTING"] = 0
        self.assertEqual(cfg.get("SAMPLE_SETTING"), "0")
        os.environ["SAMPLE_SETTING"] = "17"
        self.assertEqual(cfg.get("SAMPLE_SETTING"), "17")
        os.environ["SAMPLE_SETTING"] = ""
        self.assertEqual(cfg.get("SAMPLE_SETTING"), "0")
        with self.assertRaises(UsageError):
            cfg.get("MISSING_SETTING")
