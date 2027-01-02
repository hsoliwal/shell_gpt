"""Keep tool permissions local to each completion, without provider calls."""

import os
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from sgpt.handlers import handler
from sgpt.role import DefaultRoles, SystemRole


class RequestOptionsTest(TestCase):
    def check_sequence(self, lite: bool, fail: bool = False) -> None:
        base = {"timeout": 3, "base_url": "https://example.invalid"} if lite else {}
        original = dict(base)
        seen = []
        tool_a = [{"type": "function", "function": {"name": "a"}}]
        tool_b = [{"type": "function", "function": {"name": "b"}}]
        plain = DefaultRoles.DEFAULT.value
        sequence = [
            (plain, tool_a),
            (plain, None),
            (plain, tool_b),
            (DefaultRoles.SHELL.value, tool_a),
            (DefaultRoles.CODE.value, tool_a),
            (DefaultRoles.DESCRIBE_SHELL.value, tool_b),
            (plain, []),
            (plain, tool_a),
        ]

        def provider(**kwargs):
            seen.append(kwargs)
            if fail and len(seen) == 1:
                raise RuntimeError("synthetic provider failure")
            delta = (
                {"tool_calls": None} if lite else SimpleNamespace(tool_calls=None, content="ok")
            )
            if lite:
                class Delta(dict):
                    content = "ok"
                delta = Delta(delta)
            return iter([SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason="stop")])])

        with patch.object(handler, "additional_kwargs", base), patch.object(
            handler, "completion", provider
        ), patch.object(handler, "use_litellm", lite):
            for index, (role, functions) in enumerate(sequence):
                receiver = handler.Handler(SystemRole(role, "Plain"), False)
                args = dict(
                    model="synthetic", temperature=0, top_p=1,
                    messages=[{"role": "user", "content": "probe"}],
                    functions=functions, caching=False,
                )
                if fail and index == 0:
                    with self.assertRaisesRegex(RuntimeError, "synthetic provider failure"):
                        list(receiver.get_completion(**args))
                else:
                    self.assertEqual(list(receiver.get_completion(**args)), ["ok"])
                observed = seen[-1]
                allowed = bool(functions) and role == plain
                expected = dict(original)
                if allowed:
                    expected.update(tool_choice="auto", tools=functions, parallel_tool_calls=False)
                actual = {k: v for k, v in observed.items() if k not in {
                    "model", "temperature", "top_p", "messages", "stream"
                }}
                if os.getenv("M3_REQUEST_TRACE") == "1":
                    print(f"LDD provider={'lite' if lite else 'openai'} index={index} "
                          f"role={role!r} allowed={allowed} "
                          f"expected_keys={sorted(expected)} actual_keys={sorted(actual)} "
                          f"base_unchanged={base == original}", flush=True)
                # Subtests preserve later counterexamples even if an earlier call fails.
                with self.subTest(index=index, role=role):
                    self.assertEqual(actual, expected)
                    self.assertEqual(base, original)

    def test_openai_role_and_tool_transitions(self):
        self.check_sequence(False)

    def test_litellm_role_and_tool_transitions(self):
        self.check_sequence(True)

    def test_openai_failure_does_not_contaminate_next_request(self):
        self.check_sequence(False, fail=True)

    def test_litellm_failure_does_not_contaminate_next_request(self):
        self.check_sequence(True, fail=True)
