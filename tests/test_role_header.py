from unittest import TestCase

from sgpt.role import ROLE_TEMPLATE, SystemRole


class RoleHeaderTest(TestCase):
    def test_raw_and_stored_headers(self) -> None:
        for name in ("Code Generator", "You are Here", "分析者"):
            message = ROLE_TEMPLATE.format(name=name, role="Description")
            for prefix in ("", "system: "):
                with self.subTest(name=name, prefix=prefix):
                    self.assertEqual(SystemRole.get_role_name(prefix + message), name)

    def test_missing_role_name(self) -> None:
        for message in ("", "You are", "system: You are", "You are   \nGuide"):
            with self.subTest(message=message):
                self.assertIsNone(SystemRole.get_role_name(message))

    def test_non_header_text(self) -> None:
        messages = ("user: You are Guide", "Note: You are Guide", "Hi\nYou are Guide")
        for message in messages:
            with self.subTest(message=message):
                self.assertIsNone(SystemRole.get_role_name(message))

    def test_exact_role_only(self) -> None:
        role = SystemRole("Guide", "Description")
        self.assertTrue(role.same_role("system: You are Guide\r\nDescription"))
        self.assertFalse(role.same_role("system: You are Guide Plus\nDescription"))
        self.assertFalse(role.same_role("system: You are Other\nYou are Guide"))
