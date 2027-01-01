from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from sgpt.handlers.chat_handler import ChatHandler, ChatSession
from sgpt.handlers.repl_handler import ReplHandler
from sgpt.printer import MarkdownPrinter, TextPrinter
from sgpt.role import DefaultRoles, SystemRole


class ResumeMarkdownTest(TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.session = ChatSession(10, Path(folder.name))
        target = patch.object(ChatHandler, "chat_session", self.session)
        target.start()
        self.addCleanup(target.stop)

    def resume(
        self, handler: type[ChatHandler], listed: bool, saved: bool, enabled: bool
    ) -> ChatHandler:
        description = "APPLY MARKDOWN" if listed else "Plain"
        default = SystemRole(DefaultRoles.DEFAULT.value, description)
        actual = SystemRole("Guide", "APPLY MARKDOWN" if saved else "Plain")
        first = {"role": "system", "content": f"You are Guide\n{actual.role}"}
        self.session._write([first], "resume")
        with patch.object(SystemRole, "get", return_value=actual) as get:
            chat = handler("resume", default, enabled)
        get.assert_called_once_with("Guide")
        self.assertIs(chat.role, actual)
        return chat

    def test_resumed_plain_role_stays_plain(self) -> None:
        chat = self.resume(ChatHandler, listed=True, saved=False, enabled=True)
        self.assertIsInstance(chat.printer, TextPrinter)

    def test_resumed_markdown_role_uses_markdown(self) -> None:
        chat = self.resume(ChatHandler, listed=False, saved=True, enabled=True)
        self.assertIsInstance(chat.printer, MarkdownPrinter)

    def test_repl_uses_the_restored_role(self) -> None:
        chat = self.resume(ReplHandler, listed=True, saved=False, enabled=True)
        self.assertIsInstance(chat.printer, TextPrinter)

    def test_no_markdown_wins_for_both_handlers(self) -> None:
        for handler in (ChatHandler, ReplHandler):
            with self.subTest(handler=handler):
                chat = self.resume(handler, listed=True, saved=True, enabled=False)
                self.assertIsInstance(chat.printer, TextPrinter)
