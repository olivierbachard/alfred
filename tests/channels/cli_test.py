from collections.abc import Iterable

import pytest
import typer
from typer.testing import CliRunner

from alfred.agent.tools import ToolRegistry
from alfred.channels import cli
from alfred.core.llm import LLMError, Message, MessageRole, StreamChunk

runner = CliRunner()


class FakeProvider:
    """Fails on the first call, then answers. Records the messages it receives."""

    def __init__(self) -> None:
        self.received: list[list[Message]] = []

    def chat_stream(self, messages: list[Message]) -> Iterable[StreamChunk]:
        self.received.append(messages)
        if len(self.received) == 1:
            raise LLMError("server unreachable")
        yield StreamChunk(
            content="Par",
            done=False,
            finish_reason=None,
            input_tokens=None,
            output_tokens=None,
        )
        yield StreamChunk(
            content="is",
            done=False,
            finish_reason="stop",
            input_tokens=10,
            output_tokens=5,
        )
        yield StreamChunk(
            content="",
            done=True,
            finish_reason=None,
            input_tokens=None,
            output_tokens=None,
        )


def test_chat_drops_unanswered_user_message_after_llm_error(monkeypatch):
    provider = FakeProvider()
    monkeypatch.setattr(cli, "_build_provider", lambda: provider)

    result = runner.invoke(
        cli.app, ["chat"], input="first question\nsecond question\n/exit\n"
    )

    assert result.exit_code == 0
    assert len(provider.received) == 2
    assert provider.received[1] == [
        Message(role=MessageRole.SYSTEM, content=cli.SYSTEM_PROMPT),
        Message(role=MessageRole.USER, content="second question"),
    ]
    assert "Paris" in result.output


@pytest.fixture
def ask_with(monkeypatch):
    """Run `alfred ask` with a send_message that raises the given exception."""

    def run(error: BaseException):
        def failing_send_message(**kwargs):
            raise error

        # Stub everything `ask` builds, so config.toml can't affect these tests.
        monkeypatch.setattr(cli, "_build_provider", lambda: None)
        monkeypatch.setattr(cli, "get_config", lambda: None)
        monkeypatch.setattr(cli, "build_registry", lambda config: ToolRegistry())
        monkeypatch.setattr(cli, "send_message", failing_send_message)
        return runner.invoke(cli.app, ["ask", "hi"])

    return run


def test_ask_stops_with_a_short_message_on_an_unexpected_error(ask_with, caplog):
    result = ask_with(RuntimeError("secret detail"))

    assert result.exit_code == 1
    assert "Alfred stopped on an unexpected error" in result.output
    assert "secret detail" in caplog.text


def test_ask_lets_an_abort_through(ask_with):
    result = ask_with(typer.Abort())

    assert result.exit_code == 1
    assert "Aborted" in result.output
    assert "unexpected error" not in result.output
