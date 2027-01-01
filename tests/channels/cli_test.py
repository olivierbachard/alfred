import pytest
import typer
from typer.testing import CliRunner

from alfred.agent.tools import ToolRegistry, tool
from alfred.channels import cli
from alfred.core.llm import LLMError, Message, MessageRole, ToolResultMessage
from tests.fakes.confirmation import AlwaysApproveGate, ScriptedConfirmationGate
from tests.fakes.llm import (
    InterruptedAnswer,
    ScriptedChatProvider,
    text_response,
    tool_call,
    tool_calls_response,
)

runner = CliRunner()


SYSTEM_MESSAGE = Message(role=MessageRole.SYSTEM, content=cli.SYSTEM_PROMPT)


def user_message(content: str) -> Message:
    return Message(role=MessageRole.USER, content=content)


class AbortingGate:
    """A confirmation gate where the user presses Ctrl+C instead of answering."""

    def confirm(self, tool_name, arguments) -> bool:
        raise typer.Abort()


@pytest.fixture
def saved() -> list[str]:
    """The texts that the `save` tool saved."""
    return []


@pytest.fixture
def chat_with(monkeypatch, saved):
    """Run `alfred chat` with a scripted provider and one user message per line."""

    def save(text: str) -> str:
        """Save a text."""
        saved.append(text)
        return f"Saved: {text}"

    def run(provider, *lines: str, gate=None):
        registry = ToolRegistry()
        tool(registry=registry, requires_confirmation=True)(save)

        # Stub everything `chat` builds, so config.toml can't affect these tests and
        # no test can write to the real notes file.
        monkeypatch.setattr(cli, "_build_provider", lambda: provider)
        monkeypatch.setattr(cli, "get_config", lambda: None)
        monkeypatch.setattr(cli, "build_registry", lambda config: registry)
        monkeypatch.setattr(
            cli, "TerminalConfirmationGate", lambda: gate or AlwaysApproveGate()
        )
        return runner.invoke(cli.app, ["chat"], input="\n".join(lines) + "\n")

    return run


def test_chat_sends_the_full_history_with_a_follow_up_question(chat_with):
    save_milk = tool_call("call_1", "save", text="milk")
    provider = ScriptedChatProvider(
        [
            tool_calls_response(save_milk),
            text_response("It's saved."),
            text_response("You asked for milk."),
        ]
    )

    result = chat_with(provider, "Save milk", "What did I ask?", "/exit")

    assert result.exit_code == 0
    # Once: the streamed text must not be printed again when the answer is complete.
    assert result.output.count("It's saved.") == 1
    assert "You asked for milk." in result.output
    assert provider.received_messages[-1] == [
        SYSTEM_MESSAGE,
        user_message("Save milk"),
        Message(role=MessageRole.ASSISTANT, content="", tool_calls=[save_milk]),
        ToolResultMessage(content="Saved: milk", tool_call_id="call_1"),
        Message(role=MessageRole.ASSISTANT, content="It's saved."),
        user_message("What did I ask?"),
    ]


def test_chat_forgets_a_failed_turn_but_warns_that_its_actions_stay(chat_with, saved):
    provider = ScriptedChatProvider(
        [
            tool_calls_response(tool_call("call_1", "save", text="milk")),
            InterruptedAnswer("It's sa", LLMError("connection lost")),
            text_response("Paris"),
        ]
    )

    result = chat_with(provider, "Save milk", "Capital of France?", "/exit")

    assert result.exit_code == 0
    assert "It's sa\nError: connection lost\n" in result.output
    assert "are not undone" in result.output
    assert saved == ["milk"]
    assert provider.received_messages[-1] == [
        SYSTEM_MESSAGE,
        user_message("Capital of France?"),
    ]
    assert "Paris" in result.output


def test_chat_continues_after_an_unexpected_error(chat_with, caplog):
    provider = ScriptedChatProvider(
        [RuntimeError("secret detail"), text_response("Paris")]
    )

    result = chat_with(provider, "Hi", "Capital of France?", "/exit")

    assert result.exit_code == 0
    assert "unexpected error" in result.output
    assert "are not undone" in result.output
    assert "secret detail" not in result.output
    assert "secret detail" in caplog.text
    assert "Paris" in result.output


def test_chat_continues_after_a_declined_call_and_keeps_the_refusal(chat_with, saved):
    provider = ScriptedChatProvider(
        [
            tool_calls_response(tool_call("call_1", "save", text="milk")),
            text_response("I didn't save it."),
            text_response("You declined."),
        ]
    )

    result = chat_with(
        provider,
        "Save milk",
        "Why not?",
        "/exit",
        gate=ScriptedConfirmationGate(answers=[False]),
    )

    assert result.exit_code == 0
    assert saved == []
    refusal = provider.received_messages[-1][3]
    assert isinstance(refusal, ToolResultMessage)
    assert "The user declined this call to save" in refusal.content
    assert "You declined." in result.output


def test_chat_ends_on_an_abort_at_the_confirmation_prompt(chat_with, saved):
    provider = ScriptedChatProvider(
        [tool_calls_response(tool_call("call_1", "save", text="milk"))]
    )

    result = chat_with(provider, "Save milk", "Still there?", gate=AbortingGate())

    assert result.exit_code == 1
    assert "Aborted" in result.output
    assert "unexpected error" not in result.output
    assert saved == []
    assert provider.call_count == 1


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
