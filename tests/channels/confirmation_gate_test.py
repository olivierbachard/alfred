import io

import pytest
from pydantic import BaseModel

from alfred.channels.confirmation_gate import TerminalConfirmationGate


class RememberArgs(BaseModel):
    text: str


class TerminalInput(io.StringIO):
    """Stdin that claims to be a terminal, with scripted keystrokes."""

    def isatty(self) -> bool:
        return True


ARGUMENTS = RememberArgs(text="The plumber comes on Tuesday.\nAsk about the leak.")


def test_answers_no_without_asking_when_stdin_is_not_a_terminal(monkeypatch, capsys):
    # Piped input such as `echo y | alfred ask` must never approve a call.
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))

    approved = TerminalConfirmationGate().confirm("remember", ARGUMENTS)

    assert approved is False
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        pytest.param("y\n", True, id="yes"),
        pytest.param("n\n", False, id="no"),
        pytest.param("\n", False, id="enter-means-no"),
    ],
)
def test_asks_in_a_terminal_and_returns_the_answer(monkeypatch, capsys, keys, expected):
    monkeypatch.setattr("sys.stdin", TerminalInput(keys))

    approved = TerminalConfirmationGate().confirm("remember", ARGUMENTS)

    assert approved is expected
    output = capsys.readouterr().out
    assert "Alfred wants to run remember:\n" in output
    assert "  text: 'The plumber comes on Tuesday.\\nAsk about the leak.'\n" in output
    assert "Allow? [y/N]" in output
