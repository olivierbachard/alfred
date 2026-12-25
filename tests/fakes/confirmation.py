from pydantic import BaseModel


class ScriptedConfirmationGate:
    """A confirmation gate that returns scripted answers and records each question.

    It raises when asked more questions than it has answers, so a test fails if the
    code asks about a call it should never ask about.
    """

    def __init__(self, answers: list[bool]):
        self._answers = list(answers)
        self.questions: list[tuple[str, BaseModel]] = []

    def confirm(self, tool_name: str, arguments: BaseModel) -> bool:
        self.questions.append((tool_name, arguments))
        if not self._answers:
            raise AssertionError(f"Unexpected confirmation asked for {tool_name}")
        return self._answers.pop(0)


class AlwaysApproveGate:
    """A confirmation gate that approves every call, for tests about something else."""

    def confirm(self, tool_name: str, arguments: BaseModel) -> bool:
        return True
