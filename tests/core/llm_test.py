import pytest
from pydantic import ValidationError

from alfred.core.llm import MessageRole, ToolResultMessage


class TestToolResultMessage:
    def test_role_defaults_to_tool(self):
        message = ToolResultMessage(content="7", tool_call_id="call_1")

        assert message.role == MessageRole.TOOL

    def test_raises_when_role_is_not_tool(self):
        with pytest.raises(ValidationError, match="role"):
            ToolResultMessage(
                role=MessageRole.USER,  # pyright: ignore[reportArgumentType]
                content="7",
                tool_call_id="call_1",
            )

    def test_raises_when_role_is_reassigned(self):
        message = ToolResultMessage(content="7", tool_call_id="call_1")

        # Assign the same value: only the frozen rule can reject it.
        with pytest.raises(ValidationError, match="frozen"):
            message.role = MessageRole.TOOL

    def test_raises_when_tool_call_id_is_missing(self):
        with pytest.raises(ValidationError, match="tool_call_id"):
            ToolResultMessage(content="7")  # pyright: ignore[reportCallIssue]

    def test_raises_when_tool_call_id_is_empty(self):
        with pytest.raises(ValidationError, match="tool_call_id"):
            ToolResultMessage(content="7", tool_call_id="")

    def test_is_error_defaults_to_false(self):
        message = ToolResultMessage(content="7", tool_call_id="call_1")

        assert message.is_error is False
