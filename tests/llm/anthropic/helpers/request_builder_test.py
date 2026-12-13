import pytest

from alfred.core.llm import (
    Message,
    MessageRole,
    MessageToolCall,
    ToolResultMessage,
    ToolSchema,
)
from alfred.llm.anthropic.helpers.request_builder import AnthropicRequestBuilder

SUM_PARAMETERS = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
    "required": ["a", "b"],
}

ADD_3_4 = MessageToolCall(id="toolu_A", name="add", arguments={"a": 3, "b": 4})
ADD_5_8 = MessageToolCall(id="toolu_B", name="add", arguments={"a": 5, "b": 8})

TOOL_USE_A = {
    "type": "tool_use",
    "id": "toolu_A",
    "name": "add",
    "input": {"a": 3, "b": 4},
}
TOOL_USE_B = {
    "type": "tool_use",
    "id": "toolu_B",
    "name": "add",
    "input": {"a": 5, "b": 8},
}
TOOL_RESULT_A = {
    "type": "tool_result",
    "tool_use_id": "toolu_A",
    "content": "7",
    "is_error": False,
}
TOOL_RESULT_B = {
    "type": "tool_result",
    "tool_use_id": "toolu_B",
    "content": "13",
    "is_error": False,
}


def user(content: str) -> Message:
    return Message(role=MessageRole.USER, content=content)


def assistant_calling(*tool_calls: MessageToolCall, content: str = "") -> Message:
    return Message(
        role=MessageRole.ASSISTANT, content=content, tool_calls=list(tool_calls)
    )


def tool_result(
    content: str, tool_call_id: str, is_error: bool = False
) -> ToolResultMessage:
    return ToolResultMessage(
        content=content, tool_call_id=tool_call_id, is_error=is_error
    )


class TestAnthropicRequestBuilder:
    def setup_method(self):
        self.sample_msg = Message(role=MessageRole.USER, content="Hello!")
        self.sut = AnthropicRequestBuilder()

    def test_build_messages(self):
        results = self.sut.build_messages([self.sample_msg])
        r = results[0]
        assert len(results) == 1
        assert r["role"] == "user"
        assert r["content"] == self.sample_msg.content

    def test_build_messages_with_assistant_response(self):
        results = self.sut.build_messages(
            [
                self.sample_msg,
                Message(role=MessageRole.ASSISTANT, content="How can I help you ?"),
            ]
        )
        assert len(results) == 2
        assert results[1]["role"] == "assistant"
        assert results[1]["content"] == "How can I help you ?"

    def test_build_messages_skips_system_messages(self):
        results = self.sut.build_messages(
            [Message(role=MessageRole.SYSTEM, content="You are Alfred."), user("Hi")]
        )

        assert results == [{"role": "user", "content": "Hi"}]

    def test_build_message_with_tools(self):
        result = self.sut.build_tools(
            tools=[
                ToolSchema(
                    name="sum",
                    description="sum two integers",
                    parameters=SUM_PARAMETERS,
                )
            ],
        )
        assert result == [
            {
                "name": "sum",
                "description": "sum two integers",
                "input_schema": SUM_PARAMETERS,
            }
        ]

    def test_build_messages_assistant_tool_call_without_text_has_no_text_block(self):
        results = self.sut.build_messages(
            [user("What is 3 + 4?"), assistant_calling(ADD_3_4)]
        )

        # The API rejects empty text blocks.
        assert results[1] == {"role": "assistant", "content": [TOOL_USE_A]}

    def test_build_messages_assistant_text_comes_before_the_tool_call(self):
        results = self.sut.build_messages(
            [
                user("What is 3 + 4?"),
                assistant_calling(ADD_3_4, content="Let me add those."),
            ]
        )

        assert results[1] == {
            "role": "assistant",
            "content": [{"type": "text", "text": "Let me add those."}, TOOL_USE_A],
        }

    def test_build_messages_tool_result_becomes_a_user_message(self):
        results = self.sut.build_messages(
            [
                user("What is 3 + 4?"),
                assistant_calling(ADD_3_4),
                tool_result("7", "toolu_A"),
            ]
        )

        assert results[2] == {"role": "user", "content": [TOOL_RESULT_A]}

    def test_build_messages_merges_consecutive_tool_results_in_one_user_message(self):
        results = self.sut.build_messages(
            [
                user("Add 3 + 4 and 5 + 8."),
                assistant_calling(ADD_3_4, ADD_5_8),
                tool_result("7", "toolu_A"),
                tool_result("13", "toolu_B"),
            ]
        )

        assert results == [
            {"role": "user", "content": "Add 3 + 4 and 5 + 8."},
            {"role": "assistant", "content": [TOOL_USE_A, TOOL_USE_B]},
            {"role": "user", "content": [TOOL_RESULT_A, TOOL_RESULT_B]},
        ]

    def test_build_messages_keeps_a_user_turn_after_tool_results_separate(self):
        results = self.sut.build_messages(
            [
                user("Add 3 + 4 and 5 + 8."),
                assistant_calling(ADD_3_4, ADD_5_8),
                tool_result("7", "toolu_A"),
                tool_result("13", "toolu_B"),
                user("Thanks!"),
            ]
        )

        assert results[2:] == [
            {"role": "user", "content": [TOOL_RESULT_A, TOOL_RESULT_B]},
            {"role": "user", "content": "Thanks!"},
        ]

    def test_build_messages_sends_is_error_true_for_a_failed_tool(self):
        results = self.sut.build_messages(
            [
                user("Add 3 + 4."),
                assistant_calling(ADD_3_4),
                tool_result("parsing error", "toolu_A", is_error=True),
            ]
        )
        assert results == [
            {"role": "user", "content": "Add 3 + 4."},
            {"role": "assistant", "content": [TOOL_USE_A]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_A",
                        "content": "parsing error",
                        "is_error": True,
                    }
                ],
            },
        ]

    def test_build_messages_raises_when_a_plain_message_has_the_tool_role(self):

        with pytest.raises(
            ValueError, match=f"Invalid MessageRole with value {MessageRole.TOOL}"
        ):
            self.sut.build_messages(
                [
                    user("Add 3 + 4."),
                    assistant_calling(ADD_3_4),
                    Message(role=MessageRole.TOOL, content="invalid tool message"),
                ]
            )
