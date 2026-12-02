import json

from alfred.core.llm import Message, MessageRole, MessageToolCall, ToolSchema
from alfred.llm.openai_compat.helpers.request_builder import OpenaiRequestBuilder

SUM_PARAMETERS = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
    "required": ["a", "b"],
}


class TestOpenaiRequestBuilder:
    def setup_method(self):
        self.model = "llama2"
        self.sample_msg = Message(role=MessageRole.USER, content="Hello!")
        self.sut = OpenaiRequestBuilder(model=self.model)

    def test_build_message(self):
        result = self.sut.build_message_body([self.sample_msg])
        assert result == {
            "model": self.model,
            "messages": [{"role": "user", "content": "Hello!"}],
        }

    def test_build_message_with_tools(self):
        result = self.sut.build_message_body(
            messages=[self.sample_msg],
            tools=[
                ToolSchema(
                    name="sum",
                    description="sum two integers",
                    parameters=SUM_PARAMETERS,
                )
            ],
        )
        assert result == {
            "model": self.model,
            "messages": [{"role": "user", "content": "Hello!"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "sum",
                        "description": "sum two integers",
                        "parameters": SUM_PARAMETERS,
                    },
                }
            ],
        }

    def test_build_message_has_no_tools_key_when_the_list_is_empty(self):
        result = self.sut.build_message_body(messages=[self.sample_msg], tools=[])

        assert "tools" not in result

    def test_build_message_history_with_a_tool_call_and_its_result(self):
        history = [
            Message(role=MessageRole.USER, content="What is 2 + 3?"),
            Message(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=[
                    MessageToolCall(id="call_1", name="add", arguments={"a": 2, "b": 3})
                ],
            ),
            Message(role=MessageRole.TOOL, content="5", tool_call_id="call_1"),
        ]

        messages = self.sut.build_message_body(messages=history)["messages"]

        function = messages[1]["tool_calls"][0]["function"]
        arguments = function.pop("arguments")
        # The API expects the arguments as a JSON string, not as a dict.
        assert isinstance(arguments, str)
        assert json.loads(arguments) == {"a": 2, "b": 3}
        assert messages == [
            {"role": "user", "content": "What is 2 + 3?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "add"}}
                ],
            },
            {"role": "tool", "content": "5", "tool_call_id": "call_1"},
        ]

    def test_build_message_for_stream_with_usage(self):
        result = self.sut.build_message_body(
            messages=[self.sample_msg], stream=True, include_usage=True
        )
        assert result == {
            "model": self.model,
            "messages": [{"role": "user", "content": "Hello!"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
