import json
from pathlib import Path

import pytest

from alfred.core.llm import LLMError, MessageToolCall
from alfred.llm.openai_compat.helpers.response_parser import parse_chat_response
from alfred.llm.openai_compat.models import OpenaiChatResponse

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures"


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text())


def parse(data: dict):
    return parse_chat_response(OpenaiChatResponse.model_validate(data))


class TestParseChatResponse:
    def test_returns_one_tool_call_with_a_dict_of_arguments(self):
        response = parse(load_fixture("openai_tool_call.json"))

        assert response.tool_calls == [
            MessageToolCall(id="call_tnr7sd83", name="add", arguments={"a": 2, "b": 3})
        ]
        assert response.finish_reason == "tool_calls"
        assert response.input_tokens == 161
        assert response.output_tokens == 17

    @pytest.mark.parametrize("content", [None, ""])
    def test_returns_empty_content_when_the_api_sends_null_or_empty(self, content):
        data = load_fixture("openai_tool_call.json")
        data["choices"][0]["message"]["content"] = content

        assert parse(data).content == ""

    def test_returns_two_tool_calls_in_order(self):
        data = load_fixture("openai_tool_call.json")
        data["choices"][0]["message"]["tool_calls"].append(
            {
                "id": "call_second",
                "index": 1,
                "type": "function",
                "function": {"name": "add", "arguments": '{"a": 4, "b": 9}'},
            }
        )

        assert parse(data).tool_calls == [
            MessageToolCall(id="call_tnr7sd83", name="add", arguments={"a": 2, "b": 3}),
            MessageToolCall(id="call_second", name="add", arguments={"a": 4, "b": 9}),
        ]

    @pytest.mark.parametrize("finish_reason", ["stop", None])
    def test_reads_tool_calls_whatever_the_finish_reason_is(self, finish_reason):
        data = load_fixture("openai_tool_call.json")
        data["choices"][0]["finish_reason"] = finish_reason

        response = parse(data)

        assert response.tool_calls == [
            MessageToolCall(id="call_tnr7sd83", name="add", arguments={"a": 2, "b": 3})
        ]
        assert response.finish_reason == finish_reason

    def test_parses_a_text_answer(self):
        response = parse(load_fixture("ollama_chat_response.json"))

        assert response.content == "The capital of France is Paris."
        assert response.finish_reason == "stop"
        assert response.input_tokens == 31
        assert response.output_tokens == 8
        assert response.tool_calls is None

    def test_handles_a_response_without_choices(self):
        response = parse({"choices": []})

        assert response.content == ""
        assert response.tool_calls is None
        assert response.finish_reason is None

    def test_raises_when_arguments_are_not_valid_json(self):
        data = load_fixture("openai_tool_call.json")
        data["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = (
            '{"a": 2,'
        )

        with pytest.raises(LLMError, match="tool 'add'.*not valid JSON"):
            parse(data)

    @pytest.mark.parametrize("arguments", ["[2, 3]", "5", '"a text"', "null"])
    def test_raises_when_arguments_are_not_a_json_object(self, arguments):
        data = load_fixture("openai_tool_call.json")
        data["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = (
            arguments
        )

        with pytest.raises(LLMError, match="tool 'add'.*not a JSON object"):
            parse(data)
