import json
from pathlib import Path

from anthropic.types import Message

from alfred.core.llm import MessageToolCall
from alfred.llm.anthropic.helpers.response_parser import parse_chat_response

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures"


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text())


def parse(data: dict):
    return parse_chat_response(Message.model_validate(data))


class TestParseChatResponse:
    def test_parses_a_text_answer(self):
        response = parse(load_fixture("text_answer_simple.json"))

        assert response.content == "The capital of France is Paris."
        assert response.finish_reason == "end_turn"
        assert response.input_tokens == 409
        assert response.output_tokens == 12
        assert response.tool_calls is None

    def test_returns_one_tool_call_with_a_dict_of_arguments(self):
        response = parse(load_fixture("tool_call_answer.json"))

        assert response.tool_calls == [
            MessageToolCall(
                id="toolu_01XozUkVYJRWFYRt6ihgxmvb",
                name="add",
                arguments={"a": 3, "b": 4},
            )
        ]
        assert response.finish_reason == "tool_use"
        assert response.input_tokens == 410
        assert response.output_tokens == 66
        assert not response.content

    def test_returns_two_tool_calls_in_order(self):
        data = load_fixture("tool_call_batch_answer.json")

        assert parse(data).tool_calls == [
            MessageToolCall(
                id="toolu_01G33Tb3eJgFkokZFGPVmwBf",
                name="add",
                arguments={"a": 3, "b": 4},
            ),
            MessageToolCall(
                id="toolu_01QpFbFyhwz8VBX44TssDUgw",
                name="add",
                arguments={"a": 5, "b": 8},
            ),
        ]

    def test_returns_text_plus_tool_call_keeps_both(self):
        data = load_fixture("text_plus_tool_call_answer.json")
        response = parse(data)

        assert response.content == "I'm about to add 3 and 4 with the add tool."
        assert response.tool_calls == [
            MessageToolCall(
                id="toolu_014Z4MeD91Mqi2ahMFBUMh37",
                name="add",
                arguments={"a": 3, "b": 4},
            )
        ]
        assert response.finish_reason == "tool_use"
