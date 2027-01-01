import pytest

from alfred.core.llm import InvalidJsonLLMError, LLMError, MessageToolCall
from alfred.llm.tool_calls import ToolCallBuilder, parse_tool_arguments


class TestParseToolArguments:
    def test_returns_the_arguments_as_a_dict(self):
        arguments = parse_tool_arguments("sum", '{"a": 1, "b": {"c": [2, 3]}}')

        assert arguments == {"a": 1, "b": {"c": [2, 3]}}

    @pytest.mark.parametrize("raw_arguments", ["", '{"a": 1', "a text"])
    def test_invalid_json_raises_an_error_that_names_the_tool(self, raw_arguments):
        with pytest.raises(InvalidJsonLLMError, match="'sum'.*not valid JSON"):
            parse_tool_arguments("sum", raw_arguments)

    @pytest.mark.parametrize("raw_arguments", ["[2, 3]", "5", '"a text"', "null"])
    def test_json_that_is_not_an_object_raises_an_error_that_names_the_tool(
        self, raw_arguments
    ):
        with pytest.raises(LLMError, match="'sum'.*not a JSON object"):
            parse_tool_arguments("sum", raw_arguments)


class TestToolCallBuilder:
    def test_joins_the_pieces_before_it_parses_them(self):
        builder = ToolCallBuilder(id="call_1", name="sum")

        # The cut inside 12 gives a wrong number if the pieces are parsed one by one.
        for piece in ["", '{"a": 1', '2, "b"', ": 7}"]:
            builder.append_arguments(piece)

        assert builder.build() == MessageToolCall(
            id="call_1", name="sum", arguments={"a": 12, "b": 7}
        )

    def test_no_arguments_give_an_empty_dict(self):
        builder = ToolCallBuilder(id="call_1", name="current_time")

        assert builder.build().arguments == {}
