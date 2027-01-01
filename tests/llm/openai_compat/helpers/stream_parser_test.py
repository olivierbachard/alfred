import json
from pathlib import Path

import pytest

from alfred.core.llm import (
    InvalidJsonLLMError,
    LLMError,
    MessageToolCall,
    StreamChunk,
    UnexpectedStopReason,
)
from alfred.llm.openai_compat.helpers.stream_parser import parse_stream

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures"

DONE_LINE = "data: [DONE]"

TWO_CALCULATIONS = [("calculate", "12 * 7"), ("calculate", "5 + 3")]


def fixture_lines(name: str) -> list[str]:
    return (FIXTURE_DIR / name).read_text().splitlines()


def delta_line(delta: dict, finish_reason: str | None = None) -> str:
    choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
    return f"data: {json.dumps({'choices': [choice]})}"


def tool_call_line(arguments: str) -> str:
    """A whole `calculate` call in one chunk."""
    function = {"name": "calculate", "arguments": arguments}
    call = {"index": 0, "id": "call_1", "type": "function", "function": function}
    return delta_line({"tool_calls": [call]})


def text_of(chunks: list[StreamChunk]) -> str:
    return "".join(chunk.content for chunk in chunks)


def tool_calls_of(chunks: list[StreamChunk]) -> list[MessageToolCall]:
    return [call for chunk in chunks for call in chunk.tool_calls or []]


def finish_reasons_of(chunks: list[StreamChunk]) -> list[str]:
    return [chunk.finish_reason for chunk in chunks if chunk.finish_reason]


def usages_of(chunks: list[StreamChunk]) -> list[tuple[int | None, int | None]]:
    return [
        (chunk.input_tokens, chunk.output_tokens)
        for chunk in chunks
        if chunk.input_tokens is not None or chunk.output_tokens is not None
    ]


class TestParseStream:
    def test_text_answer(self):
        chunks = list(parse_stream(fixture_lines("ollama_chat_stream.txt")))

        words = ["How", " can", " I", " assist", " you", " today", "?"]
        assert chunks == [
            *(StreamChunk(content=word) for word in words),
            StreamChunk(finish_reason="stop"),
            StreamChunk(input_tokens=27, output_tokens=8),
            StreamChunk(done=True),
        ]

    @pytest.mark.parametrize(
        "fixture", ["ollama_two_tool_calls_stream.txt", "split_tool_calls_stream.txt"]
    )
    def test_two_tool_calls(self, fixture):
        chunks = list(parse_stream(fixture_lines(fixture)))

        calls = tool_calls_of(chunks)
        assert [(c.name, c.arguments["expression"]) for c in calls] == TWO_CALCULATIONS
        assert calls[0].id != calls[1].id
        # One chunk with both calls, so an invalid call can't follow one already sent.
        assert len([chunk for chunk in chunks if chunk.tool_calls]) == 1
        assert text_of(chunks) == ""
        # Reported once, or a caller that adds up the chunks counts the tokens twice.
        assert finish_reasons_of(chunks) == ["tool_calls"]
        assert usages_of(chunks) == [(171, 38)]
        assert [chunk.done for chunk in chunks].count(True) == 1
        assert chunks[-1].done

    def test_text_streams_before_the_tool_call_arrives(self):
        def lines():
            yield delta_line({"content": "Let me see."})
            pytest.fail("The parser read the next line before it returned the text")

        assert next(parse_stream(lines())) == StreamChunk(content="Let me see.")

    def test_text_followed_by_a_tool_call(self):
        lines = [
            delta_line({"content": "Let me "}),
            delta_line({"content": "see."}),
            tool_call_line('{"expression": "12 * 7"}'),
            delta_line({}, "tool_calls"),
            DONE_LINE,
        ]

        assert list(parse_stream(lines)) == [
            StreamChunk(content="Let me "),
            StreamChunk(content="see."),
            StreamChunk(
                tool_calls=[
                    MessageToolCall(
                        id="call_1",
                        name="calculate",
                        arguments={"expression": "12 * 7"},
                    )
                ]
            ),
            StreamChunk(finish_reason="tool_calls"),
            StreamChunk(done=True),
        ]

    def test_tool_call_without_arguments(self):
        lines = [tool_call_line(""), delta_line({}, "tool_calls"), DONE_LINE]

        calls = tool_calls_of(list(parse_stream(lines)))

        assert calls == [MessageToolCall(id="call_1", name="calculate", arguments={})]

    def test_tool_call_is_kept_when_the_server_sends_stop(self):
        # Some servers send "stop" instead of "tool_calls" after a valid call.
        lines = [
            tool_call_line('{"expression": "1"}'),
            delta_line({}, "stop"),
            DONE_LINE,
        ]

        calls = tool_calls_of(list(parse_stream(lines)))

        assert [call.arguments for call in calls] == [{"expression": "1"}]

    @pytest.mark.parametrize(
        "lines",
        [
            fixture_lines("split_tool_call_max_tokens_stream.txt"),
            # The trap: empty arguments look like a call without arguments.
            [tool_call_line(""), delta_line({}, "length"), DONE_LINE],
        ],
        ids=["cut_json", "empty_json"],
    )
    def test_tool_call_is_refused_when_the_answer_hits_the_token_limit(self, lines):
        # `next` proves that no chunk comes out before the error.
        with pytest.raises(UnexpectedStopReason, match="length"):
            next(parse_stream(lines))

    def test_text_answer_that_hits_the_token_limit_is_kept(self):
        # Ollama sends an unfinished tool call as text, without `tool_calls`.
        lines = fixture_lines("ollama_tool_call_max_tokens_stream.txt")

        chunks = list(parse_stream(lines))

        assert text_of(chunks) == '{"name": "calculate", "parameters'
        assert tool_calls_of(chunks) == []
        assert finish_reasons_of(chunks) == ["length"]
        assert chunks[-1].done

    def test_invalid_json_raises_an_error_that_names_the_tool(self):
        lines = [
            tool_call_line('{"expression": "1'),
            delta_line({}, "tool_calls"),
            DONE_LINE,
        ]

        with pytest.raises(InvalidJsonLLMError, match="'calculate'.*not valid JSON"):
            list(parse_stream(lines))

    def test_stream_that_ends_after_some_text_raises(self):
        chunks = parse_stream([delta_line({"content": "Paris"})])

        assert next(chunks) == StreamChunk(content="Paris")
        with pytest.raises(LLMError, match="interrupted"):
            next(chunks)

    def test_stream_that_ends_inside_a_tool_call_raises(self):
        # The start of the first call and one piece of its arguments.
        lines = fixture_lines("split_tool_calls_stream.txt")[:4]

        with pytest.raises(LLMError, match="interrupted"):
            next(parse_stream(lines))
