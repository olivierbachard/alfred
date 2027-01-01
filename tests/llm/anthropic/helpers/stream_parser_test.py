import pytest
from anthropic.types import (
    InputJSONDelta,
    Message,
    MessageDeltaUsage,
    RawContentBlockDeltaEvent,
    RawContentBlockStartEvent,
    RawContentBlockStopEvent,
    RawMessageDeltaEvent,
    RawMessageStartEvent,
    RawMessageStopEvent,
    TextBlock,
    TextDelta,
    ToolUseBlock,
    Usage,
)
from anthropic.types.raw_message_delta_event import Delta as RawMessageDelta

from alfred.core.llm import (
    InvalidJsonLLMError,
    LLMError,
    MessageToolCall,
    StreamChunk,
    UnexpectedStopReason,
)
from alfred.llm.anthropic.helpers.stream_parser import parse_stream

START_EVENT = RawMessageStartEvent(
    type="message_start",
    message=Message(
        id="1",
        type="message",
        role="assistant",
        model="m",
        content=[],
        usage=Usage(input_tokens=10, output_tokens=0),
    ),
)


def text_events(index: int, *pieces: str) -> list:
    return [
        RawContentBlockStartEvent(
            type="content_block_start",
            index=index,
            content_block=TextBlock(type="text", text=""),
        ),
        *(
            RawContentBlockDeltaEvent(
                type="content_block_delta",
                index=index,
                delta=TextDelta(type="text_delta", text=piece),
            )
            for piece in pieces
        ),
        RawContentBlockStopEvent(type="content_block_stop", index=index),
    ]


def tool_use_events(index: int, call_id: str, name: str, *json_pieces: str) -> list:
    return [
        RawContentBlockStartEvent(
            type="content_block_start",
            index=index,
            content_block=ToolUseBlock(
                type="tool_use", id=call_id, name=name, input={}
            ),
        ),
        *(
            RawContentBlockDeltaEvent(
                type="content_block_delta",
                index=index,
                delta=InputJSONDelta(type="input_json_delta", partial_json=piece),
            )
            for piece in json_pieces
        ),
        RawContentBlockStopEvent(type="content_block_stop", index=index),
    ]


def end_events(stop_reason: str) -> list:
    return [
        RawMessageDeltaEvent(
            type="message_delta",
            delta=RawMessageDelta(stop_reason=stop_reason),
            usage=MessageDeltaUsage(output_tokens=27),
        ),
        RawMessageStopEvent(type="message_stop"),
    ]


def tool_calls_of(events: list) -> list[MessageToolCall]:
    return [call for chunk in parse_stream(events) for call in chunk.tool_calls or []]


class TestParseStream:
    def test_text_answer(self):
        chunks = list(
            parse_stream(
                [START_EVENT, *text_events(0, "Par", "is"), *end_events("end_turn")]
            )
        )

        assert chunks == [
            StreamChunk(input_tokens=10),
            StreamChunk(content="Par"),
            StreamChunk(content="is"),
            StreamChunk(finish_reason="end_turn", output_tokens=27),
            StreamChunk(done=True),
        ]

    def test_text_streams_before_a_tool_call_sent_in_pieces(self):
        chunks = list(
            parse_stream(
                [
                    *text_events(0, "Let me ", "see."),
                    *tool_use_events(
                        1, "call_1", "sum", "", '{"a": 1', '2, "b"', ": 7}"
                    ),
                    *end_events("tool_use"),
                ]
            )
        )

        # The usage comes once, or a caller that adds up the chunks counts it twice.
        assert chunks == [
            StreamChunk(content="Let me "),
            StreamChunk(content="see."),
            StreamChunk(
                tool_calls=[
                    MessageToolCall(
                        id="call_1", name="sum", arguments={"a": 12, "b": 7}
                    )
                ]
            ),
            StreamChunk(finish_reason="tool_use", output_tokens=27),
            StreamChunk(done=True),
        ]

    def test_two_tool_calls_arrive_in_order(self):
        events = [
            *tool_use_events(0, "call_1", "sum", '{"a": 1', ', "b": 2}'),
            *tool_use_events(1, "call_2", "sum", '{"a": 3', ', "b": 4}'),
            *end_events("tool_use"),
        ]

        calls = [chunk.tool_calls for chunk in parse_stream(events) if chunk.tool_calls]
        # One chunk with both calls, so an invalid call can't follow one already sent.
        assert calls == [
            [
                MessageToolCall(id="call_1", name="sum", arguments={"a": 1, "b": 2}),
                MessageToolCall(id="call_2", name="sum", arguments={"a": 3, "b": 4}),
            ]
        ]

    def test_tool_call_without_arguments(self):
        # No `input_json_delta` event arrives between the start and the stop.
        events = [
            *tool_use_events(0, "call_1", "current_time"),
            *end_events("tool_use"),
        ]

        assert tool_calls_of(events) == [
            MessageToolCall(id="call_1", name="current_time", arguments={})
        ]

    @pytest.mark.parametrize(
        "json_piece", ["", '{"a": 1', "{}"], ids=["empty", "cut", "valid"]
    )
    def test_tool_call_is_refused_when_the_answer_hits_the_token_limit(
        self, json_piece
    ):
        # Empty JSON is the trap: it looks like a call without arguments.
        chunks = parse_stream(
            [
                *tool_use_events(0, "call_1", "sum", json_piece),
                *end_events("max_tokens"),
            ]
        )

        # `next` proves that no chunk comes out before the error.
        with pytest.raises(UnexpectedStopReason, match="max_tokens"):
            next(chunks)

    def test_text_answer_that_hits_the_token_limit_is_kept(self):
        chunks = list(
            parse_stream([*text_events(0, "Paris is"), *end_events("max_tokens")])
        )

        assert chunks == [
            StreamChunk(content="Paris is"),
            StreamChunk(finish_reason="max_tokens", output_tokens=27),
            StreamChunk(done=True),
        ]

    def test_invalid_json_raises_an_error_that_names_the_tool(self):
        events = [
            *tool_use_events(0, "call_1", "sum", '{"a": 1'),
            *end_events("tool_use"),
        ]

        with pytest.raises(InvalidJsonLLMError, match="'sum'.*not valid JSON"):
            list(parse_stream(events))

    def test_stream_that_ends_after_some_text_raises(self):
        chunks = parse_stream(text_events(0, "Paris"))

        assert next(chunks) == StreamChunk(content="Paris")
        with pytest.raises(LLMError, match="interrupted"):
            next(chunks)

    def test_stream_that_ends_inside_a_tool_call_raises(self):
        # Without the last event, the block never closes.
        chunks = parse_stream(tool_use_events(0, "call_1", "sum", '{"a": 1')[:-1])

        with pytest.raises(LLMError, match="interrupted"):
            next(chunks)
