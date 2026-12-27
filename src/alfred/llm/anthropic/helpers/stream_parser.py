import json
from collections.abc import Iterable, Iterator
from typing import TypedDict

from anthropic.types import RawMessageStreamEvent

from alfred.core.llm import (
    InvalidJsonLLMError,
    LLMError,
    MessageToolCall,
    StreamChunk,
    UnexpectedStopReason,
)


class ToolInput(TypedDict):
    id: str
    name: str
    content: str


def parse_stream(events: Iterable[RawMessageStreamEvent]) -> Iterator[StreamChunk]:
    """Converts Anthropic stream events to neutral `StreamChunk` objects.

    Text comes out at once. Tool calls wait for the stop reason, because a call cut
    off by the token limit can look complete until then.
    """
    tool_inputs: dict[int, ToolInput] = {}

    for event in events:
        match event.type:
            case "message_start":
                yield StreamChunk(input_tokens=event.message.usage.input_tokens)

            case "content_block_start" if event.content_block.type == "tool_use":
                tool_inputs[event.index] = ToolInput(
                    id=event.content_block.id,
                    name=event.content_block.name,
                    content="",
                )

            case "content_block_delta" if event.delta.type == "text_delta":
                yield StreamChunk(content=event.delta.text)

            case "content_block_delta" if event.delta.type == "input_json_delta":
                tool_inputs[event.index]["content"] += event.delta.partial_json

            case "message_delta":
                if tool_inputs and event.delta.stop_reason != "tool_use":
                    raise UnexpectedStopReason(stop_reason=event.delta.stop_reason)

                for tool_input in tool_inputs.values():
                    try:
                        arguments = json.loads(tool_input["content"] or "{}")
                    except json.JSONDecodeError as e:
                        raise InvalidJsonLLMError(
                            tool_name=tool_input["name"],
                            invalid_json=tool_input["content"],
                        ) from e

                    yield StreamChunk(
                        tool_calls=[
                            MessageToolCall(
                                id=tool_input["id"],
                                name=tool_input["name"],
                                arguments=arguments,
                            )
                        ]
                    )

                yield StreamChunk(
                    finish_reason=event.delta.stop_reason,
                    input_tokens=event.usage.input_tokens if event.usage else None,
                    output_tokens=event.usage.output_tokens if event.usage else None,
                )

            case "message_stop":
                yield StreamChunk(done=True)
                return

    raise LLMError("Stream interrupted before done")
