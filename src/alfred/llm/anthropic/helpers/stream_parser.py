from collections.abc import Iterable, Iterator

from anthropic.types import RawMessageStreamEvent

from alfred.core.llm import LLMError, StreamChunk, UnexpectedStopReason
from alfred.llm.tool_calls import ToolCallBuilder


def parse_stream(events: Iterable[RawMessageStreamEvent]) -> Iterator[StreamChunk]:
    """Converts Anthropic stream events to neutral `StreamChunk` objects.

    Text comes out at once. Tool calls wait for the stop reason, because a call cut
    off by the token limit can look complete until then.
    """
    builders: dict[int, ToolCallBuilder] = {}

    for event in events:
        match event.type:
            case "message_start":
                yield StreamChunk(input_tokens=event.message.usage.input_tokens)

            case "content_block_start" if event.content_block.type == "tool_use":
                builders[event.index] = ToolCallBuilder(
                    id=event.content_block.id, name=event.content_block.name
                )

            case "content_block_delta" if event.delta.type == "text_delta":
                yield StreamChunk(content=event.delta.text)

            case "content_block_delta" if event.delta.type == "input_json_delta":
                builders[event.index].append_arguments(event.delta.partial_json)

            case "message_delta":
                if builders and event.delta.stop_reason != "tool_use":
                    raise UnexpectedStopReason(stop_reason=event.delta.stop_reason)

                if builders:
                    yield StreamChunk(
                        tool_calls=[builder.build() for builder in builders.values()]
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
