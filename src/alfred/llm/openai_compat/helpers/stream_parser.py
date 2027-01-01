from collections.abc import Iterable, Iterator

from alfred.core.llm import LLMError, StreamChunk, UnexpectedStopReason
from alfred.llm.openai_compat.models import (
    STREAM_DONE_TOKEN,
    OpenaiChatResponse,
    ToolCallDelta,
)
from alfred.llm.tool_calls import ToolCallBuilder


def parse_stream(lines: Iterable[str]) -> Iterator[StreamChunk]:
    """Converts the lines of an OpenAI-compatible stream to neutral `StreamChunk` objects."""
    builders: dict[int, ToolCallBuilder] = {}

    for chunk in _read_chunks(lines):
        if chunk.usage:
            yield StreamChunk(
                input_tokens=chunk.usage.prompt_tokens,
                output_tokens=chunk.usage.completion_tokens,
            )

        if not chunk.choices:
            continue
        choice = chunk.choices[0]

        if choice.delta and choice.delta.content:
            yield StreamChunk(content=choice.delta.content)

        if choice.delta and choice.delta.tool_calls:
            _add_pieces(builders, choice.delta.tool_calls)

        if choice.finish_reason:
            yield from _finish(builders, choice.finish_reason)

    yield StreamChunk(done=True)


def _read_chunks(lines: Iterable[str]) -> Iterator[OpenaiChatResponse]:
    for line in lines:
        data = line.removeprefix("data:").strip()
        if data == STREAM_DONE_TOKEN:
            return
        if data:
            yield OpenaiChatResponse.model_validate_json(data)

    raise LLMError("Stream interrupted before done")


def _add_pieces(
    builders: dict[int, ToolCallBuilder], pieces: list[ToolCallDelta]
) -> None:
    for piece in pieces:
        if piece.index not in builders:
            if piece.id is None or piece.function.name is None:
                raise LLMError("A tool call started without an id or a name")
            builders[piece.index] = ToolCallBuilder(
                id=piece.id, name=piece.function.name
            )
        builders[piece.index].append_arguments(piece.function.arguments)


def _finish(
    builders: dict[int, ToolCallBuilder], finish_reason: str
) -> Iterator[StreamChunk]:
    # Some servers send "stop" with valid calls, so only "length" means a cut-off call.
    if builders and finish_reason == "length":
        raise UnexpectedStopReason(stop_reason=finish_reason)

    if builders:
        yield StreamChunk(tool_calls=[builder.build() for builder in builders.values()])
    # A server can repeat the finish reason: the calls must come out only once.
    builders.clear()

    yield StreamChunk(finish_reason=finish_reason)
