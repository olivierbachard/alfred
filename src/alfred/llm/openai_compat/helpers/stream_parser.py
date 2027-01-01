from collections.abc import Iterator
from typing import TypedDict

from alfred.core.llm import (
    LLMError,
    MessageToolCall,
    StreamChunk,
    UnexpectedStopReason,
)
from alfred.llm.openai_compat.helpers.response_parser import parse_tool_arguments
from alfred.llm.openai_compat.models import STREAM_DONE_TOKEN, OpenaiChatResponse


class ToolInput(TypedDict):
    id: str
    name: str
    content: str


def parse_stream(stream: Iterator[str]) -> Iterator[StreamChunk]:

    tool_inputs: dict[int, ToolInput] = {}

    for line in stream:
        line_data = line.removeprefix("data:").strip()

        if not line_data:
            continue

        if line_data == STREAM_DONE_TOKEN:
            yield StreamChunk(
                content="",
                done=True,
                finish_reason=None,
                input_tokens=None,
                output_tokens=None,
            )
            return

        line_json = OpenaiChatResponse.model_validate_json(line_data)
        choice = line_json.choices[0] if line_json.choices else None
        usage = line_json.usage if line_json.usage else None
        if not choice or choice.delta is None:
            yield StreamChunk(
                content="",
                done=False,
                finish_reason=choice.finish_reason if choice else None,
                input_tokens=usage.prompt_tokens if usage else None,
                output_tokens=usage.completion_tokens if usage else None,
            )
            continue

        if choice.delta.content:
            yield StreamChunk(
                content=choice.delta.content,
                done=False,
                input_tokens=usage.prompt_tokens if usage else None,
                output_tokens=usage.completion_tokens if usage else None,
            )

        if choice.delta.tool_calls:
            for tool_call in choice.delta.tool_calls:
                if tool_call.index in tool_inputs:
                    tool_inputs[tool_call.index]["content"] += (
                        tool_call.function.arguments
                    )
                else:
                    if tool_call.id is None or tool_call.function.name is None:
                        raise LLMError("A tool call started without an id or a name")
                    tool_inputs[tool_call.index] = ToolInput(
                        id=tool_call.id,
                        name=tool_call.function.name,
                        content=tool_call.function.arguments,
                    )

        if choice.finish_reason:
            if tool_inputs and choice.finish_reason == "length":
                raise UnexpectedStopReason(stop_reason=choice.finish_reason)

            if tool_inputs:
                for tool_input in tool_inputs.values():
                    arguments = parse_tool_arguments(
                        tool_input["name"], tool_input["content"] or "{}"
                    )

                    yield StreamChunk(
                        tool_calls=[
                            MessageToolCall(
                                id=tool_input["id"],
                                name=tool_input["name"],
                                arguments=arguments,
                            )
                        ]
                    )
                tool_inputs = {}

            yield StreamChunk(
                content="",
                done=False,
                finish_reason=choice.finish_reason,
                input_tokens=usage.prompt_tokens if usage else None,
                output_tokens=usage.completion_tokens if usage else None,
            )

    raise LLMError("Stream interrupted before done")
