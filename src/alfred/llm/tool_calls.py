"""Tool call parsing shared by the provider adapters."""

import json
from dataclasses import dataclass

from alfred.core.llm import InvalidJsonLLMError, LLMError, MessageToolCall


def parse_tool_arguments(tool_name: str, raw_arguments: str) -> dict:
    """Parses the JSON string of tool arguments that the model sent.

    Local models often send invalid JSON, or valid JSON that is not an object.
    """
    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as e:
        raise InvalidJsonLLMError(
            tool_name=tool_name, invalid_json=raw_arguments
        ) from e

    if not isinstance(arguments, dict):
        raise LLMError(
            f"The model sent arguments for tool '{tool_name}' that are not a JSON "
            f"object: {raw_arguments!r}"
        )

    return arguments


@dataclass
class ToolCallBuilder:
    """Builds a tool call whose arguments arrive in pieces.

    A piece is not valid JSON alone, so `build` parses the arguments only once.
    """

    id: str
    name: str
    raw_arguments: str = ""

    def append_arguments(self, piece: str) -> None:
        self.raw_arguments += piece

    def build(self) -> MessageToolCall:
        # A tool without arguments can stream an empty string.
        arguments = parse_tool_arguments(self.name, self.raw_arguments or "{}")
        return MessageToolCall(id=self.id, name=self.name, arguments=arguments)
