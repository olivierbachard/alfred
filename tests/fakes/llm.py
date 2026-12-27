"""Fakes for the `LLMProvider` interface, shared across test files."""

from collections.abc import Iterator, Sequence

from alfred.core.llm import (
    ChatResponse,
    Message,
    MessageToolCall,
    StreamChunk,
    ToolSchema,
)


def tool_call(call_id: str, tool_name: str, /, **arguments) -> MessageToolCall:
    # Positional-only, so a tool argument can be called `name`.
    return MessageToolCall(id=call_id, name=tool_name, arguments=arguments)


def text_response(content: str) -> ChatResponse:
    return ChatResponse(
        content=content, finish_reason=None, input_tokens=None, output_tokens=None
    )


def tool_calls_response(*tool_calls: MessageToolCall) -> ChatResponse:
    return ChatResponse(
        content="",
        tool_calls=list(tool_calls),
        finish_reason=None,
        input_tokens=None,
        output_tokens=None,
    )


class ScriptedChatProvider:
    """Returns scripted responses in order and records what the caller sends.

    An exception in the script is raised instead of returned, to simulate a call that
    fails.

    Satisfies the `LLMProvider` protocol, so the caller can't tell it from a real
    adapter. No network.
    """

    def __init__(self, responses: Sequence[ChatResponse | Exception]):
        self._responses = list(responses)
        self.received_messages: list[list[Message]] = []
        self.received_tools: list[list[ToolSchema] | None] = []

    @property
    def call_count(self) -> int:
        return len(self.received_messages)

    def chat(
        self, messages: list[Message], tools: list[ToolSchema] | None = None
    ) -> ChatResponse:
        # Copy: the caller can keep appending to its history after this call.
        self.received_messages.append(list(messages))
        self.received_tools.append(tools)

        if not self._responses:
            raise AssertionError(
                f"ScriptedChatProvider ran out of responses on call {self.call_count}"
            )
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def chat_stream(self, messages: list[Message]) -> Iterator[StreamChunk]:
        raise AssertionError("ScriptedChatProvider doesn't stream")
