"""Fakes for the `LLMProvider` interface, shared across test files."""

from collections.abc import Iterator

from alfred.core.llm import ChatResponse, Message, StreamChunk, ToolSchema


class ScriptedChatProvider:
    """Returns scripted responses in order and records what the caller sends.

    Satisfies the `LLMProvider` protocol, so the caller can't tell it from a real
    adapter. No network.
    """

    def __init__(self, responses: list[ChatResponse]):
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
        return self._responses.pop(0)

    def chat_stream(self, messages: list[Message]) -> Iterator[StreamChunk]:
        raise AssertionError("ScriptedChatProvider doesn't stream")
