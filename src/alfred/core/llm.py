from collections.abc import Iterator
from enum import StrEnum
from typing import Protocol, TypedDict

from pydantic import BaseModel


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class FinishReason(StrEnum):
    END_TURN = "end_turn"
    TOOL_CALLS = "tool_calls"


class MessageToolCall(BaseModel):
    id: str
    name: str
    arguments: dict


class Message(BaseModel):
    role: MessageRole
    content: str
    tool_calls: list[MessageToolCall] | None = None
    tool_call_id: str | None = None


class ChatResponse(BaseModel):
    content: str
    tool_calls: list[MessageToolCall] | None = None
    finish_reason: str | None
    input_tokens: int | None
    output_tokens: int | None


class StreamChunk(BaseModel):
    content: str
    done: bool
    finish_reason: str | None
    input_tokens: int | None
    output_tokens: int | None


class ToolSchema(TypedDict):
    name: str
    description: str
    parameters: dict


class LLMError(Exception):
    pass


class LLMProvider(Protocol):
    def chat(
        self, messages: list[Message], tools: list[ToolSchema] | None = None
    ) -> ChatResponse: ...

    def chat_stream(self, messages: list[Message]) -> Iterator[StreamChunk]: ...
