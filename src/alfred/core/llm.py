from collections.abc import Iterator
from enum import StrEnum
from typing import Literal, Protocol, TypedDict

from pydantic import BaseModel, Field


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


class ToolResultMessage(Message):
    role: Literal[MessageRole.TOOL] = Field(default=MessageRole.TOOL, frozen=True)  # pyright: ignore[reportIncompatibleVariableOverride]
    tool_call_id: str = Field(min_length=1)  # pyright: ignore[reportIncompatibleVariableOverride, reportGeneralTypeIssues]
    is_error: bool = False


class ChatResponse(BaseModel):
    content: str
    tool_calls: list[MessageToolCall] | None = None
    finish_reason: str | None
    input_tokens: int | None
    output_tokens: int | None


class StreamChunk(BaseModel):
    content: str = ""
    tool_calls: list[MessageToolCall] | None = None
    done: bool = False
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class ToolSchema(TypedDict):
    name: str
    description: str
    parameters: dict


class LLMError(Exception):
    pass


class InvalidJsonLLMError(LLMError):
    def __init__(self, tool_name: str, invalid_json: str) -> None:
        super().__init__(
            f"The model sent arguments for tool '{tool_name}' that are not valid "
            f"JSON: {invalid_json!r}"
        )
        self.invalid_json = invalid_json


class UnexpectedStopReason(LLMError):
    def __init__(self, stop_reason: str | None) -> None:
        super().__init__(
            "The answer stopped before the tool call was complete "
            f"(stop reason: {stop_reason})"
        )
        self.stop_reason = stop_reason


class LLMProvider(Protocol):
    def chat(
        self, messages: list[Message], tools: list[ToolSchema] | None = None
    ) -> ChatResponse: ...

    def chat_stream(
        self, messages: list[Message], tools: list[ToolSchema] | None = None
    ) -> Iterator[StreamChunk]: ...
