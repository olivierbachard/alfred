from pydantic import BaseModel

STREAM_DONE_TOKEN = "[DONE]"


class PromptUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int


class OpenaiToolCallFunction(BaseModel):
    name: str
    """Name of the function to call"""
    arguments: str
    """JSON representing the arguments to pass to the function"""


class OpenaiToolCall(BaseModel):
    """Openai response a single tool call"""

    id: str
    index: int
    type: str
    function: OpenaiToolCallFunction


class ChoiceMessage(BaseModel):
    content: str | None = None
    role: str | None = None
    tool_calls: list[OpenaiToolCall] | None = None


class ToolCallFunctionDelta(BaseModel):
    name: str | None = None
    arguments: str = ""


class ToolCallDelta(BaseModel):
    """One piece of a streamed tool call.

    Only the first piece of a call has the id, the type, and the function name.
    """

    index: int
    id: str | None = None
    type: str | None = None
    function: ToolCallFunctionDelta


class ChoiceDelta(BaseModel):
    content: str | None = None
    role: str | None = None
    tool_calls: list[ToolCallDelta] | None = None


class Choice(BaseModel):
    delta: ChoiceDelta | None = None
    message: ChoiceMessage | None = None
    finish_reason: str | None = None


class OpenaiRequestToolFunction(BaseModel):
    name: str
    description: str
    parameters: dict


class OpenaiRequestTool(BaseModel):
    type: str
    function: OpenaiRequestToolFunction


class OpenaiChatResponse(BaseModel):
    choices: list[Choice]
    usage: PromptUsage | None = None
