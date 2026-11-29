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


class Choice(BaseModel):
    delta: ChoiceMessage | None = None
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
