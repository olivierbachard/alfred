from alfred.core.llm import ChatResponse, MessageToolCall
from alfred.llm.openai_compat.models import OpenaiChatResponse
from alfred.llm.tool_calls import parse_tool_arguments


def parse_chat_response(response: OpenaiChatResponse) -> ChatResponse:
    """Converts an OpenAI chat completion to the neutral `ChatResponse`."""
    choice = response.choices[0] if response.choices else None
    message = choice.message if choice else None
    usage = response.usage

    # Read the calls whenever they are present: some servers send them with a
    # finish reason of "stop", so the finish reason is not a reliable signal.
    tool_calls = [
        MessageToolCall(
            id=tc.id,
            name=tc.function.name,
            arguments=parse_tool_arguments(tc.function.name, tc.function.arguments),
        )
        for tc in (message.tool_calls or [] if message else [])
    ]

    return ChatResponse(
        content=(message.content or "") if message else "",
        tool_calls=tool_calls or None,
        finish_reason=choice.finish_reason if choice else None,
        input_tokens=usage.prompt_tokens if usage else None,
        output_tokens=usage.completion_tokens if usage else None,
    )
