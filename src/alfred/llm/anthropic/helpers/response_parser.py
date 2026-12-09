from anthropic.types import Message

from alfred.core.llm import ChatResponse, MessageToolCall


def parse_chat_response(response: Message) -> ChatResponse:
    """Converts an Anthropic chat completion to the neutral `ChatResponse`."""
    rsp_text = "".join(b.text for b in response.content if b.type == "text")
    tool_use_list = [block for block in response.content if block.type == "tool_use"]

    usage = response.usage

    tool_calls = [
        MessageToolCall(
            id=tc.id,
            name=tc.name,
            arguments=tc.input,
        )
        for tc in tool_use_list
    ]

    return ChatResponse(
        content=rsp_text,
        tool_calls=tool_calls or None,
        finish_reason=response.stop_reason,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
    )
