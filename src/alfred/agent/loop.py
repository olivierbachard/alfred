from collections.abc import Callable

from alfred.agent.conversation import Conversation
from alfred.agent.exceptions import AgentStepsExceededError
from alfred.agent.tools import ToolRunner
from alfred.core.llm import (
    ChatResponse,
    LLMProvider,
    MessageToolCall,
)


def send_message(
    prompt: str,
    provider: LLMProvider,
    tool_runner: ToolRunner,
    conversation: Conversation,
    max_steps: int = 10,
    on_text_delta: Callable[[str], None] | None = None,
) -> ChatResponse:

    nb_messages_start = len(conversation)
    try:
        conversation.add_user_message(prompt)
        response = _call_model(
            provider=provider,
            conversation=conversation,
            tool_runner=tool_runner,
            on_text_delta=on_text_delta,
        )
        conversation.add_assistant_message(
            content=response.content, tool_calls=response.tool_calls
        )

        steps = 0

        while response.tool_calls:
            if steps >= max_steps:
                raise AgentStepsExceededError(max_steps)

            if on_text_delta and response.content:
                # Separate this text from a confirmation prompt or the next answer.
                on_text_delta("\n")

            for tool_call in response.tool_calls:
                result = tool_runner.execute(
                    tool_name=tool_call.name, raw_args=tool_call.arguments
                )
                conversation.add_tool_result_message(
                    content=result.content,
                    tool_call_id=tool_call.id,
                    is_error=result.is_error,
                )

            response = _call_model(
                provider=provider,
                conversation=conversation,
                tool_runner=tool_runner,
                on_text_delta=on_text_delta,
            )
            conversation.add_assistant_message(
                content=response.content, tool_calls=response.tool_calls
            )
            steps += 1

        return response
    except Exception:
        conversation.truncate(nb_messages_start)
        raise


def _call_model(
    provider: LLMProvider,
    conversation: Conversation,
    tool_runner: ToolRunner,
    on_text_delta: Callable[[str], None] | None = None,
) -> ChatResponse:

    if not on_text_delta:
        return provider.chat(
            messages=conversation.get_messages(), tools=tool_runner.registry.schemas()
        )

    rsp_content = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    tool_calls: list[MessageToolCall] = []
    finish_reason: str | None = None
    for chunk in provider.chat_stream(
        messages=conversation.get_messages(), tools=tool_runner.registry.schemas()
    ):
        rsp_content += chunk.content
        input_tokens = chunk.input_tokens if input_tokens is None else input_tokens
        output_tokens = chunk.output_tokens if output_tokens is None else output_tokens
        finish_reason = chunk.finish_reason if finish_reason is None else finish_reason
        tool_calls.extend(chunk.tool_calls or [])

        if chunk.content:
            on_text_delta(chunk.content)

        if chunk.done:
            break

    return ChatResponse(
        content=rsp_content,
        tool_calls=tool_calls or None,
        finish_reason=finish_reason,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
