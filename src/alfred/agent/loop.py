from alfred.agent.conversation import Conversation
from alfred.agent.exceptions import AgentStepsExceededError
from alfred.agent.tools import ToolError, ToolRegistry
from alfred.core.llm import ChatResponse, LLMProvider


def send_message(
    prompt: str,
    provider: LLMProvider,
    tool_registry: ToolRegistry,
    conversation: Conversation,
    max_steps: int = 10,
) -> ChatResponse:
    conversation.add_user_message(prompt)
    response = provider.chat(
        messages=conversation.get_messages(), tools=tool_registry.schemas()
    )
    conversation.add_assistant_message(
        content=response.content, tool_calls=response.tool_calls
    )

    steps = 0

    while response.tool_calls:
        if steps >= max_steps:
            raise AgentStepsExceededError(max_steps)

        for tool_call in response.tool_calls:
            try:
                result = tool_registry.run(tool_call.name, tool_call.arguments)
            except ToolError as e:
                conversation.add_tool_result_message(
                    content=str(e), tool_call_id=tool_call.id, is_error=True
                )
            else:
                conversation.add_tool_result_message(
                    content=str(result), tool_call_id=tool_call.id
                )

        response = provider.chat(
            messages=conversation.get_messages(), tools=tool_registry.schemas()
        )
        conversation.add_assistant_message(
            content=response.content, tool_calls=response.tool_calls
        )
        steps += 1

    return response
