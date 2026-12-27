from alfred.agent.conversation import Conversation
from alfred.agent.exceptions import AgentStepsExceededError
from alfred.agent.tools import ToolRunner
from alfred.core.llm import ChatResponse, LLMProvider


def send_message(
    prompt: str,
    provider: LLMProvider,
    tool_runner: ToolRunner,
    conversation: Conversation,
    max_steps: int = 10,
) -> ChatResponse:

    nb_messages_start = len(conversation)
    try:
        conversation.add_user_message(prompt)
        response = provider.chat(
            messages=conversation.get_messages(), tools=tool_runner.registry.schemas()
        )
        conversation.add_assistant_message(
            content=response.content, tool_calls=response.tool_calls
        )

        steps = 0

        while response.tool_calls:
            if steps >= max_steps:
                raise AgentStepsExceededError(max_steps)

            for tool_call in response.tool_calls:
                result = tool_runner.execute(
                    tool_name=tool_call.name, raw_args=tool_call.arguments
                )
                conversation.add_tool_result_message(
                    content=result.content,
                    tool_call_id=tool_call.id,
                    is_error=result.is_error,
                )

            response = provider.chat(
                messages=conversation.get_messages(),
                tools=tool_runner.registry.schemas(),
            )
            conversation.add_assistant_message(
                content=response.content, tool_calls=response.tool_calls
            )
            steps += 1

        return response
    except Exception:
        conversation.truncate(nb_messages_start)
        raise
