from anthropic.types import (
    AssistantMessageParam,
    MessageParam,
    SystemMessageParam,
    TextBlockParam,
    ToolParam,
    ToolResultBlockParam,
    ToolUseBlockParam,
    UserMessageParam,
)

from alfred.core.llm import Message, MessageRole, ToolSchema


class AnthropicRequestBuilder:
    def build_messages(self, messages: list[Message]) -> list[MessageParam]:

        message_params: list[MessageParam] = []
        tool_results_buffer: list[Message] = []
        for message in messages:
            if message.role == MessageRole.SYSTEM:
                continue

            if message.role == MessageRole.TOOL:
                tool_results_buffer.append(message)
                continue

            if len(tool_results_buffer) > 0:
                message_params.append(self._flush_tool_results(tool_results_buffer))
                tool_results_buffer.clear()

            message_params.append(self._to_message_param(message=message))

        if len(tool_results_buffer) > 0:
            message_params.append(self._flush_tool_results(tool_results_buffer))
            tool_results_buffer.clear()

        return message_params

    def build_tools(self, tools: list[ToolSchema]) -> list[ToolParam]:
        output: list[ToolParam] = []
        for tool in tools:
            t = ToolParam(
                name=tool["name"],
                description=tool["description"],
                input_schema=tool["parameters"],
            )
            output.append(t)
        return output

    def _flush_tool_results(self, messages: list[Message]) -> MessageParam:
        return UserMessageParam(
            content=[
                self._parse_tool_result_block_param(tool_result)
                for tool_result in messages
            ],
            role="user",
        )

    def _parse_tool_result_block_param(self, message: Message) -> ToolResultBlockParam:

        if not message.tool_call_id:
            raise ValueError("Invalid tool_result Message without tool_call_id")

        return ToolResultBlockParam(
            type="tool_result",
            tool_use_id=message.tool_call_id,
            content=message.content,
        )

    def _to_message_param(self, message: Message) -> MessageParam:
        if message.role == MessageRole.USER:
            return UserMessageParam(content=message.content, role="user")
        elif message.role == MessageRole.ASSISTANT:
            if message.tool_calls:
                blocks: list[TextBlockParam | ToolUseBlockParam] = []
                # The API rejects empty text blocks, so add the text only when
                # the model wrote some before its tool calls.
                if message.content:
                    blocks.append(TextBlockParam(type="text", text=message.content))
                blocks.extend(
                    ToolUseBlockParam(
                        type="tool_use",
                        id=tc.id,
                        name=tc.name,
                        input=tc.arguments,
                    )
                    for tc in message.tool_calls
                )
                return AssistantMessageParam(content=blocks, role="assistant")
            else:
                return AssistantMessageParam(content=message.content, role="assistant")
        elif message.role == MessageRole.SYSTEM:
            return SystemMessageParam(content=message.content, role="system")

        raise ValueError(f"Invalid MessageRole with value {message.role}")
