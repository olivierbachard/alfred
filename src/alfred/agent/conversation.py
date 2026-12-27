from alfred.core.llm import Message, MessageRole, MessageToolCall, ToolResultMessage


class Conversation:
    def __init__(self, system_prompt: str):
        self.messages: list[Message] = [
            Message(role=MessageRole.SYSTEM, content=system_prompt)
        ]

    def add_user_message(self, content: str):
        self.messages.append(Message(role=MessageRole.USER, content=content))

    def add_assistant_message(
        self,
        content: str,
        tool_calls: list[MessageToolCall] | None = None,
    ):
        self.messages.append(
            Message(
                role=MessageRole.ASSISTANT,
                content=content,
                tool_calls=tool_calls,
            )
        )

    def add_tool_result_message(
        self, content: str, tool_call_id: str, is_error: bool = False
    ):
        self.messages.append(
            ToolResultMessage(
                content=content,
                tool_call_id=tool_call_id,
                is_error=is_error,
            )
        )

    def remove_last_message(self):
        # prevent removing the first message which system prompt
        if len(self.messages) > 1:
            self.messages = self.messages[:-1]

    def truncate(self, length: int):
        """Keep the first `length` messages and remove the ones added after them."""
        if length < 1:
            raise ValueError("Cannot remove the system prompt")

        self.messages = self.messages[:length]

    def get_messages(self):
        return list(self.messages)

    def __len__(self) -> int:
        return len(self.messages)
