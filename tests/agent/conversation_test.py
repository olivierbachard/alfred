import pytest

from alfred.agent.conversation import Conversation
from alfred.core.llm import MessageRole, MessageToolCall, ToolResultMessage


class TestConversation:
    def setup_method(self):
        self.conversation = Conversation(system_prompt="your are an assistant.")

    def test_ctor_initialize_with_system_prompt(self):
        conversation_messages = self.conversation.get_messages()
        assert len(conversation_messages) == 1
        assert conversation_messages[0].role == MessageRole.SYSTEM
        assert conversation_messages[0].content == "your are an assistant."

    def test_add_user_message(self):
        self.conversation.add_user_message("what is the capital of France ?")
        conversation_messages = self.conversation.get_messages()
        assert len(conversation_messages) == 2
        assert conversation_messages[1].role == MessageRole.USER
        assert conversation_messages[1].content == "what is the capital of France ?"

    def test_add_assistant_message(self):
        self.conversation.add_assistant_message("Please ask a question")
        conversation_messages = self.conversation.get_messages()
        assert len(conversation_messages) == 2
        assert conversation_messages[1].role == MessageRole.ASSISTANT
        assert conversation_messages[1].content == "Please ask a question"

    def test_remove_last_message(self):
        self.conversation.add_user_message("what is the capital of France ?")
        assert len(self.conversation.get_messages()) == 2
        self.conversation.remove_last_message()
        conversation_messages = self.conversation.get_messages()
        assert len(conversation_messages) == 1
        assert conversation_messages[0].role == MessageRole.SYSTEM

    def test_remove_last_message_dont_delete_system_prompt(self):
        self.conversation.remove_last_message()
        self.conversation.remove_last_message()
        conversation_messages = self.conversation.get_messages()
        assert len(conversation_messages) == 1
        assert conversation_messages[0].role == MessageRole.SYSTEM

    def test_truncate_keeps_the_first_messages(self):
        self.conversation.add_user_message("first question")
        self.conversation.add_assistant_message("first answer")
        self.conversation.add_user_message("second question")

        self.conversation.truncate(2)

        assert [m.content for m in self.conversation.get_messages()] == [
            "your are an assistant.",
            "first question",
        ]

    def test_truncate_to_the_current_length_removes_nothing(self):
        self.conversation.add_user_message("first question")
        before = self.conversation.get_messages()

        self.conversation.truncate(len(self.conversation))

        assert self.conversation.get_messages() == before

    @pytest.mark.parametrize("length", [0, -1])
    def test_truncate_refuses_to_remove_the_system_prompt(self, length):
        self.conversation.add_user_message("first question")
        before = self.conversation.get_messages()

        with pytest.raises(ValueError, match="system prompt"):
            self.conversation.truncate(length)

        assert self.conversation.get_messages() == before

    def test_get_messages_should_return_new_copy(self):
        assert self.conversation.get_messages() is not self.conversation.get_messages()

    def test_add_assistant_message_with_tool_calls(self):
        tools = [
            MessageToolCall(id="toolu_A", name="add", arguments={"a": 3, "b": 4}),
            MessageToolCall(
                id="toolu_B", name="substract", arguments={"a": 10, "b": 8}
            ),
        ]

        self.conversation.add_assistant_message("tools definition", tool_calls=tools)
        conversation_messages = self.conversation.get_messages()
        assert len(conversation_messages) == 2
        assert conversation_messages[-1].role == MessageRole.ASSISTANT
        assert conversation_messages[-1].content == "tools definition"
        assert conversation_messages[-1].tool_calls == tools

    @pytest.mark.parametrize("is_error", [False, True])
    def test_add_tool_result_message(self, is_error):
        self.conversation.add_tool_result_message(
            content="result is 15", tool_call_id="toolu_A", is_error=is_error
        )
        message = self.conversation.get_messages()[-1]
        assert isinstance(message, ToolResultMessage)
        assert message.role == MessageRole.TOOL
        assert message.content == "result is 15"
        assert message.tool_call_id == "toolu_A"
        assert message.is_error == is_error
