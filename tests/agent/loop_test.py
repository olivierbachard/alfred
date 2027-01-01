from collections.abc import Callable

import pytest

from alfred.agent.confirmation import ConfirmationGate
from alfred.agent.conversation import Conversation
from alfred.agent.exceptions import AgentStepsExceededError
from alfred.agent.loop import send_message
from alfred.agent.tools import ToolRegistry, ToolRunner, tool
from alfred.core.llm import (
    ChatResponse,
    LLMError,
    Message,
    MessageRole,
    ToolResultMessage,
)
from tests.fakes.confirmation import AlwaysApproveGate, ScriptedConfirmationGate
from tests.fakes.llm import (
    ScriptedChatProvider,
    text_response,
    tool_call,
    tool_calls_response,
)

SYSTEM_PROMPT = "You are a test assistant."
QUESTION = "What is 3 + 4?"


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def save(text: str) -> str:
    """Save a text: a tool with side effects, behind the gate."""
    return f"Saved: {text}"


# The runner tests in tools_test.py cover each outcome of one call: the gate,
# validation, and failing tools. These tests cover what the loop adds: it sends
# each result back with the id of its call, in order, and stops at max_steps.
@pytest.fixture
def registry() -> ToolRegistry:
    registry = ToolRegistry()
    tool(registry=registry, requires_confirmation=False)(add)
    tool(registry=registry, requires_confirmation=True)(save)
    return registry


def send_question(
    provider: ScriptedChatProvider,
    registry: ToolRegistry,
    max_steps: int = 10,
    gate: ConfirmationGate | None = None,
    conversation: Conversation | None = None,
    on_text_delta: Callable[[str], None] | None = None,
) -> ChatResponse:
    runner = ToolRunner(
        registry=registry, confirmation_gate=gate or AlwaysApproveGate()
    )
    if conversation is None:
        conversation = Conversation(SYSTEM_PROMPT)
    return send_message(
        prompt=QUESTION,
        provider=provider,
        tool_runner=runner,
        conversation=conversation,
        max_steps=max_steps,
        on_text_delta=on_text_delta,
    )


def tool_result_sent_on_second_call(provider: ScriptedChatProvider) -> Message:
    return provider.received_messages[1][-1]


class TestSendMessage:
    def test_returns_direct_answer_without_running_tools(self, registry):
        provider = ScriptedChatProvider([text_response("Hello")])

        response = send_question(provider, registry)

        assert response.content == "Hello"
        assert provider.call_count == 1
        assert provider.received_messages[0] == [
            Message(role=MessageRole.SYSTEM, content=SYSTEM_PROMPT),
            Message(role=MessageRole.USER, content=QUESTION),
        ]
        assert provider.received_tools[0] == registry.schemas()

    def test_second_call_receives_assistant_tool_calls_then_tool_result(self, registry):
        add_3_4 = tool_call("call_1", "add", a=3, b=4)
        provider = ScriptedChatProvider(
            [tool_calls_response(add_3_4), text_response("7")]
        )

        response = send_question(provider, registry)

        assert response.content == "7"
        assert provider.received_messages[1] == [
            Message(role=MessageRole.SYSTEM, content=SYSTEM_PROMPT),
            Message(role=MessageRole.USER, content=QUESTION),
            Message(role=MessageRole.ASSISTANT, content="", tool_calls=[add_3_4]),
            ToolResultMessage(content="7", tool_call_id="call_1"),
        ]

    def test_tool_results_carry_the_id_of_their_call(self, registry):
        # Ids out of alphabetical order: a result must follow its call, not a sort.
        provider = ScriptedChatProvider(
            [
                tool_calls_response(
                    tool_call("toolu_B", "add", a=10, b=1),
                    tool_call("toolu_A", "add", a=1, b=1),
                ),
                text_response("11 and 2"),
            ]
        )

        send_question(provider, registry)

        results = provider.received_messages[1][-2:]
        assert [(r.tool_call_id, r.content) for r in results] == [
            ("toolu_B", "11"),
            ("toolu_A", "2"),
        ]

    def test_unknown_tool_sends_error_text_back_and_continues(self, registry):
        provider = ScriptedChatProvider(
            [
                tool_calls_response(tool_call("call_1", "multiply", a=3, b=4)),
                text_response("Sorry."),
            ]
        )

        response = send_question(provider, registry)

        assert response.content == "Sorry."
        assert tool_result_sent_on_second_call(provider) == ToolResultMessage(
            content="No tool found in registry with name multiply",
            tool_call_id="call_1",
            is_error=True,
        )

    def test_asks_once_per_gated_call_and_a_refusal_cancels_only_its_call(
        self, registry
    ):
        gate = ScriptedConfirmationGate(answers=[True, False])
        provider = ScriptedChatProvider(
            [
                tool_calls_response(
                    tool_call("call_1", "save", text="first"),
                    tool_call("call_2", "add", a=1, b=1),
                    tool_call("call_3", "save", text="second"),
                ),
                text_response("Saved the first one."),
            ]
        )

        send_question(provider, registry, gate=gate)

        assert [name for name, _ in gate.questions] == ["save", "save"]
        first, second, third = provider.received_messages[1][-3:]
        assert first == ToolResultMessage(content="Saved: first", tool_call_id="call_1")
        assert second == ToolResultMessage(content="2", tool_call_id="call_2")
        assert third.tool_call_id == "call_3"
        assert third.is_error is False
        assert "The user declined this call to save" in third.content

    def test_raises_when_model_still_asks_for_tools_at_max_steps(self, registry):
        provider = ScriptedChatProvider(
            [
                tool_calls_response(tool_call(f"call_{i}", "add", a=1, b=1))
                for i in range(3)
            ]
        )

        with pytest.raises(AgentStepsExceededError, match="2"):
            send_question(provider, registry, max_steps=2)

    def test_max_steps_limits_the_number_of_model_calls(self, registry):
        # Script one response more than the loop may use: the fake raises if the
        # loop asks for it.
        provider = ScriptedChatProvider(
            [
                tool_calls_response(tool_call(f"call_{i}", "add", a=1, b=1))
                for i in range(4)
            ]
        )

        with pytest.raises(AgentStepsExceededError):
            send_question(provider, registry, max_steps=2)

        # The first model call isn't counted: max_steps=2 allows 3 model calls.
        assert provider.call_count == 3

    def test_streams_each_piece_of_text_and_ends_the_line_before_tools(self, registry):
        provider = ScriptedChatProvider(
            [
                tool_calls_response(
                    tool_call("call_1", "add", a=3, b=4), content="Let me see."
                ),
                # No text before this call, so no line to end.
                tool_calls_response(tool_call("call_2", "add", a=7, b=0)),
                text_response("It's 7."),
            ]
        )
        received: list[str] = []

        send_question(provider, registry, on_text_delta=received.append)

        assert received == ["Let ", "me ", "see.", "\n", "It's ", "7."]


class TestSendMessageHistory:
    @pytest.fixture
    def conversation(self) -> Conversation:
        """A conversation with one finished turn, which a rollback must keep."""
        conversation = Conversation(SYSTEM_PROMPT)
        conversation.add_user_message("Hi")
        conversation.add_assistant_message("Hello")
        return conversation

    @pytest.mark.parametrize(
        "error",
        [LLMError("server unreachable"), RuntimeError("bug")],
        ids=["llm_error", "unexpected_error"],
    )
    @pytest.mark.parametrize(
        "responses_before_error",
        [[], [tool_calls_response(tool_call("call_1", "add", a=3, b=4))]],
        ids=["on_first_call", "after_a_tool_call"],
    )
    def test_failed_model_call_restores_the_history(
        self, registry, conversation, responses_before_error, error
    ):
        before = conversation.get_messages()
        provider = ScriptedChatProvider([*responses_before_error, error])

        with pytest.raises(type(error)) as raised:
            send_question(provider, registry, conversation=conversation)

        assert raised.value is error
        assert provider.call_count == len(responses_before_error) + 1
        assert conversation.get_messages() == before

    def test_too_many_steps_restores_the_history(self, registry, conversation):
        before = conversation.get_messages()
        provider = ScriptedChatProvider(
            [
                tool_calls_response(tool_call(f"call_{i}", "add", a=1, b=1))
                for i in range(2)
            ]
        )

        with pytest.raises(AgentStepsExceededError):
            send_question(provider, registry, max_steps=1, conversation=conversation)

        assert conversation.get_messages() == before

    @pytest.mark.parametrize(
        "on_text_delta", [None, lambda text: None], ids=["complete", "streamed"]
    )
    def test_successful_turn_stays_in_the_history(
        self, registry, conversation, on_text_delta
    ):
        before = conversation.get_messages()
        calls = [
            tool_call("call_1", "add", a=3, b=4),
            tool_call("call_2", "add", a=5, b=6),
        ]
        answer = ChatResponse(
            content="7 and 11",
            finish_reason="end_turn",
            input_tokens=20,
            output_tokens=5,
        )
        provider = ScriptedChatProvider(
            [tool_calls_response(*calls, content="Let me see."), answer]
        )

        response = send_question(
            provider, registry, conversation=conversation, on_text_delta=on_text_delta
        )

        assert response == answer
        assert conversation.get_messages() == [
            *before,
            Message(role=MessageRole.USER, content=QUESTION),
            Message(
                role=MessageRole.ASSISTANT, content="Let me see.", tool_calls=calls
            ),
            ToolResultMessage(content="7", tool_call_id="call_1"),
            ToolResultMessage(content="11", tool_call_id="call_2"),
            Message(role=MessageRole.ASSISTANT, content="7 and 11"),
        ]
