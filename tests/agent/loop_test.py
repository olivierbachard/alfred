import pytest

from alfred.agent.confirmation import ConfirmationGate
from alfred.agent.conversation import Conversation
from alfred.agent.exceptions import AgentStepsExceededError
from alfred.agent.loop import send_message
from alfred.agent.tools import ToolRegistry, ToolRunner, tool
from alfred.core.llm import (
    ChatResponse,
    Message,
    MessageRole,
    MessageToolCall,
    ToolResultMessage,
)
from tests.fakes.confirmation import AlwaysApproveGate, ScriptedConfirmationGate
from tests.fakes.llm import ScriptedChatProvider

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


def tool_call(call_id: str, tool_name: str, /, **arguments) -> MessageToolCall:
    # Positional-only, so a tool argument can be called `name`.
    return MessageToolCall(id=call_id, name=tool_name, arguments=arguments)


def text_response(content: str) -> ChatResponse:
    return ChatResponse(
        content=content, finish_reason=None, input_tokens=None, output_tokens=None
    )


def tool_calls_response(*tool_calls: MessageToolCall) -> ChatResponse:
    return ChatResponse(
        content="",
        tool_calls=list(tool_calls),
        finish_reason=None,
        input_tokens=None,
        output_tokens=None,
    )


def send_question(
    provider: ScriptedChatProvider,
    registry: ToolRegistry,
    max_steps: int = 10,
    gate: ConfirmationGate | None = None,
) -> ChatResponse:
    runner = ToolRunner(
        registry=registry, confirmation_gate=gate or AlwaysApproveGate()
    )
    return send_message(
        prompt=QUESTION,
        provider=provider,
        tool_runner=runner,
        conversation=Conversation(SYSTEM_PROMPT),
        max_steps=max_steps,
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

    def test_runs_one_tool_call_and_returns_final_answer(self, registry):
        provider = ScriptedChatProvider(
            [
                tool_calls_response(tool_call("call_1", "add", a=3, b=4)),
                text_response("The result is 7."),
            ]
        )

        response = send_question(provider, registry)

        assert response.content == "The result is 7."
        assert provider.call_count == 2

    def test_second_call_receives_assistant_tool_calls_then_tool_result(self, registry):
        add_3_4 = tool_call("call_1", "add", a=3, b=4)
        provider = ScriptedChatProvider(
            [tool_calls_response(add_3_4), text_response("7")]
        )

        send_question(provider, registry)

        assert provider.received_messages[1] == [
            Message(role=MessageRole.SYSTEM, content=SYSTEM_PROMPT),
            Message(role=MessageRole.USER, content=QUESTION),
            Message(role=MessageRole.ASSISTANT, content="", tool_calls=[add_3_4]),
            ToolResultMessage(content="7", tool_call_id="call_1"),
        ]

    def test_runs_two_tool_calls_of_one_turn_in_order(self, registry):
        provider = ScriptedChatProvider(
            [
                tool_calls_response(
                    tool_call("call_1", "add", a=3, b=4),
                    tool_call("call_2", "add", a=5, b=8),
                ),
                text_response("7 and 13"),
            ]
        )

        send_question(provider, registry)

        # Both calls of one response run before the next model call.
        assert provider.call_count == 2
        assert provider.received_messages[1][-2:] == [
            ToolResultMessage(content="7", tool_call_id="call_1"),
            ToolResultMessage(content="13", tool_call_id="call_2"),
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
        assert third.is_error is True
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
