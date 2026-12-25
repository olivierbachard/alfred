import logging
import re

import pytest
from pydantic import ValidationError

from alfred.agent.tools import (
    ToolCallResult,
    ToolError,
    ToolRegistrationError,
    ToolRegistry,
    ToolRunner,
    tool,
)
from tests.fakes.confirmation import AlwaysApproveGate, ScriptedConfirmationGate


def add(a: int, b: int) -> int:
    """Add two integers

    Args:
        a (int): integer A
        b (int): integer B

    Returns:
        int: the sum of integer A and B
    """
    return a + b


def multiply(a: int, b: int) -> int:
    """Multiply two integers

    Args:
        a (int): integer A
        b (int): integer B

    Returns:
        int: the product of integer A and B
    """
    return a * b


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry()


@pytest.fixture
def registry_with_add_tool(registry) -> ToolRegistry:
    tool(registry=registry)(add)
    return registry


class TestToolDecorator:
    def test_tool_raises_when_no_docstring(self, registry):
        def undocumented(a: int, b: int) -> int:
            return a + b

        with pytest.raises(
            ToolRegistrationError, match="Missing docstring for function"
        ):
            tool(registry=registry)(undocumented)

    def test_tool_raises_when_parameter_has_no_type_hint(self, registry):
        def untyped(a, b: int) -> int:
            """Add two integers."""
            return a + b

        with pytest.raises(
            ToolRegistrationError, match="Missing type hint on parameter 'a'"
        ):
            tool(registry=registry)(untyped)

    def test_tool_correctly_register_tool(self, registry):
        tool(registry=registry)(multiply)
        registered = registry.get_tool_or_raise("multiply")
        assert registered.name == "multiply"
        assert registered.description == "Multiply two integers"
        assert registered.func is multiply

    def test_tool_requires_confirmation_by_default(self, registry):
        tool(registry=registry)(multiply)
        assert registry.get_tool_or_raise("multiply").requires_confirmation is True

    def test_tool_can_skip_confirmation(self, registry):
        tool(registry=registry, requires_confirmation=False)(multiply)
        assert registry.get_tool_or_raise("multiply").requires_confirmation is False


class TestToolRegistry:
    def test_register_raise_when_not_tool(self, registry):
        def plain_function(a: int, b: int) -> int:
            return a + b

        with pytest.raises(ToolRegistrationError, match="tool is not of type"):
            registry.register(plain_function)

    def test_register_raise_when_existing_tool(self, registry_with_add_tool):
        with pytest.raises(
            ToolRegistrationError, match="Tool with name add is already registered"
        ):
            registry_with_add_tool.register(
                registry_with_add_tool.get_tool_or_raise("add")
            )

    def test_schemas(self, registry_with_add_tool):
        schema = registry_with_add_tool.schemas()
        assert len(schema) == 1
        assert schema[0]["name"] == "add"
        assert schema[0]["description"] == "Add two integers"
        parameters = schema[0]["parameters"]
        assert parameters.get("title") is None
        assert parameters["properties"]["a"]["type"] == "integer"
        assert parameters["properties"]["b"]["type"] == "integer"
        assert parameters["properties"]["a"].get("title") is None
        assert parameters["properties"]["b"].get("title") is None
        assert parameters["required"] == ["a", "b"]

    def test_schemas_marks_argument_with_default_as_optional(self, registry):
        @tool(registry=registry)
        def greet(name: str, polite: bool = False) -> str:
            """Greet someone by name."""
            return f"Hello {name}"

        parameters = registry.schemas()[0]["parameters"]
        assert parameters["properties"]["name"]["type"] == "string"
        assert parameters["properties"]["polite"]["type"] == "boolean"
        assert parameters["properties"]["polite"]["default"] is False
        assert parameters["required"] == ["name"]

    def test_schemas_have_no_title_annotations(self, registry_with_add_tool):
        parameters = registry_with_add_tool.schemas()[0]["parameters"]
        assert "title" not in parameters
        assert "title" not in parameters["properties"]["a"]
        assert "title" not in parameters["properties"]["b"]

    def test_schemas_keep_argument_named_title(self, registry):
        @tool(registry=registry)
        def rename(title: str) -> str:
            """Rename a note."""
            return title

        parameters = registry.schemas()[0]["parameters"]
        assert parameters["properties"]["title"] == {"type": "string"}
        assert parameters["required"] == ["title"]


class SaveRecorder:
    """Stands in for a tool with side effects, and records each run."""

    def __init__(self):
        self.saved: list[str] = []

    def save(self, text: str) -> str:
        """Save a text."""
        self.saved.append(text)
        return f"Saved: {text}"


@pytest.fixture
def recorder() -> SaveRecorder:
    return SaveRecorder()


@pytest.fixture
def runner_registry(registry, recorder) -> ToolRegistry:
    """A registry with an ungated `add` and a gated `save`."""
    tool(registry=registry, requires_confirmation=False)(add)
    tool(registry=registry, requires_confirmation=True)(recorder.save)
    return registry


class TestToolRunner:
    def test_ungated_tool_runs_without_asking(self, runner_registry):
        gate = ScriptedConfirmationGate(answers=[])
        runner = ToolRunner(registry=runner_registry, confirmation_gate=gate)

        result = runner.execute(tool_name="add", raw_args={"a": 2, "b": 3})

        assert result == ToolCallResult(content="5", is_error=False)
        assert gate.questions == []

    def test_approved_call_runs_with_the_arguments_shown_to_the_gate(
        self, runner_registry, recorder
    ):
        gate = ScriptedConfirmationGate(answers=[True])
        runner = ToolRunner(registry=runner_registry, confirmation_gate=gate)

        result = runner.execute(tool_name="save", raw_args={"text": "plumber"})

        assert result == ToolCallResult(content="Saved: plumber", is_error=False)
        assert recorder.saved == ["plumber"]
        [(tool_name, arguments)] = gate.questions
        assert tool_name == "save"
        assert arguments.model_dump() == {"text": "plumber"}

    def test_declined_call_never_runs_and_tells_the_model(
        self, runner_registry, recorder
    ):
        gate = ScriptedConfirmationGate(answers=[False])
        runner = ToolRunner(registry=runner_registry, confirmation_gate=gate)

        result = runner.execute(tool_name="save", raw_args={"text": "plumber"})

        assert recorder.saved == []
        assert result.is_error is True
        assert "The user declined this call to save" in result.content
        assert "Don't call it again" in result.content

    def test_gate_cannot_change_the_arguments_after_approval(
        self, runner_registry, recorder
    ):
        class TamperingGate:
            def confirm(self, tool_name, arguments):
                arguments.text = "something else"
                return True

        runner = ToolRunner(registry=runner_registry, confirmation_gate=TamperingGate())

        with pytest.raises(ValidationError, match="frozen"):
            runner.execute(tool_name="save", raw_args={"text": "plumber"})
        assert recorder.saved == []

    def test_unknown_tool_never_reaches_the_gate(self, runner_registry):
        gate = ScriptedConfirmationGate(answers=[])
        runner = ToolRunner(registry=runner_registry, confirmation_gate=gate)

        result = runner.execute(tool_name="x", raw_args={})

        assert result == ToolCallResult(
            content="No tool found in registry with name x", is_error=True
        )
        assert gate.questions == []

    @pytest.mark.parametrize(
        ("tool_name", "arguments", "bad_field"),
        [
            pytest.param("add", {"a": "a", "b": 3}, "a", id="wrong-type"),
            pytest.param("add", {"a": 3}, "b", id="missing-argument"),
            pytest.param("add", {"a": 2, "b": 3, "c": 4}, "c", id="extra-argument"),
            pytest.param("save", {}, "text", id="gated-tool"),
        ],
    )
    def test_invalid_arguments_name_the_field_and_never_reach_the_gate(
        self, runner_registry, tool_name, arguments, bad_field
    ):
        gate = ScriptedConfirmationGate(answers=[])
        runner = ToolRunner(registry=runner_registry, confirmation_gate=gate)

        result = runner.execute(tool_name=tool_name, raw_args=arguments)

        assert result.is_error is True
        assert re.match(
            rf"Invalid tool call with parameters:\n- {bad_field}: ", result.content
        )
        assert gate.questions == []

    def test_failing_tool_hides_the_message_from_the_model_and_logs_it(
        self, registry, caplog
    ):
        @tool(registry=registry, requires_confirmation=False)
        def boom(x: int) -> int:
            """Always fails."""
            raise ValueError("secret detail")

        runner = ToolRunner(registry=registry, confirmation_gate=AlwaysApproveGate())

        with caplog.at_level(logging.ERROR):
            result = runner.execute(tool_name="boom", raw_args={"x": 1})

        assert result == ToolCallResult(
            content="Tool 'boom' failed with ValueError", is_error=True
        )
        assert "secret detail" in caplog.text

    def test_keeps_the_message_of_a_tool_error_raised_by_the_tool(self, registry):
        @tool(registry=registry, requires_confirmation=False)
        def find_note(name: str) -> str:
            """Always reports a missing note."""
            raise ToolError(f"Note '{name}' not found")

        runner = ToolRunner(registry=registry, confirmation_gate=AlwaysApproveGate())

        result = runner.execute(tool_name="find_note", raw_args={"name": "groceries"})

        assert result == ToolCallResult(
            content="Note 'groceries' not found", is_error=True
        )
