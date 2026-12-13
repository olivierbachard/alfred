import pytest

from alfred.agent.tools import ToolError, ToolRegistrationError, ToolRegistry, tool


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
        registered = registry.get_tool("multiply")
        assert registered.name == "multiply"
        assert registered.description == "Multiply two integers"
        assert registered.func is multiply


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
            registry_with_add_tool.register(registry_with_add_tool.get_tool("add"))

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

    def test_run_raises_when_tool_not_registered(self, registry_with_add_tool):
        with pytest.raises(
            ToolError, match="No tool found in registry with name multiply"
        ):
            registry_with_add_tool.run("multiply", {"a": 2, "b": 3})

    @pytest.mark.parametrize(
        ("arguments", "bad_field"),
        [
            pytest.param({"a": "a", "b": 3}, "a", id="wrong-type"),
            pytest.param({"a": 3}, "b", id="missing-argument"),
            pytest.param({"a": 2, "b": 3, "c": 4}, "c", id="extra-argument"),
        ],
    )
    def test_run_raises_and_names_field_when_arguments_are_invalid(
        self, registry_with_add_tool, arguments, bad_field
    ):
        with pytest.raises(
            ToolError, match=rf"Invalid tool call with parameters:\n- {bad_field}: "
        ):
            registry_with_add_tool.run("add", arguments)

    def test_run_raises_tool_error_when_tool_fails(self, registry_with_add_tool):
        @tool(registry=registry_with_add_tool)
        def boom(x: int) -> int:
            """Always fails."""
            raise ValueError("secret detail")

        with pytest.raises(
            ToolError, match="Tool 'boom' failed with ValueError"
        ) as exc_info:
            registry_with_add_tool.run("boom", {"x": 1})

        assert isinstance(exc_info.value.__cause__, ValueError)
        assert "secret detail" not in str(exc_info.value)

    def test_run_keeps_the_message_of_a_tool_error_raised_by_the_tool(
        self, registry_with_add_tool
    ):
        @tool(registry=registry_with_add_tool)
        def find_note(name: str) -> str:
            """Always reports a missing note."""
            raise ToolError(f"Note '{name}' not found")

        with pytest.raises(ToolError) as exc_info:
            registry_with_add_tool.run("find_note", {"name": "groceries"})

        assert str(exc_info.value) == "Note 'groceries' not found"

    def test_run_calls_correct_tool(self, registry_with_add_tool):
        result = registry_with_add_tool.run("add", {"a": 2, "b": 3})
        assert result == 5
