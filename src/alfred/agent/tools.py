import inspect
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, ValidationError, create_model


class ToolError(Exception):
    pass


class ToolRegistrationError(ToolError):
    pass


class Tool(BaseModel):
    name: str
    description: str
    func: Callable
    arguments: type[BaseModel]


class ToolRegistry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def register(self, name: str, tool: Tool):
        if name in self.tools:
            raise ToolRegistrationError(f"Tool with name {name} is already registered")

        self.tools[name] = tool

    def get_tool(self, name: str) -> Tool | None:
        return self.tools.get(name)

    def schemas(self) -> list[dict]:
        output = []
        for t in self.tools.values():
            output.append(
                {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.arguments.model_json_schema(),
                }
            )

        return output

    def run(self, tool_name: str, args: dict):
        tool = self.get_tool(tool_name)
        if not tool:
            raise ToolError(f"No tool found in registry with name {tool_name}")

        try:
            validated_args = tool.arguments.model_validate(args)
        except ValidationError as e:
            errors = e.errors()
            lines: list[str] = []
            for err in errors:
                lines.append(
                    f"- {'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                )
            details = "\n".join(lines)
            raise ToolError(f"Invalid tool call with parameters:\n{details}") from e

        try:
            return tool.func(**validated_args.model_dump())
        except Exception as e:
            raise ToolError(
                f"Tool '{tool_name}' failed with {type(e).__name__}"
            ) from e


registry = ToolRegistry()


def create_model_from_signature(func: Callable) -> type[BaseModel]:
    """Create pydantic model from function signature."""
    f_name = func.__name__
    sig = inspect.signature(func)
    fields = {}

    for name, param in sig.parameters.items():
        if param.annotation is inspect.Parameter.empty:
            raise ToolRegistrationError(
                f"Missing type hint on parameter '{name}' for tool '{f_name}'"
            )

        default = param.default if param.default is not inspect.Parameter.empty else ...
        fields[name] = (param.annotation, default)

    config = ConfigDict(extra="forbid")
    model = create_model(f"{f_name.capitalize()}Model", **fields, __config__=config)
    return model


def tool(f):
    doc = inspect.getdoc(f)
    if not doc:
        raise ToolRegistrationError(f"Missing docstring for function {f.__name__}")

    first_paragraph: str = doc.split("\n\n")[0]

    m = create_model_from_signature(f)
    _tool = Tool(name=f.__name__, description=first_paragraph, func=f, arguments=m)
    registry.register(f.__name__, _tool)
    return f


@tool
def add(a: int, b: int) -> int:
    """Add two integers

    Args:
        a (int): integer A
        b (int): integer B

    Returns:
        int: the sum of integer A and B
    """
    return a + b