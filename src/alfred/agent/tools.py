import inspect
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, ValidationError, create_model
from pydantic.json_schema import GenerateJsonSchema

from alfred.core.llm import ToolSchema


class ToolError(Exception):
    pass


class ToolRegistrationError(ToolError):
    pass


class Tool(BaseModel):
    name: str
    description: str
    func: Callable
    arguments: type[BaseModel]


class ToolGenerateJsonSchema(GenerateJsonSchema):
    """Generate JSON schemas without the `title` annotations.

    The titles repeat the field names, so the model gains nothing from them and they cost tokens on every call.
    """

    def field_title_should_be_set(self, schema) -> bool:
        return False

    def generate(self, schema, mode="validation"):
        json_schema = super().generate(schema, mode=mode)
        json_schema.pop("title", None)
        return json_schema


class ToolRegistry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def register(self, tool: Tool):
        if not isinstance(tool, Tool):
            raise ToolRegistrationError(
                f"tool is not of type 'Tool' : {type(tool).__name__}"
            )

        if tool.name in self.tools:
            raise ToolRegistrationError(
                f"Tool with name {tool.name} is already registered"
            )

        self.tools[tool.name] = tool

    def get_tool(self, name: str) -> Tool | None:
        return self.tools.get(name)

    def schemas(self) -> list[ToolSchema]:
        output: list[ToolSchema] = []
        for t in self.tools.values():
            output.append(
                ToolSchema(
                    name=t.name,
                    description=t.description,
                    parameters=t.arguments.model_json_schema(
                        schema_generator=ToolGenerateJsonSchema
                    ),
                )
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
        except ToolError:
            # A tool raises ToolError on purpose, with a text meant for the model.
            raise
        except Exception as e:
            # Hide the message: it can carry paths, tokens, or data the model must not see.
            raise ToolError(f"Tool '{tool_name}' failed with {type(e).__name__}") from e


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


def tool(registry: ToolRegistry):
    def tool_f(f):
        doc = inspect.getdoc(f)
        if not doc:
            raise ToolRegistrationError(f"Missing docstring for function {f.__name__}")

        first_paragraph: str = doc.split("\n\n")[0]

        m = create_model_from_signature(f)
        _tool = Tool(name=f.__name__, description=first_paragraph, func=f, arguments=m)
        registry.register(_tool)
        return f

    return tool_f
