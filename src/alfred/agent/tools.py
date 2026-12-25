import inspect
from collections.abc import Callable
from logging import getLogger

from pydantic import BaseModel, ConfigDict, ValidationError, create_model
from pydantic.json_schema import GenerateJsonSchema

from alfred.agent.confirmation import ConfirmationGate
from alfred.core.llm import ToolSchema

logger = getLogger(__name__)


class ToolError(Exception):
    pass


class ToolRegistrationError(ToolError):
    pass


class Tool(BaseModel):
    name: str
    description: str
    func: Callable
    arguments: type[BaseModel]
    requires_confirmation: bool = True


class ToolCallResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    content: str
    is_error: bool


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

    def get_tool_or_raise(self, name: str) -> Tool:
        tool = self.tools.get(name)
        if not tool:
            raise ToolError(f"No tool found in registry with name {name}")
        return tool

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


class ToolRunner:
    def __init__(
        self, registry: ToolRegistry, confirmation_gate: ConfirmationGate
    ) -> None:
        self._registry = registry
        self._gate = confirmation_gate

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    def _validate_arguments(self, tool: Tool, args: dict) -> BaseModel:
        try:
            validated_args = tool.arguments.model_validate(args)
            return validated_args
        except ValidationError as e:
            errors = e.errors()
            lines: list[str] = []
            for err in errors:
                lines.append(
                    f"- {'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                )
            details = "\n".join(lines)
            raise ToolError(f"Invalid tool call with parameters:\n{details}") from e

    def execute(self, tool_name: str, raw_args: dict) -> ToolCallResult:
        try:
            tool = self._registry.get_tool_or_raise(tool_name)
            coerced_args = self._validate_arguments(tool=tool, args=raw_args)
        except ToolError as e:
            return ToolCallResult(content=str(e), is_error=True)

        can_run = not tool.requires_confirmation or self._gate.confirm(
            tool_name=tool.name, arguments=coerced_args
        )

        if not can_run:
            logger.info(
                "Tool call to %s declined: %r",
                tool.name,
                coerced_args.model_dump(),
            )
            # Not an error: nothing failed. With is_error=True, Anthropic told the
            # user that "the save action failed" instead of saying they declined.
            return ToolCallResult(
                content=f"The user declined this call to {tool.name}. Don't call it again unless the user asks.",
                is_error=False,
            )

        try:
            result = tool.func(**coerced_args.model_dump())
            return ToolCallResult(content=str(result), is_error=False)
        except ToolError as e:
            # A tool raises ToolError on purpose, with a text meant for the model.
            return ToolCallResult(content=str(e), is_error=True)
        except Exception as e:
            # Hide the message: it can carry paths, tokens, or data the model must not see.
            logger.exception("Tool %s failed", tool.name)
            return ToolCallResult(
                content=f"Tool '{tool.name}' failed with {type(e).__name__}",
                is_error=True,
            )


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

    config = ConfigDict(extra="forbid", frozen=True)
    model = create_model(f"{f_name.capitalize()}Model", **fields, __config__=config)
    return model


def tool(registry: ToolRegistry, requires_confirmation: bool = True):
    def tool_f(f):
        doc = inspect.getdoc(f)
        if not doc:
            raise ToolRegistrationError(f"Missing docstring for function {f.__name__}")

        first_paragraph: str = doc.split("\n\n")[0]

        m = create_model_from_signature(f)
        _tool = Tool(
            name=f.__name__,
            description=first_paragraph,
            func=f,
            arguments=m,
            requires_confirmation=requires_confirmation,
        )
        registry.register(_tool)
        return f

    return tool_f
