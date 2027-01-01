import logging

import typer

from alfred.agent.conversation import Conversation
from alfred.agent.exceptions import AgentStepsExceededError
from alfred.agent.loop import send_message
from alfred.agent.tools import ToolRegistrationError, ToolRegistry, ToolRunner, tool
from alfred.channels.confirmation_gate import TerminalConfirmationGate
from alfred.config import AppConfig, ConfigError, get_config
from alfred.core.llm import LLMError, LLMProvider
from alfred.llm.anthropic.llm_provider import AnthropicProvider
from alfred.llm.openai_compat.llm_provider import OpenAICompatProvider
from alfred.tools.calculator import calculate
from alfred.tools.clock import make_current_time
from alfred.tools.notes import make_notes_tools

app = typer.Typer()

SYSTEM_PROMPT = "You are a helpful assistant named Alfred."

logger = logging.getLogger(__name__)


def build_registry(config: AppConfig) -> ToolRegistry:

    registry = ToolRegistry()
    register_tool = tool(registry=registry, requires_confirmation=False)
    register_gated_tool = tool(registry=registry, requires_confirmation=True)

    register_tool(calculate)
    register_tool(make_current_time(zone_info=config.tools.time_zone))
    if config.tools.notes_path:
        recall, remember = make_notes_tools(
            notes_path=config.tools.notes_path, zone_info=config.tools.time_zone
        )
        register_tool(recall)
        register_gated_tool(remember)
    else:
        # Without the notes tools, a model may still answer "Noted!" and save
        # nothing, so tell the user why Alfred forgets.
        typer.echo(
            "Warning: notes are disabled, because config.toml has no tools.notes_path.",
            err=True,
        )

    return registry


def build_tool_runner(config: AppConfig) -> ToolRunner:
    try:
        registry = build_registry(config=config)
        tool_runner = ToolRunner(
            registry=registry, confirmation_gate=TerminalConfirmationGate()
        )
        return tool_runner
    except ToolRegistrationError as e:
        typer.echo(f"Config error: {e}", err=True)
        raise typer.Exit(code=1)


@app.callback()
def cli():
    """Ask an AI model questions from the command line."""


@app.command()
def ask(question: str):
    """Ask the model a single question and print the answer."""
    provider = _build_provider()
    config = get_config()
    tool_runner = build_tool_runner(config=config)

    try:
        conversation = Conversation(SYSTEM_PROMPT)
        response = send_message(
            prompt=question,
            provider=provider,
            tool_runner=tool_runner,
            conversation=conversation,
        )
    except AgentStepsExceededError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1)
    except LLMError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(code=1)
    except (typer.Abort, typer.Exit):
        # Control-flow signals, such as Ctrl+C at the confirmation prompt.
        raise
    except Exception:
        # A bug in Alfred: stop the run, keep the traceback in the log.
        logger.exception("ask failed")
        typer.echo("Error: Alfred stopped on an unexpected error.", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Response: {response.content}")
    typer.echo(f"Finish reason: {response.finish_reason}")


def _build_provider() -> LLMProvider:
    try:
        config = get_config()
    except ConfigError as e:
        typer.echo(f"Config error: {e}", err=True)
        raise typer.Exit(code=1)

    if config.provider == "anthropic":
        if not config.anthropic_api_key:
            typer.echo("Missing ANTHROPIC_API_KEY env variable", err=True)
            raise typer.Exit(code=1)
        return AnthropicProvider(api_key=config.anthropic_api_key, model=config.model)

    return OpenAICompatProvider(
        base_url=config.base_url,
        model=config.model,
        api_key=config.api_key,
    )


def _warn_turn_removed() -> None:
    typer.secho(
        "This question was removed from the conversation. "
        "Actions already done, such as a saved note, are not undone.",
        fg=typer.colors.YELLOW,
        bold=True,
        err=True,
    )


class _StreamPrinter:
    """Prints streamed text and remembers whether the cursor is in the middle of a line."""

    def __init__(self) -> None:
        self._line_open = False

    def write(self, text: str) -> None:
        typer.echo(text, nl=False)
        self._line_open = not text.endswith("\n")

    def end_line(self) -> None:
        if self._line_open:
            typer.echo()
            self._line_open = False


@app.command()
def chat():
    """Chat with the model over several turns. Type /exit to quit."""
    conversation: Conversation = Conversation(SYSTEM_PROMPT)
    provider = _build_provider()
    config = get_config()
    tool_runner = build_tool_runner(config=config)

    try:
        while True:
            message = typer.prompt("Enter your next message")
            message = message.strip()
            if not message:
                continue

            if message == "/exit":
                break

            printer = _StreamPrinter()
            try:
                response = send_message(
                    prompt=message,
                    provider=provider,
                    tool_runner=tool_runner,
                    conversation=conversation,
                    on_text_delta=printer.write,
                )
                printer.end_line()
                typer.echo(f"Finish reason: {response.finish_reason}")
                typer.echo(f"Input tokens: {response.input_tokens}")
                typer.echo(f"Output tokens: {response.output_tokens}")
            except (AgentStepsExceededError, LLMError) as e:
                printer.end_line()
                typer.echo(f"Error: {e}", err=True)
                _warn_turn_removed()
            except (typer.Abort, typer.Exit):
                # Control-flow signals, such as Ctrl+C at the confirmation prompt.
                raise
            except KeyboardInterrupt:
                raise typer.Abort()
            except Exception:
                printer.end_line()
                logger.exception("chat turn failed")
                typer.echo(
                    "Alfred got a bit confused by an unexpected error.", err=True
                )
                _warn_turn_removed()
    finally:
        typer.echo("\nGood bye! ")
