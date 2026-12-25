import sys

import typer
from pydantic import BaseModel


class TerminalConfirmationGate:
    def confirm(self, tool_name: str, arguments: BaseModel) -> bool:
        if not sys.stdin.isatty():
            return False

        # repr() shows the exact value the tool receives, line breaks included.
        lines = [f"Alfred wants to run {tool_name}:"]
        lines += [
            f"  {name}: {value!r}" for name, value in arguments.model_dump().items()
        ]
        lines.append("Allow?")

        return typer.confirm("\n".join(lines))
