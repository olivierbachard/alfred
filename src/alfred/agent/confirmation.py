from typing import Protocol

from pydantic import BaseModel


class ConfirmationGate(Protocol):
    def confirm(self, tool_name: str, arguments: BaseModel) -> bool: ...
