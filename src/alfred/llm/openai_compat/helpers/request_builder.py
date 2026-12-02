import json

from alfred.core.llm import Message, ToolSchema
from alfred.llm.openai_compat.models import OpenaiRequestTool, OpenaiRequestToolFunction


class OpenaiRequestBuilder:
    """
    A class to build requests for OpenAI API.
    """

    def __init__(self, model: str):
        self.model = model

    def build_message_body(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        stream: bool = False,
        include_usage: bool = False,
    ) -> dict:
        body: dict = {
            "model": self.model,
            "messages": [self._build_message(msg) for msg in messages],
        }
        if tools:
            body["tools"] = [t.model_dump() for t in self._build_tools(tools=tools)]

        if stream:
            body["stream"] = True

        if include_usage:
            body["stream_options"] = {"include_usage": True}

        return body

    def _build_tools(
        self, tools: list[ToolSchema] | None = None
    ) -> list[OpenaiRequestTool]:
        if tools is None:
            return []

        output: list[OpenaiRequestTool] = []
        for tool in tools:
            req_tool = OpenaiRequestTool(
                type="function",
                function=OpenaiRequestToolFunction(
                    name=tool["name"],
                    description=tool["description"],
                    parameters=tool["parameters"],
                ),
            )
            output.append(req_tool)
        return output

    def _build_message(self, message: Message) -> dict:
        """Converts a neutral message to the OpenAI chat message format."""
        output: dict = {"role": message.role.value, "content": message.content}

        if message.tool_calls:
            output["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        # The API expects the arguments as a JSON string.
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in message.tool_calls
            ]

        if message.tool_call_id:
            output["tool_call_id"] = message.tool_call_id

        return output
