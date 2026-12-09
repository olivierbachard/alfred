from collections.abc import Iterator

import anthropic
import httpx2
from anthropic import Anthropic, omit

from alfred.core.llm import (
    ChatResponse,
    LLMError,
    Message,
    MessageRole,
    StreamChunk,
    ToolSchema,
)
from alfred.llm.anthropic.helpers.request_builder import AnthropicRequestBuilder
from alfred.llm.anthropic.helpers.response_parser import parse_chat_response


class AnthropicProvider:
    def __init__(
        self,
        model: str,
        api_key: str | None,
        max_tokens: int | None = None,
        req_builder: AnthropicRequestBuilder | None = None,
    ):
        self._model = model
        self._client = Anthropic(api_key=api_key)
        self._max_tokens = max_tokens or 1024
        self.req_builder = req_builder or AnthropicRequestBuilder()

    def chat(
        self, messages: list[Message], tools: list[ToolSchema] | None = None
    ) -> ChatResponse:

        try:
            system_message = next(
                (m.content for m in messages if m.role == MessageRole.SYSTEM),
                omit,
            )

            input_messages = self.req_builder.build_messages(
                [m for m in messages if m.role != MessageRole.SYSTEM]
            )
            tools_param = None
            if tools:
                tools_param = self.req_builder.build_tools(tools=tools)

            rsp = self._client.messages.create(
                max_tokens=self._max_tokens,
                messages=input_messages,
                model=self._model,
                system=system_message,
                tools=tools_param if tools_param else omit,
            )

            return parse_chat_response(rsp)
        except anthropic.APIConnectionError as e:
            raise LLMError(f"The server could not be reached: {e}") from e
        except anthropic.APIStatusError as e:
            raise LLMError(
                f"{e.request.url} returned {e.response.status_code}: {e.response.text}"
            ) from e

    def chat_stream(self, messages: list[Message]) -> Iterator[StreamChunk]:
        try:
            system_message = next(
                (m.content for m in messages if m.role == MessageRole.SYSTEM),
                omit,
            )

            input_messages = self.req_builder.build_messages(messages)

            with self._client.messages.create(
                max_tokens=self._max_tokens,
                messages=input_messages,
                model=self._model,
                system=system_message,
                stream=True,
            ) as stream:
                finished = False
                for event in stream:
                    if event.type == "message_start":
                        yield StreamChunk(
                            content="",
                            done=False,
                            finish_reason=None,
                            input_tokens=event.message.usage.input_tokens,
                            output_tokens=None,
                        )
                        continue

                    if event.type == "message_stop":
                        finished = True
                        yield StreamChunk(
                            content="",
                            done=True,
                            finish_reason=None,
                            input_tokens=None,
                            output_tokens=None,
                        )
                        break

                    if (
                        event.type == "content_block_delta"
                        and event.delta.type == "text_delta"
                    ):
                        yield StreamChunk(
                            content=event.delta.text,
                            done=False,
                            finish_reason=None,
                            input_tokens=None,
                            output_tokens=None,
                        )
                        continue

                    if (
                        event.type == "message_delta"
                        and event.delta.stop_reason is not None
                    ):
                        yield StreamChunk(
                            content="",
                            done=False,
                            finish_reason=event.delta.stop_reason,
                            input_tokens=event.usage.input_tokens
                            if event.usage
                            else None,
                            output_tokens=event.usage.output_tokens
                            if event.usage
                            else None,
                        )
                        continue

            if not finished:
                raise LLMError("Stream interrupted before done")

        except anthropic.APIConnectionError as e:
            raise LLMError(f"The server could not be reached: {e}") from e
        except anthropic.APIStatusError as e:
            raise LLMError(
                f"{e.request.url} returned {e.response.status_code}: {e.response.text}"
            ) from e
        except httpx2.TransportError as e:
            raise LLMError(f"The connection was lost during the answer: {e}") from e
