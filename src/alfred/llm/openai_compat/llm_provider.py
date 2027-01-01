from collections.abc import Iterator

import httpx
from pydantic import ValidationError

from alfred.core.llm import (
    ChatResponse,
    LLMError,
    Message,
    StreamChunk,
    ToolSchema,
)
from alfred.llm.openai_compat.helpers.request_builder import OpenaiRequestBuilder
from alfred.llm.openai_compat.helpers.response_parser import parse_chat_response
from alfred.llm.openai_compat.helpers.stream_parser import parse_stream
from alfred.llm.openai_compat.models import (
    OpenaiChatResponse,
)


class OpenAICompatProvider:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None,
        http_client: httpx.Client | None = None,
        req_builder: OpenaiRequestBuilder | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.http_client = http_client or httpx.Client()
        self.req_builder = req_builder or OpenaiRequestBuilder(model)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}

        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        return headers

    def chat(
        self, messages: list[Message], tools: list[ToolSchema] | None = None
    ) -> ChatResponse:

        headers = self._headers()

        try:
            body = self.req_builder.build_message_body(messages=messages, tools=tools)

            response = self.http_client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=body,
                timeout=httpx.Timeout(30.0, connect=5.0),
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise LLMError(
                f"{e.request.url} returned {e.response.status_code}: {e.response.text}"
            ) from e
        except httpx.RequestError as e:
            raise LLMError(f"Could not reach {e.request.url}: {e}") from e

        try:
            return parse_chat_response(
                OpenaiChatResponse.model_validate_json(response.content)
            )
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise LLMError(f"Unexpected response from {response.url}: {e!r}") from e

    def chat_stream(
        self, messages: list[Message], tools: list[ToolSchema] | None = None
    ) -> Iterator[StreamChunk]:
        headers = self._headers()

        try:
            body = self.req_builder.build_message_body(
                messages=messages, tools=tools, stream=True, include_usage=True
            )
            with self.http_client.stream(
                method="POST",
                url=f"{self.base_url}/chat/completions",
                headers=headers,
                json=body,
                # No read limit, since generation can be slow; bound the connection step.
                timeout=httpx.Timeout(None, connect=5.0),
            ) as stream:
                if stream.is_error:
                    # A streamed body is unread until asked for; the error message needs it.
                    stream.read()
                stream.raise_for_status()
                yield from parse_stream(stream.iter_lines())
        except httpx.HTTPStatusError as e:
            raise LLMError(
                f"{e.request.url} returned {e.response.status_code}: {e.response.text}"
            ) from e
        except httpx.RequestError as e:
            raise LLMError(f"Could not reach {e.request.url}: {e}") from e
        except ValidationError as e:
            raise LLMError(f"Cannot parse a stream chunk: {e}") from e
