import json
from pathlib import Path
from unittest import mock

import httpx
import pytest

from alfred.agent.conversation import Conversation
from alfred.core.llm import (
    LLMError,
    Message,
    MessageRole,
    ToolSchema,
)
from alfred.llm.openai_compat.helpers.request_builder import OpenaiRequestBuilder
from alfred.llm.openai_compat.llm_provider import OpenAICompatProvider

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def build_sut(
    http_client: httpx.Client,
    api_key: str | None = None,
    req_builder: OpenaiRequestBuilder | None = None,
) -> OpenAICompatProvider:
    return OpenAICompatProvider(
        base_url="http://localhost:11434",
        model="llama2",
        api_key=api_key,
        http_client=http_client,
        req_builder=req_builder,
    )


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text())


def client_for(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


SUM_TOOL = ToolSchema(
    name="sum",
    description="sum two integers",
    parameters={"type": "object", "properties": {}},
)


class TestOpenaiProviderChat:
    def setup_method(self):
        self.req_builder_mock = mock.create_autospec(
            OpenaiRequestBuilder, instance=True
        )
        self.req_builder_mock.build_message_body.return_value = {"foo": "bar"}
        self.sample_msg = Message(role=MessageRole.USER, content="Hello!")

    @pytest.mark.parametrize("tools", [None, [SUM_TOOL]])
    def test_chat_posts_the_body_built_by_the_request_builder(self, tools):
        captured_requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured_requests.append(request)
            return httpx.Response(200, json=load_fixture("ollama_chat_response.json"))

        sut = build_sut(
            http_client=client_for(handler),
            api_key="my_api_key",
            req_builder=self.req_builder_mock,
        )

        sut.chat(messages=[self.sample_msg], tools=tools)

        request = captured_requests[0]
        assert request.url.path == "/chat/completions"
        assert request.headers["Authorization"] == "Bearer my_api_key"
        assert json.loads(request.content) == {"foo": "bar"}
        self.req_builder_mock.build_message_body.assert_called_once_with(
            messages=[self.sample_msg], tools=tools
        )

    def test_chat_returns_the_response_parsed_by_the_response_parser(self):
        data = load_fixture("ollama_chat_response.json")
        sut = build_sut(
            http_client=client_for(lambda request: httpx.Response(200, json=data)),
        )

        response = sut.chat(messages=[self.sample_msg])

        assert response.content == "The capital of France is Paris."

    def test_chat_raising_connection_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection error", request=request)

        sut = build_sut(http_client=client_for(handler))

        with pytest.raises(LLMError, match="Could not reach"):
            sut.chat(messages=[self.sample_msg])

    def test_chat_raising_when_http_status_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, json={"error": "Internal Server Error"})

        sut = build_sut(http_client=client_for(handler))

        with pytest.raises(LLMError, match=r"returned 500: .*Internal Server Error"):
            sut.chat(messages=[self.sample_msg])

    def test_chat_raising_when_invalid_json_response(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"invalid json")

        sut = build_sut(http_client=client_for(handler))

        with pytest.raises(LLMError, match="Unexpected response"):
            sut.chat(messages=[self.sample_msg])


def sse_response(body: str) -> httpx.Response:
    return httpx.Response(
        200,
        content=body.encode(),
        headers={"Content-Type": "text/event-stream"},
    )


class TestOpenaiProviderChatStream:
    def test_chat_stream_yields_deltas_then_usage_then_done(self):
        sse_body = (FIXTURE_DIR / "ollama_chat_stream.txt").read_text()
        captured_requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured_requests.append(request)
            return sse_response(sse_body)

        sut = build_sut(http_client=client_for(handler), api_key=None)

        chunks = list(
            sut.chat_stream(messages=[Message(role=MessageRole.USER, content="Hello!")])
        )

        request_body = json.loads(captured_requests[0].content)
        assert captured_requests[0].url.path == "/chat/completions"
        assert request_body["stream"] is True
        assert request_body["stream_options"] == {"include_usage": True}

        assert [c.content for c in chunks] == [
            "How",
            " can",
            " I",
            " assist",
            " you",
            " today",
            "?",
            "",
            "",
            "",
        ]
        assert [c.done for c in chunks] == [False] * 9 + [True]
        assert [c.finish_reason for c in chunks if c.finish_reason] == ["stop"]

        usage_chunks = [c for c in chunks if c.input_tokens is not None]
        assert len(usage_chunks) == 1
        assert usage_chunks[0].input_tokens == 27
        assert usage_chunks[0].output_tokens == 8

    def test_chat_stream_raises_when_stream_ends_before_done(self):
        sse_body = (FIXTURE_DIR / "ollama_chat_stream.txt").read_text()
        truncated_body = "\n\n".join(sse_body.split("\n\n")[:2]) + "\n\n"

        sut = build_sut(
            http_client=client_for(lambda request: sse_response(truncated_body)),
            api_key=None,
        )

        with pytest.raises(LLMError, match="interrupted"):
            list(
                sut.chat_stream(
                    messages=[Message(role=MessageRole.USER, content="Hello!")]
                )
            )

    def test_chat_stream_raises_when_http_status_error(self):
        sut = build_sut(
            http_client=client_for(
                lambda request: httpx.Response(500, json={"error": "boom"})
            ),
            api_key=None,
        )

        with pytest.raises(LLMError, match=r"returned 500: .*boom"):
            list(
                sut.chat_stream(
                    messages=[Message(role=MessageRole.USER, content="Hello!")]
                )
            )

    def test_chat_stream_raises_when_connection_fails(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection error", request=request)

        sut = build_sut(http_client=client_for(handler), api_key=None)

        with pytest.raises(LLMError, match="Could not reach"):
            list(
                sut.chat_stream(
                    messages=[Message(role=MessageRole.USER, content="Hello!")]
                )
            )

    def test_chat_stream_raises_when_chunk_is_not_valid(self):
        sut = build_sut(
            http_client=client_for(
                lambda request: sse_response("data: not json\n\ndata: [DONE]\n\n")
            ),
            api_key=None,
        )

        with pytest.raises(LLMError, match="Cannot parse"):
            list(
                sut.chat_stream(
                    messages=[Message(role=MessageRole.USER, content="Hello!")]
                )
            )

    def test_chat_resends_full_history_on_second_turn(self):
        answers = ["Paris", "About 2.1 million people."]
        captured_requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            answer = answers[len(captured_requests)]
            captured_requests.append(request)
            data = load_fixture("ollama_chat_response.json")
            data["choices"][0]["message"]["content"] = answer
            return httpx.Response(200, json=data)

        mock_client = client_for(handler)
        sut = build_sut(http_client=mock_client, api_key=None)
        conversation = Conversation("You are Alfred.")

        conversation.add_user_message("What is the capital of France?")
        first_response = sut.chat(messages=conversation.get_messages())
        conversation.add_assistant_message(first_response.content)

        conversation.add_user_message("What's its population?")
        sut.chat(messages=conversation.get_messages())

        assert len(captured_requests) == 2
        assert json.loads(captured_requests[1].content)["messages"] == [
            {"role": "system", "content": "You are Alfred."},
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "Paris"},
            {"role": "user", "content": "What's its population?"},
        ]
