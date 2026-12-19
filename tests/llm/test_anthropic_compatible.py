"""Tests for the Messages API adapter, with the SDK client replaced by a fake."""

import base64
import io
from collections.abc import Callable
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types import Message, StopReason, TextBlock, ThinkingBlock, Usage
from PIL import Image

from llm_docextract.exceptions import (
    ConfigurationError,
    DocExtractError,
    LLMConnectionError,
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
    LLMResponseTruncatedError,
    LLMTimeoutError,
)
from llm_docextract.llm.providers.anthropic_compatible import AnthropicCompatibleClient
from llm_docextract.llm.providers.profiles import ANTHROPIC, OLLAMA, ProviderProfile
from tests.helpers import pdf_document, png_document

PROFILES = [pytest.param(ANTHROPIC, id="anthropic"), pytest.param(OLLAMA, id="ollama")]
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"total": {"type": "number", "minimum": 0}},
    "required": ["total"],
}
HTTP_REQUEST = httpx2.Request("POST", "https://api.example.test/v1/messages")


def make_message(
    *texts: str,
    stop_reason: StopReason = "end_turn",
    model: str = "served-model",
) -> Message:
    message = Message(
        id="msg_test",
        type="message",
        role="assistant",
        content=[TextBlock(type="text", text=text) for text in texts or ('{"a": 1}',)],
        model=model,
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=Usage(input_tokens=11, output_tokens=7),
    )
    message._request_id = "req_123"
    return message


class FakeMessages:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.outcome: Message | Exception = make_message()

    def create(self, **request: Any) -> Message:
        self.requests.append(request)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class FakeSDK:
    def __init__(self, **options: Any) -> None:
        self.options = options
        self.messages = FakeMessages()
        self.closed = False

    def close(self) -> None:
        self.closed = True


type ClientFactory = Callable[..., tuple[AnthropicCompatibleClient, FakeSDK]]


@pytest.fixture
def make_client(monkeypatch: pytest.MonkeyPatch) -> ClientFactory:
    """Create adapters whose SDK client is a `FakeSDK`."""
    created: list[FakeSDK] = []

    def fake_constructor(**options: Any) -> FakeSDK:
        created.append(FakeSDK(**options))
        return created[-1]

    monkeypatch.setattr(anthropic, "Anthropic", fake_constructor)

    def factory(
        profile: ProviderProfile,
        **overrides: Any,
    ) -> tuple[AnthropicCompatibleClient, FakeSDK]:
        options: dict[str, Any] = {"model": "test-model", "api_key": "sk-test"}
        options.update(overrides)
        client = AnthropicCompatibleClient(profile=profile, **options)
        return client, created[-1]

    return factory


def analyze(client: AnthropicCompatibleClient, **overrides: Any) -> Any:
    options: dict[str, Any] = {
        "document": png_document(),
        "prompt": "Extract the totals.",
        "max_tokens": 100,
    }
    options.update(overrides)
    return client.analyze_document(**options)


def status_error(status_code: int, body: object) -> anthropic.APIStatusError:
    response = httpx2.Response(status_code, request=HTTP_REQUEST, json=body)
    return anthropic.APIStatusError(
        f"Error code: {status_code}", response=response, body=body
    )


# --- Client configuration ----------------------------------------------------


def test_anthropic_client_uses_the_key_and_the_public_endpoint(
    make_client: ClientFactory,
) -> None:
    client, sdk = make_client(ANTHROPIC, timeout=12.5, max_retries=1)

    assert sdk.options == {
        "api_key": "sk-test",
        "base_url": "https://api.anthropic.com",
        "timeout": 12.5,
        "max_retries": 1,
    }
    assert client.provider == "anthropic"
    assert client.model == "test-model"


def test_local_ollama_needs_no_api_key(make_client: ClientFactory) -> None:
    _, sdk = make_client(OLLAMA, api_key=None)

    assert sdk.options["api_key"] == OLLAMA.placeholder_api_key
    assert sdk.options["base_url"] == "http://localhost:11434"


def test_hosted_ollama_uses_the_configured_key_and_endpoint(
    make_client: ClientFactory,
) -> None:
    _, sdk = make_client(
        OLLAMA, api_key="ollama-cloud-key", base_url="https://ollama.com"
    )

    assert sdk.options["api_key"] == "ollama-cloud-key"
    assert sdk.options["base_url"] == "https://ollama.com"


@pytest.mark.parametrize("api_key", [None, ""])
def test_anthropic_requires_an_api_key(
    make_client: ClientFactory,
    api_key: str | None,
) -> None:
    with pytest.raises(ConfigurationError, match="LLM_DOCEXTRACT_API_KEY"):
        make_client(ANTHROPIC, api_key=api_key)


@pytest.mark.parametrize("profile", PROFILES)
def test_a_model_is_required(
    make_client: ClientFactory, profile: ProviderProfile
) -> None:
    with pytest.raises(ConfigurationError, match="model"):
        make_client(profile, model="  ")


@pytest.mark.parametrize("profile", PROFILES)
def test_leaving_the_context_closes_the_sdk_client(
    make_client: ClientFactory,
    profile: ProviderProfile,
) -> None:
    client, sdk = make_client(profile)

    with client as entered:
        assert entered is client
        assert not sdk.closed

    assert sdk.closed


# --- Request construction ----------------------------------------------------


@pytest.mark.parametrize("profile", PROFILES)
def test_images_are_sent_before_the_prompt(
    make_client: ClientFactory,
    profile: ProviderProfile,
) -> None:
    client, sdk = make_client(profile)
    document = png_document()

    analyze(client, document=document)

    [request] = sdk.messages.requests
    [message] = request["messages"]
    assert message["role"] == "user"
    image, text = message["content"]
    assert image["type"] == "image"
    assert image["source"]["media_type"] == "image/png"
    assert base64.standard_b64decode(image["source"]["data"]) == document.content
    assert text == {"type": "text", "text": "Extract the totals."}


def test_anthropic_receives_pdfs_natively(make_client: ClientFactory) -> None:
    client, sdk = make_client(ANTHROPIC)
    document = pdf_document(pages=2)

    analyze(client, document=document)

    pdf_block, text = sdk.messages.requests[0]["messages"][0]["content"]
    assert pdf_block["type"] == "document"
    assert pdf_block["source"]["media_type"] == "application/pdf"
    assert base64.standard_b64decode(pdf_block["source"]["data"]) == document.content
    assert text["type"] == "text"


def test_ollama_receives_labelled_page_images(make_client: ClientFactory) -> None:
    client, sdk = make_client(OLLAMA, pdf_render_scale=1.0)

    analyze(client, document=pdf_document(pages=2))

    content = sdk.messages.requests[0]["messages"][0]["content"]
    assert [block["type"] for block in content] == [
        "text",
        "image",
        "text",
        "image",
        "text",
    ]
    assert content[0]["text"] == "Page 1:"
    assert content[2]["text"] == "Page 2:"
    png = base64.standard_b64decode(content[1]["source"]["data"])
    with Image.open(io.BytesIO(png)) as page:
        assert page.size == (200, 300)


@pytest.mark.parametrize("profile", PROFILES)
def test_request_carries_model_limit_and_system_prompt(
    make_client: ClientFactory,
    profile: ProviderProfile,
) -> None:
    client, sdk = make_client(profile)

    analyze(client, system_prompt="Trusted rules.", max_tokens=321)

    request = sdk.messages.requests[0]
    assert request["model"] == "test-model"
    assert request["max_tokens"] == 321
    assert request["system"] == "Trusted rules."


@pytest.mark.parametrize("profile", PROFILES)
def test_system_prompt_is_optional(
    make_client: ClientFactory,
    profile: ProviderProfile,
) -> None:
    client, sdk = make_client(profile)

    analyze(client)

    assert "system" not in sdk.messages.requests[0]


def test_ollama_requests_disable_thinking_and_sampling(
    make_client: ClientFactory,
) -> None:
    client, sdk = make_client(OLLAMA)

    analyze(client)

    request = sdk.messages.requests[0]
    assert request["thinking"] == {"type": "disabled"}
    assert request["extra_body"] == {"temperature": 0.0}


def test_anthropic_enforces_the_schema_with_structured_outputs(
    make_client: ClientFactory,
) -> None:
    client, sdk = make_client(ANTHROPIC)

    analyze(client, output_schema=SCHEMA)

    request = sdk.messages.requests[0]
    assert "thinking" not in request
    assert "extra_body" not in request
    output_format = request["output_config"]["format"]
    assert output_format["type"] == "json_schema"
    # The SDK closes objects and moves unsupported constraints to descriptions.
    assert output_format["schema"]["additionalProperties"] is False
    assert "minimum" not in output_format["schema"]["properties"]["total"]
    assert "minimum" in SCHEMA["properties"]["total"]


def test_ollama_relies_on_the_prompt_for_the_schema(make_client: ClientFactory) -> None:
    client, sdk = make_client(OLLAMA)

    analyze(client, output_schema=SCHEMA)

    assert "output_config" not in sdk.messages.requests[0]


def test_unusable_schemas_are_configuration_errors(make_client: ClientFactory) -> None:
    client, sdk = make_client(ANTHROPIC)

    with pytest.raises(ConfigurationError, match="structured outputs"):
        analyze(client, output_schema={"description": "no type"})

    assert sdk.messages.requests == []


@pytest.mark.parametrize(
    ("overrides", "message"),
    [({"prompt": "   "}, "Prompt"), ({"max_tokens": 0}, "max_tokens")],
)
def test_invalid_arguments_are_rejected_before_any_request(
    make_client: ClientFactory,
    overrides: dict[str, Any],
    message: str,
) -> None:
    client, sdk = make_client(OLLAMA)

    with pytest.raises(ConfigurationError, match=message):
        analyze(client, **overrides)

    assert sdk.messages.requests == []


# --- Response handling -------------------------------------------------------


@pytest.mark.parametrize("profile", PROFILES)
def test_response_is_normalized(
    make_client: ClientFactory,
    profile: ProviderProfile,
) -> None:
    client, sdk = make_client(profile)
    sdk.messages.outcome = make_message('{"total":', " 63}")

    response = analyze(client)

    assert response.text == '{"total": 63}'
    assert response.provider == profile.name
    assert response.model == "served-model"
    assert response.stop_reason == "end_turn"
    assert response.input_tokens == 11
    assert response.output_tokens == 7
    assert response.request_id == "req_123"


def test_blocks_other_than_text_are_ignored(make_client: ClientFactory) -> None:
    client, sdk = make_client(ANTHROPIC)
    message = make_message('{"total": 63}')
    message.content.insert(
        0, ThinkingBlock(type="thinking", thinking="Reasoning.", signature="sig")
    )
    sdk.messages.outcome = message

    assert analyze(client).text == '{"total": 63}'


def test_a_response_without_text_is_an_error(make_client: ClientFactory) -> None:
    client, sdk = make_client(ANTHROPIC)
    message = make_message()
    message.content.clear()
    sdk.messages.outcome = message

    with pytest.raises(LLMResponseError, match="no text"):
        analyze(client)


@pytest.mark.parametrize(
    "stop_reason",
    ["max_tokens", "model_context_window_exceeded"],
)
def test_truncated_responses_are_rejected(
    make_client: ClientFactory,
    stop_reason: StopReason,
) -> None:
    client, sdk = make_client(ANTHROPIC)
    sdk.messages.outcome = make_message('{"total":', stop_reason=stop_reason)

    with pytest.raises(LLMResponseTruncatedError, match="MAX_OUTPUT_TOKENS"):
        analyze(client)


def test_refusals_are_reported(make_client: ClientFactory) -> None:
    client, sdk = make_client(ANTHROPIC)
    sdk.messages.outcome = make_message(
        "I can't help with that.", stop_reason="refusal"
    )

    with pytest.raises(LLMRefusalError):
        analyze(client)


# --- Error mapping -----------------------------------------------------------


@pytest.mark.parametrize(
    ("sdk_error", "expected_type", "retryable"),
    [
        (anthropic.APITimeoutError(request=HTTP_REQUEST), LLMTimeoutError, True),
        (anthropic.APIConnectionError(request=HTTP_REQUEST), LLMConnectionError, True),
        (
            status_error(429, {"error": {"message": "Rate limited."}}),
            LLMRequestError,
            True,
        ),
        (
            status_error(400, {"error": {"message": "Bad request."}}),
            LLMRequestError,
            False,
        ),
        (
            anthropic.APIResponseValidationError(
                response=httpx2.Response(200, request=HTTP_REQUEST), body=None
            ),
            LLMResponseError,
            False,
        ),
    ],
    ids=["timeout", "connection", "rate-limit", "bad-request", "invalid-response"],
)
@pytest.mark.parametrize("profile", PROFILES)
def test_sdk_errors_are_translated(
    make_client: ClientFactory,
    profile: ProviderProfile,
    sdk_error: Exception,
    expected_type: type[DocExtractError],
    retryable: bool,
) -> None:
    client, sdk = make_client(profile)
    sdk.messages.outcome = sdk_error

    with pytest.raises(expected_type) as exc_info:
        analyze(client)

    assert exc_info.value.retryable is retryable
    assert exc_info.value.__cause__ is sdk_error
    assert profile.name in str(exc_info.value)


def test_status_errors_include_the_provider_message(make_client: ClientFactory) -> None:
    client, sdk = make_client(ANTHROPIC)
    sdk.messages.outcome = status_error(
        404, {"type": "error", "error": {"message": "model: unknown-model"}}
    )

    with pytest.raises(LLMRequestError) as exc_info:
        analyze(client)

    assert exc_info.value.status_code == 404
    assert "status 404: model: unknown-model" in str(exc_info.value)


def test_long_provider_messages_are_shortened(make_client: ClientFactory) -> None:
    client, sdk = make_client(ANTHROPIC)
    sdk.messages.outcome = status_error(500, {"error": {"message": "x" * 1000}})

    with pytest.raises(LLMRequestError) as exc_info:
        analyze(client)

    assert str(exc_info.value).endswith("x...")
    assert len(str(exc_info.value)) < 400


def test_unstructured_error_bodies_fall_back_to_the_sdk_message(
    make_client: ClientFactory,
) -> None:
    client, sdk = make_client(ANTHROPIC)
    sdk.messages.outcome = status_error(502, "Bad gateway")

    with pytest.raises(LLMRequestError, match="Error code: 502"):
        analyze(client)


@pytest.mark.parametrize(
    "body",
    [{"message": "Elsewhere."}, {"error": "Flat."}, {"error": {"message": 7}}],
)
def test_error_bodies_without_a_nested_message_fall_back_to_the_sdk_message(
    make_client: ClientFactory,
    body: dict[str, Any],
) -> None:
    client, sdk = make_client(ANTHROPIC)
    sdk.messages.outcome = status_error(500, body)

    with pytest.raises(LLMRequestError, match="Error code: 500"):
        analyze(client)
