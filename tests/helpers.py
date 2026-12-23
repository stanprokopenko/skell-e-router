"""Shared test helpers for the skell-e-router test suite."""

from unittest.mock import MagicMock
from skell_e_router.model_config import AIModel


# ---------------------------------------------------------------------------
# Fake API keys
# ---------------------------------------------------------------------------

FAKE_OPENAI_KEY = "sk-test-openai-key-abc123"
FAKE_GEMINI_KEY = "AIzaSy-test-gemini-key-xyz789"
FAKE_ANTHROPIC_KEY = "sk-ant-test-anthropic-key-def456"
FAKE_GROQ_KEY = "gsk-test-groq-key"
FAKE_XAI_KEY = "xai-test-key"
FAKE_DEEPINFRA_KEY = "deepinfra-test-key"

FULL_CONFIG = {
    "openai_api_key": FAKE_OPENAI_KEY,
    "gemini_api_key": FAKE_GEMINI_KEY,
    "anthropic_api_key": FAKE_ANTHROPIC_KEY,
    "groq_api_key": FAKE_GROQ_KEY,
    "xai_api_key": FAKE_XAI_KEY,
    "deepinfra_api_key": FAKE_DEEPINFRA_KEY,
}


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def make_model(
    provider: str = "openai",
    name: str | None = None,
    supports_thinking: bool = False,
    supported_params: set[str] | None = None,
    accepted_reasoning_efforts: set[str] | None = None,
    accepted_tool_choices: set[str] | None = None,
    extra_body: dict | None = None,
) -> AIModel:
    """Create a minimal AIModel for testing."""
    return AIModel(
        name=name or f"{provider}/test-model",
        provider=provider,
        supports_thinking=supports_thinking,
        supported_params=supported_params or {"stream"},
        accepted_reasoning_efforts=accepted_reasoning_efforts,
        accepted_tool_choices=accepted_tool_choices,
        extra_body=extra_body,
    )


# No registered OpenAI model is non-reasoning on Chat Completions. Tests that need
# one register this alias with the chat_completions_model fixture.
CHAT_COMPLETIONS_MODEL = "test-openai-chat-model"


def make_chat_completions_model() -> AIModel:
    return AIModel(
        name=f"openai/{CHAT_COMPLETIONS_MODEL}",
        provider="openai",
        supports_thinking=False,
        supported_params={"temperature", "top_p", "stop", "max_tokens", "stream", "tools", "tool_choice"},
    )


# ---------------------------------------------------------------------------
# Mock LiteLLM response builder
# ---------------------------------------------------------------------------

def make_litellm_response(
    content: str = "Hello world",
    model: str = "openai/gpt-5.6-sol",
    finish_reason: str = "stop",
    prompt_tokens: int = 10,
    completion_tokens: int = 20,
    total_tokens: int = 30,
    reasoning_tokens: int | None = None,
    tool_calls=None,
    function_call=None,
    provider_specific_fields=None,
    grounding_metadata=None,
    safety_ratings=None,
    images=None,
):
    """Build a mock that looks like a litellm completion response."""
    message = MagicMock()
    message.content = content
    message.tool_calls = tool_calls
    message.function_call = function_call
    message.provider_specific_fields = provider_specific_fields
    message.images = images

    choice = MagicMock()
    choice.message = message
    choice.finish_reason = finish_reason

    completion_details = MagicMock()
    completion_details.reasoning_tokens = reasoning_tokens

    usage = MagicMock()
    usage.prompt_tokens = prompt_tokens
    usage.completion_tokens = completion_tokens
    usage.total_tokens = total_tokens
    usage.completion_tokens_details = completion_details

    response = MagicMock()
    response.choices = [choice]
    response.usage = usage
    response.model = model
    response.vertex_ai_grounding_metadata = grounding_metadata
    response.vertex_ai_safety_results = safety_ratings
    return response


# ---------------------------------------------------------------------------
# Mock Google genai SDK response builder
# ---------------------------------------------------------------------------

def make_gemini_response(
    text: str = "Hello from Gemini",
    prompt_tokens: int = 10,
    completion_tokens: int = 20,
    total_tokens: int = 30,
    reasoning_tokens: int | None = None,
    cached_tokens: int | None = None,
    finish_reason: str = "STOP",
    grounding_metadata=None,
    safety_ratings=None,
    function_call_parts=None,
    blocked: bool = False,
):
    """Build a mock that looks like a google-genai GenerateContentResponse."""
    # Build parts
    parts = []
    if text:
        text_part = MagicMock()
        text_part.text = text
        text_part.function_call = None
        parts.append(text_part)

    if function_call_parts:
        for fc in function_call_parts:
            fc_part = MagicMock()
            fc_part.text = None
            fc_mock = MagicMock()
            fc_mock.name = fc["name"]
            fc_mock.args = fc.get("args", {})
            fc_part.function_call = fc_mock
            # hasattr checks should work on MagicMock by default
            parts.append(fc_part)

    content = MagicMock()
    content.parts = parts

    candidate = MagicMock()
    candidate.content = content
    candidate.finish_reason = finish_reason
    candidate.grounding_metadata = grounding_metadata
    candidate.safety_ratings = safety_ratings

    usage = MagicMock()
    usage.prompt_token_count = prompt_tokens
    usage.candidates_token_count = completion_tokens
    usage.total_token_count = total_tokens
    usage.thoughts_token_count = reasoning_tokens
    # Implicit-cache hits: subset of prompt_token_count; None = no cache hit
    usage.cached_content_token_count = cached_tokens

    response = MagicMock()
    response.candidates = [candidate] if not blocked else []
    response.usage_metadata = usage

    if blocked:
        response.text = None
        type(response).text = property(lambda self: (_ for _ in ()).throw(ValueError("blocked")))
    else:
        response.text = text

    return response


# ---------------------------------------------------------------------------
# Mock deep-research interaction builder
# ---------------------------------------------------------------------------

def make_interaction(
    interaction_id: str = "inter-123",
    status: str = "completed",
    error=None,
    outputs=None,
    usage_metadata=None,
    citations=None,
):
    """Build a mock that looks like a google-genai interaction object."""
    interaction = MagicMock()
    interaction.id = interaction_id
    interaction.status = status
    interaction.error = error
    interaction.outputs = outputs or []
    interaction.usage_metadata = usage_metadata
    interaction.citations = citations
    return interaction


# ---------------------------------------------------------------------------
# Mock Anthropic SDK response builder
# ---------------------------------------------------------------------------

def make_anthropic_response(
    text: str = "Hello from Claude",
    prompt_tokens: int = 10,
    completion_tokens: int = 20,
    stop_reason: str = "end_turn",
    model: str = "claude-sonnet-4-6",
    message_id: str = "msg_test123",
    tool_use_blocks=None,
    thinking_blocks=None,
):
    """Build a mock that looks like an anthropic Message response."""
    # Build content blocks
    content = []
    if thinking_blocks:
        for tb in thinking_blocks:
            block = MagicMock()
            block.type = "thinking"
            block.thinking = tb.get("thinking", "")
            content.append(block)
    if text is not None:
        text_block = MagicMock()
        text_block.type = "text"
        text_block.text = text
        content.append(text_block)
    if tool_use_blocks:
        for tu in tool_use_blocks:
            block = MagicMock()
            block.type = "tool_use"
            block.id = tu.get("id", "toolu_test123")
            block.name = tu["name"]
            block.input = tu.get("input", {})
            content.append(block)

    usage = MagicMock()
    usage.input_tokens = prompt_tokens
    usage.output_tokens = completion_tokens

    response = MagicMock()
    response.content = content
    response.usage = usage
    response.stop_reason = stop_reason
    response.model = model
    response.id = message_id
    return response


# ---------------------------------------------------------------------------
# Mock LiteLLM embedding response builder
# ---------------------------------------------------------------------------

def make_litellm_embedding_response(
    embeddings: list[list[float]] | None = None,
    model: str = "openai/text-embedding-3-large",
    prompt_tokens: int = 5,
    total_tokens: int = 5,
):
    """Build a mock that looks like a litellm.embedding response.

    Mirrors LiteLLM's OpenAI-shape `data: [{object, index, embedding}]` structure.
    """
    if embeddings is None:
        embeddings = [[0.1, 0.2, 0.3]]

    data = []
    for i, emb in enumerate(embeddings):
        item = MagicMock()
        item.object = "embedding"
        item.index = i
        item.embedding = emb
        data.append(item)

    usage = MagicMock()
    usage.prompt_tokens = prompt_tokens
    usage.total_tokens = total_tokens

    response = MagicMock()
    response.object = "list"
    response.data = data
    response.model = model
    response.usage = usage
    return response
