"""Tests for AIModel and MODEL_CONFIG."""

import pytest
from skell_e_router.model_config import (
    AIModel, MODEL_CONFIG,
    EmbeddingModel, EMBEDDING_MODEL_CONFIG, resolve_embedding_alias,
)
from skell_e_router.utils import RouterError


# ---------------------------------------------------------------------------
# AIModel provider properties
# ---------------------------------------------------------------------------

class TestAIModelProviderProperties:

    def test_is_gemini(self):
        m = AIModel("gemini/test", "gemini", False, set())
        assert m.is_gemini is True
        assert m.is_openai is False
        assert m.is_anthropic is False

    def test_is_openai(self):
        m = AIModel("openai/gpt-5.6-sol", "openai", False, set())
        assert m.is_openai is True
        assert m.is_gemini is False

    def test_is_anthropic(self):
        m = AIModel("anthropic/claude", "anthropic", False, set())
        assert m.is_anthropic is True

    def test_is_xai(self):
        m = AIModel("xai/grok", "xai", False, set())
        assert m.is_xai is True

    def test_is_groq(self):
        m = AIModel("groq/compound", "groq", False, set())
        assert m.is_groq is True

    def test_is_deepinfra(self):
        m = AIModel("deepinfra/nvidia/test", "deepinfra", False, set())
        assert m.is_deepinfra is True

    def test_is_openrouter(self):
        m = AIModel("openrouter/z-ai/test", "openrouter", False, set())
        assert m.is_openrouter is True
        assert m.is_openai is False


# ---------------------------------------------------------------------------
# AIModel construction
# ---------------------------------------------------------------------------

class TestAIModelConstruction:

    def test_stores_all_fields(self):
        m = AIModel(
            name="openai/gpt-5.6-sol",
            provider="openai",
            supports_thinking=True,
            supported_params={"stream", "temperature"},
            accepted_reasoning_efforts={"low", "medium", "high"},
        )
        assert m.name == "openai/gpt-5.6-sol"
        assert m.provider == "openai"
        assert m.supports_thinking is True
        assert "stream" in m.supported_params
        assert "temperature" in m.supported_params
        assert m.accepted_reasoning_efforts == {"low", "medium", "high"}

    def test_accepted_reasoning_efforts_defaults_none(self):
        m = AIModel("test/m", "test", False, set())
        assert m.accepted_reasoning_efforts is None


# ---------------------------------------------------------------------------
# MODEL_CONFIG registry
# ---------------------------------------------------------------------------

class TestModelConfig:

    def test_registry_is_not_empty(self):
        assert len(MODEL_CONFIG) > 0

    @pytest.mark.parametrize("alias", [
        "gpt-6.3-astra", "gpt-6.2-astra",
        "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6.1-sol", "gpt-6-astra", "gpt-6-sol", "gpt-6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
        "gpt-5.5", "gpt-5.4-mini", "gpt-5.4-nano",
        "gpt-5.3-codex",
        "gemini-helium", "gemini-4-helium",
        "gemini-4-neon", "gemini-4-hydrogen", "gemini-4-carbon", "gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite",
        "gemini-3.5-flash", "gemini-2.5-pro", "gemini-2.5-flash",
        "gemini-3.1-flash-lite", "gemini-3.1-flash-lite-preview",
        "nano-banana-3", "gemini-3-pro-image",
        "claude-opus-5-6", "claude-sonnet-5-6", "claude-fable-5-2", "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-1", "claude-opus-5", "claude-fable-5", "claude-opus-4-8", "claude-sonnet-5",
        "claude-opus-4-7", "claude-opus-4-6", "claude-sonnet-4-6", "claude-opus-4-5", "claude-haiku-4-5",
        "muse-ember-1.1", "muse-spark-1.2", "muse-spark-1.2-contributor", "muse-spark-1.1",
        "kimi-k3.1-pro", "kimi-k3.1-pro-highspeed", "kimi-k3",
        "glm-5.3-flash",
        "grok-4.7", "grok-4.6", "grok-4.5", "grok-4.20", "grok-4.20-non-reasoning",
        "gpt-oss-120b", "gpt-oss-20b",
        "deepseek-v4.1-flash", "deepseek-v4-pro", "deepseek-v4-flash",
        "glm-5.2", "minimax-m3", "qwen3.8-max", "qwen3.5-397b",
        "nemotron-3-ultra",
        "nemotron-3-super", "nemotron-3-nano-30b",
    ])
    def test_known_aliases_exist(self, alias):
        assert alias in MODEL_CONFIG
        assert isinstance(MODEL_CONFIG[alias], AIModel)

    def test_full_name_lookup(self):
        """Models should be accessible by their full LiteLLM name too."""
        assert "openai/gpt-5.6-sol" in MODEL_CONFIG
        assert MODEL_CONFIG["openai/gpt-5.6-sol"].name == "openai/gpt-5.6-sol"

    @pytest.mark.parametrize("old, successor", [
        ("gemini-2.5-pro", "gemini-3.8-flash"),
        ("gemini-2.5-flash", "gemini-3.5-flash-lite"),
    ])
    @pytest.mark.parametrize("prefix", ["", "gemini/"])
    def test_retired_gemini_names_use_successor_contract(self, old, successor, prefix):
        model = MODEL_CONFIG[prefix + old]
        assert model is MODEL_CONFIG[successor]
        assert model.name == "gemini/" + successor
        assert model.use_direct_sdk is True
        assert "reasoning_effort" in model.supported_params
        assert "budget_tokens" not in model.supported_params

    def test_gemini_25_flash_lite_is_not_redirected(self):
        assert MODEL_CONFIG["gemini-2.5-flash-lite"].name == "gemini/gemini-2.5-flash-lite"

    def test_alias_and_full_name_point_to_same_model(self):
        alias_model = MODEL_CONFIG["gpt-5.6-sol"]
        full_name_model = MODEL_CONFIG["openai/gpt-5.6-sol"]
        assert alias_model.name == full_name_model.name
        assert alias_model.provider == full_name_model.provider

    def test_all_models_have_required_fields(self):
        seen = set()
        for key, model in MODEL_CONFIG.items():
            if model.name in seen:
                continue
            seen.add(model.name)
            assert isinstance(model.name, str) and len(model.name) > 0
            assert isinstance(model.provider, str) and len(model.provider) > 0
            assert isinstance(model.supports_thinking, bool)
            assert isinstance(model.supported_params, set)

    def test_all_models_have_stream_param(self):
        """Every model should at least support streaming."""
        seen = set()
        for key, model in MODEL_CONFIG.items():
            if model.name in seen:
                continue
            seen.add(model.name)
            assert "stream" in model.supported_params, f"{model.name} missing 'stream'"

    @pytest.mark.parametrize("alias", [
        "gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite",
        "gemini-3-flash-preview", "gemini-3-pro-preview", "gemini-4-carbon",
        "gemini-4-hydrogen", "gemini-4-neon", "gemini-helium", "gemini-4-helium",
        "nano-banana-3",
    ])
    def test_gemini_models_have_safety_settings(self, alias):
        model = MODEL_CONFIG[alias]
        assert "safety_settings" in model.supported_params

    @pytest.mark.parametrize("alias", [
        "claude-opus-4-6", "claude-sonnet-4-6", "claude-opus-4-5", "claude-haiku-4-5",
    ])
    def test_anthropic_models_support_thinking(self, alias):
        model = MODEL_CONFIG[alias]
        assert model.supports_thinking is True
        assert "budget_tokens" in model.supported_params
        assert "thinking" in model.supported_params

    def test_opus_4_6_supports_adaptive_thinking(self):
        model = MODEL_CONFIG["claude-opus-4-6"]
        assert "reasoning_effort" in model.supported_params
        assert "thinking" in model.supported_params
        assert "budget_tokens" in model.supported_params
        assert model.accepted_reasoning_efforts == {"low", "medium", "high", "max"}

    @pytest.mark.parametrize("alias", ["claude-opus-5-6", "claude-sonnet-5-6", "claude-fable-5-2", "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-1", "claude-opus-5", "claude-fable-5", "claude-opus-4-8", "claude-sonnet-5"])
    def test_fable_5_and_opus_4_8_config(self, alias):
        """Opus 5, Fable 5, Opus 4.8, Sonnet 5: adaptive thinking only, no sampling params, effort up to max."""
        model = MODEL_CONFIG[alias]
        assert model.provider == "anthropic"
        assert model.use_direct_sdk is True
        assert model.supports_thinking is True
        assert "reasoning_effort" in model.supported_params
        assert "thinking" in model.supported_params
        assert "temperature" not in model.supported_params
        assert "budget_tokens" not in model.supported_params
        assert model.accepted_reasoning_efforts == {"low", "medium", "high", "xhigh", "max"}

    @pytest.mark.parametrize("alias", ["claude-opus-5-6", "claude-sonnet-5-6", "claude-fable-5-2", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-1"])
    def test_forced_tool_use_restricted(self, alias):
        """Fable 5.1 rejects forced tool use (tool_choice "any"/named -> 400);
        only "auto" and "none" pass through, everything else coerces to "auto"."""
        model = MODEL_CONFIG[alias]
        assert model.accepted_tool_choices == {"auto", "none"}
        # Fable 5 has no such restriction — must stay unrestricted
        assert MODEL_CONFIG["claude-fable-5"].accepted_tool_choices is None

    def test_claude_5_6_pricing(self):
        """Opus 5.6 and Sonnet 5.6 keep their 5.5 prices; cache reads are 0.05x of input."""
        from skell_e_router.anthropic_direct import _PRICING
        assert MODEL_CONFIG["claude-opus-5-6"].max_output_tokens == 128000
        assert MODEL_CONFIG["claude-sonnet-5-6"].max_output_tokens == 128000
        assert _PRICING["claude-opus-5-6"] == {"input": 4.00, "output": 20.00, "cache_read": 0.20}
        assert _PRICING["claude-sonnet-5-6"] == {"input": 2.00, "output": 10.00, "cache_read": 0.10}
        assert _PRICING["claude-sonnet-5-5"] == {"input": 2.00, "output": 10.00, "cache_read": 0.10}

    def test_fable_5_2_pricing(self):
        """Fable 5.2: $8/$40 per 1M, cache reads $0.20 (0.025x, like Fable 5.1), 128k output."""
        from skell_e_router.anthropic_direct import _PRICING
        assert MODEL_CONFIG["claude-fable-5-2"].max_output_tokens == 128000
        assert _PRICING["claude-fable-5-2"] == {"input": 8.00, "output": 40.00, "cache_read": 0.20}

    def test_haiku_5_5_config(self):
        """Haiku 5.5 accepts forced tool use (no coercion), 128k output, $0.10/$0.50 pricing
        up to 100k prompt tokens and 5x ($0.50/$2.50) above."""
        from skell_e_router.anthropic_direct import _PRICING
        model = MODEL_CONFIG["claude-haiku-5-5"]
        assert model.accepted_tool_choices is None
        assert model.max_output_tokens == 128000
        assert _PRICING["claude-haiku-5-5"] == {
            "input": 0.10, "output": 0.50, "long_context_threshold": 100_000,
            "long_context_input_multiplier": 5.0, "long_context_output_multiplier": 5.0}

    def test_opus_4_7_config(self):
        """Opus 4.7 drops sampling params and budget_tokens; only adaptive thinking via reasoning_effort."""
        model = MODEL_CONFIG["claude-opus-4-7"]
        assert model.provider == "anthropic"
        assert model.is_anthropic is True
        assert model.use_direct_sdk is True
        assert model.supports_thinking is True
        assert "reasoning_effort" in model.supported_params
        assert "thinking" in model.supported_params
        # Removed in 4.7 — these return 400 from the API
        assert "temperature" not in model.supported_params
        assert "top_p" not in model.supported_params
        assert "top_k" not in model.supported_params
        assert "budget_tokens" not in model.supported_params
        assert model.accepted_reasoning_efforts == {"low", "medium", "high", "xhigh"}

    def test_sonnet_4_6_supports_adaptive_thinking(self):
        model = MODEL_CONFIG["claude-sonnet-4-6"]
        assert "reasoning_effort" in model.supported_params
        assert "thinking" in model.supported_params
        assert "budget_tokens" in model.supported_params
        assert model.accepted_reasoning_efforts == {"low", "medium", "high"}

    @pytest.mark.parametrize("alias", [
        "gpt-5.3-chat",
        "claude-opus-4-1-20250805", "claude-sonnet-4-20250514", "claude-sonnet-4-5-20250929",
        "claude-3-7-sonnet-20250219", "claude-3-5-sonnet-20241022",
        "grok-4-0220",
        "groq-compound", "groq-compound-mini", "qwen3-32b", "kimi-k2-0905",
        "grok-4-1-fast-reasoning", "grok-4-1-fast-non-reasoning", "grok-4-0709",
        "grok-4-fast-reasoning", "grok-4-fast-non-reasoning", "grok-code-fast-1",
        "nemotron-super-49b", "nemotron-70b", "nemotron-nano-12b-vl", "nemotron-nano-9b",
        "gemini-4-argon", "gemini/gemini-4-argon",
    ])
    def test_retired_aliases_are_gone(self, alias):
        assert alias not in MODEL_CONFIG

    @pytest.mark.parametrize("prefix", ["", "openai/"])
    @pytest.mark.parametrize("alias", ["gpt-4.1", "gpt-4o", "gpt-5", "gpt-5-mini", "gpt-5-nano", "o3", "o1"])
    def test_retired_openai_names_raise_invalid_model(self, alias, prefix):
        from skell_e_router.utils import resolve_model_alias
        with pytest.raises(RouterError) as exc:
            resolve_model_alias(prefix + alias)
        assert exc.value.code == "INVALID_MODEL"

    def test_nano_banana_has_modalities(self):
        model = MODEL_CONFIG["nano-banana-3"]
        assert model.provider == "gemini"
        assert "modalities" in model.supported_params
        assert model.supports_thinking is False

    def test_nano_banana_aliases_point_to_same_model(self):
        assert MODEL_CONFIG["nano-banana-3"] is MODEL_CONFIG["gemini-3-pro-image"]

    def test_nano_banana_full_name_lookup(self):
        assert "gemini/gemini-3-pro-image" in MODEL_CONFIG
        model = MODEL_CONFIG["gemini/gemini-3-pro-image"]
        assert model.name == "gemini/gemini-3-pro-image"

    def test_gemini_helium_config(self):
        """gemini-helium: GA successor to gemini-4-hydrogen, direct SDK, thinking_level minimal/low/medium/high/xhigh, $1.50/$7.50 flat."""
        from skell_e_router.gemini_direct import _PRICING
        model = MODEL_CONFIG["gemini-helium"]
        assert model.name == "gemini/gemini-helium"
        assert model.provider == "gemini"
        assert model.supports_thinking is True
        assert model.use_direct_sdk is True
        assert "reasoning_effort" in model.supported_params
        assert "budget_tokens" not in model.supported_params
        assert model.accepted_reasoning_efforts == {"minimal", "low", "medium", "high", "xhigh"}
        assert _PRICING["gemini-helium"] == {"input": 1.50, "output": 7.50, "cached_input": 0.075}

    def test_gemini_4_helium_is_an_alias_for_gemini_helium(self):
        """Google's API answers gemini-4-helium with gemini-helium; the router sends the documented id."""
        assert MODEL_CONFIG["gemini-4-helium"] is MODEL_CONFIG["gemini-helium"]
        assert MODEL_CONFIG["gemini/gemini-helium"] is MODEL_CONFIG["gemini-helium"]

    def test_gemini_4_neon_config(self):
        """gemini-4-neon: GA, paid tier, direct SDK, thinking_level low/medium/high/xhigh (no minimal, cannot disable), $3/$15 flat."""
        from skell_e_router.gemini_direct import _PRICING
        model = MODEL_CONFIG["gemini-4-neon"]
        assert model.name == "gemini/gemini-4-neon"
        assert model.provider == "gemini"
        assert model.supports_thinking is True
        assert model.use_direct_sdk is True
        assert "reasoning_effort" in model.supported_params
        assert "budget_tokens" not in model.supported_params
        assert model.accepted_reasoning_efforts == {"low", "medium", "high", "xhigh"}
        assert _PRICING["gemini-4-neon"] == {"input": 3.00, "output": 15.00, "cached_input": 0.15}

    def test_gemini_4_hydrogen_config(self):
        """gemini-4-hydrogen: stable fast Gemini 4, direct SDK, thinking_level low/medium/high/xhigh (no minimal, cannot disable), $1.50/$7.50 flat."""
        from skell_e_router.gemini_direct import _PRICING
        model = MODEL_CONFIG["gemini-4-hydrogen"]
        assert model.name == "gemini/gemini-4-hydrogen"
        assert model.provider == "gemini"
        assert model.supports_thinking is True
        assert model.use_direct_sdk is True
        assert "reasoning_effort" in model.supported_params
        assert "budget_tokens" not in model.supported_params
        assert model.accepted_reasoning_efforts == {"low", "medium", "high", "xhigh"}
        assert _PRICING["gemini-4-hydrogen"] == {"input": 1.50, "output": 7.50, "cached_input": 0.075}

    def test_gemini_4_carbon_config(self):
        """gemini-4-carbon: stable flagship, direct SDK, thinking_level low/medium/high (no minimal, cannot disable), $4/$20 since 2026-12-01."""
        from skell_e_router.gemini_direct import _PRICING
        model = MODEL_CONFIG["gemini-4-carbon"]
        assert model.name == "gemini/gemini-4-carbon"
        assert model.provider == "gemini"
        assert model.supports_thinking is True
        assert model.use_direct_sdk is True
        assert "reasoning_effort" in model.supported_params
        assert "budget_tokens" not in model.supported_params
        assert model.accepted_reasoning_efforts == {"low", "medium", "high"}
        assert _PRICING["gemini-4-carbon"] == {"input": 4.00, "output": 20.00, "cached_input": 0.20}

    def test_gemini_3_8_flash_config(self):
        """gemini-3.8-flash: GA flash model, direct SDK, thinking_level low/medium/high only ("minimal" returns 400)."""
        model = MODEL_CONFIG["gemini-3.8-flash"]
        assert model.name == "gemini/gemini-3.8-flash"
        assert model.provider == "gemini"
        assert model.supports_thinking is True
        assert model.use_direct_sdk is True
        assert "reasoning_effort" in model.supported_params
        assert "temperature" in model.supported_params
        assert model.accepted_reasoning_efforts == {"low", "medium", "high"}

    def test_gemini_3_7_flash_config(self):
        """gemini-3.7-flash: GA flash model, direct SDK, thinking_level low/medium/high only ("minimal" returns 400)."""
        model = MODEL_CONFIG["gemini-3.7-flash"]
        assert model.provider == "gemini"
        assert model.supports_thinking is True
        assert model.use_direct_sdk is True
        assert "reasoning_effort" in model.supported_params
        assert model.accepted_reasoning_efforts == {"low", "medium", "high"}

    def test_gemini_3_5_flash_config(self):
        """gemini-3.5-flash: GA flash model, direct SDK, thinking_level minimal/low/medium/high."""
        model = MODEL_CONFIG["gemini-3.5-flash"]
        assert model.provider == "gemini"
        assert model.supports_thinking is True
        assert model.use_direct_sdk is True
        assert "reasoning_effort" in model.supported_params
        assert model.accepted_reasoning_efforts == {"minimal", "low", "medium", "high"}

    def test_muse_ember_1_1_config(self):
        """Muse Ember 1.1 uses the same Meta Model API route as Muse Spark. It adds the
        "max" effort level (Meta's default); "none" is rejected, stop is rejected and
        tool_choice takes only "auto"."""
        model = MODEL_CONFIG["muse-ember-1.1"]
        assert model.provider == "meta"
        assert model.is_meta is True
        assert model.is_openai is False
        assert model.name == "openai/muse-ember-1.1"
        assert model.api_base == "https://api.meta.ai/v1"
        assert model.supports_thinking is True
        assert model.accepted_reasoning_efforts == {"minimal", "low", "medium", "high", "xhigh", "max"}
        assert model.accepted_tool_choices == {"auto"}
        assert "stop" not in model.supported_params
        assert "temperature" in model.supported_params
        assert "tools" in model.supported_params
        assert model.pricing == {"input": 0.07, "cached_input": 0.002, "output": 0.35}

    @pytest.mark.parametrize("alias,expected_pricing", [
        ("muse-spark-1.2", {"input": 1.25, "cached_input": 0.15, "output": 4.25}),
        ("muse-spark-1.2-contributor", {"input": 0.10, "cached_input": 0.002, "output": 0.20}),
    ])
    def test_muse_spark_1_2_config(self, alias, expected_pricing):
        """Muse Spark 1.2 ships as two IDs on Meta Model API: the standard tier and the
        discounted contributor tier (data may be used for training). Same checkpoint,
        same params as 1.1 — only pricing differs between the two."""
        model = MODEL_CONFIG[alias]
        assert model.provider == "meta"
        assert model.is_meta is True
        assert model.name == f"openai/{alias}"
        assert model.api_base == "https://api.meta.ai/v1"
        assert model.supports_thinking is True
        assert model.accepted_reasoning_efforts == {"minimal", "low", "medium", "high", "xhigh"}
        assert "stop" not in model.supported_params
        assert "temperature" in model.supported_params
        assert "tools" in model.supported_params
        assert model.pricing == expected_pricing

    def test_muse_spark_1_1_config(self):
        """Muse Spark 1.1 routes through LiteLLM's generic openai/ provider with a
        custom api_base pointing at Meta Model API. Reasoning always on ("none" rejected),
        stop rejected."""
        model = MODEL_CONFIG["muse-spark-1.1"]
        assert model.provider == "meta"
        assert model.is_meta is True
        assert model.is_openai is False  # routed via openai/ prefix but not an OpenAI model
        assert model.name == "openai/muse-spark-1.1"
        assert model.api_base == "https://api.meta.ai/v1"
        assert model.supports_thinking is True
        assert model.accepted_reasoning_efforts == {"minimal", "low", "medium", "high", "xhigh"}
        assert "stop" not in model.supported_params
        assert "temperature" in model.supported_params
        assert "tools" in model.supported_params
        # LiteLLM can't price custom-api_base models — router-level fallback pricing,
        # per 1M tokens, from https://dev.meta.ai/docs/getting-started/pricing-rate-limits
        assert model.pricing == {"input": 1.25, "cached_input": 0.15, "output": 4.25}
        # api_base defaults to None for models LiteLLM knows natively
        assert MODEL_CONFIG["gpt-5.6-sol"].api_base is None

    def test_kimi_k3_config(self):
        """Kimi K3 routes through LiteLLM's generic openai/ provider with a custom
        api_base pointing at Moonshot's first-party API (replaces the kimi-k2.6
        DeepInfra stand-in). Reasoning always on (low/high/max); temperature is
        fixed at 1.0 server-side so it must not be a supported param."""
        model = MODEL_CONFIG["kimi-k3"]
        assert model.provider == "moonshot"
        assert model.is_moonshot is True
        assert model.is_openai is False  # routed via openai/ prefix but not an OpenAI model
        assert model.name == "openai/kimi-k3"
        assert model.api_base == "https://api.moonshot.ai/v1"
        assert model.supports_thinking is True
        assert model.accepted_reasoning_efforts == {"low", "high", "max"}
        assert "temperature" not in model.supported_params
        assert "tools" in model.supported_params
        # Router-level fallback pricing, per 1M tokens, from
        # https://platform.kimi.ai/docs/pricing/chat-k3
        assert model.pricing == {"input": 3.00, "cached_input": 0.30, "output": 15.00}
        # The DeepInfra stand-in is gone
        assert "kimi-k2.6" not in MODEL_CONFIG

    @pytest.mark.parametrize("alias,pricing", [
        ("kimi-k3.1-pro", {"input": 2.00, "cached_input": 0.20, "output": 10.00}),
        ("kimi-k3.1-pro-highspeed", {"input": 4.00, "cached_input": 0.20, "output": 20.00}),
    ])
    def test_kimi_k3_1_pro_config(self, alias, pricing):
        """Kimi K3.1 Pro and its Highspeed variant share kimi-k3's Moonshot routing
        and parameter constraints; only the price differs."""
        model = MODEL_CONFIG[alias]
        assert model.provider == "moonshot"
        assert model.name == f"openai/{alias}"
        assert model.api_base == "https://api.moonshot.ai/v1"
        assert model.supports_thinking is True
        assert model.accepted_reasoning_efforts == {"low", "high", "max"}
        assert model.supported_params == MODEL_CONFIG["kimi-k3"].supported_params
        # Per 1M tokens, from https://platform.kimi.ai/docs/pricing/chat
        assert model.pricing == pricing

    def test_glm_5_3_flash_config(self):
        """GLM 5.3 Flash is the first OpenRouter-routed model, using LiteLLM's native
        "openrouter/" prefix (no custom api_base needed). Reasoning is mandatory with
        effort low/high/max — "medium" is rejected by the model."""
        model = MODEL_CONFIG["glm-5.3-flash"]
        assert model.provider == "openrouter"
        assert model.is_openrouter is True
        assert model.is_openai is False
        assert model.name == "openrouter/z-ai/glm-5.3-flash"
        assert model.api_base is None  # native LiteLLM provider, not the generic openai/ path
        assert model.supports_thinking is True
        assert model.accepted_reasoning_efforts == {"low", "high", "max"}
        assert "stop" not in model.supported_params  # rejected by the first-party Z.AI endpoint
        assert "temperature" in model.supported_params
        assert "tools" in model.supported_params
        # Router-level fallback pricing, per 1M tokens (50% launch discount as of
        # 2026-08-27), from https://openrouter.ai/z-ai/glm-5.3-flash
        assert model.pricing == {"input": 0.075, "cached_input": 0.015, "output": 0.25}
        # Pinned to the first-party Z.AI endpoint (reference fp8), fallback allowed
        assert model.extra_body == {"provider": {"order": ["z-ai"], "allow_fallbacks": True}}
        # extra_body defaults to None for models without request-body defaults
        assert MODEL_CONFIG["gpt-5.6-sol"].extra_body is None

    def test_gpt_6_2_sol_config(self):
        """Same limits, efforts and prices as gpt-6.1-sol: developers.openai.com/api/docs/models/gpt-6.2-sol"""
        new, old = MODEL_CONFIG["gpt-6.2-sol"], MODEL_CONFIG["gpt-6.1-sol"]
        assert new.name == "openai/gpt-6.2-sol"
        assert MODEL_CONFIG[new.name] is new
        assert {k: v for k, v in vars(new).items() if k != "name"} == {k: v for k, v in vars(old).items() if k != "name"}

    def test_grok_4_7_config(self):
        """docs.x.ai/docs/models/grok-4.7: effort low/medium/high/xhigh, double price from 200,000 tokens on."""
        model = MODEL_CONFIG["grok-4.7"]
        assert model.name == "xai/grok-4.7"
        assert model.is_xai is True
        assert model.supports_thinking is True
        assert model.accepted_reasoning_efforts == {"low", "medium", "high", "xhigh"}
        assert "stop" not in model.supported_params
        assert "tools" in model.supported_params
        assert model.pricing == {"input": 2.00, "cached_input": 0.50, "output": 6.00,
                                 "long_context_threshold": 199_999, "long_context_input_multiplier": 2.0,
                                 "long_context_output_multiplier": 2.0}
        assert model.authoritative_pricing is False  # LiteLLM first, it knows how xAI counts thinking

    def test_grok_4_6_config(self):
        """grok-4.6 has reasoning always on with configurable effort (low/medium/high/xhigh, default high)."""
        model = MODEL_CONFIG["grok-4.6"]
        assert model.provider == "xai"
        assert model.is_xai is True
        assert model.supports_thinking is True
        assert "reasoning_effort" in model.supported_params
        assert model.accepted_reasoning_efforts == {"low", "medium", "high", "xhigh"}
        assert "stop" not in model.supported_params  # rejected by reasoning models per xAI docs
        assert "tools" in model.supported_params

    def test_grok_4_5_config(self):
        """grok-4.5 has reasoning always on with configurable effort (low/medium/high, default high)."""
        model = MODEL_CONFIG["grok-4.5"]
        assert model.provider == "xai"
        assert model.is_xai is True
        assert model.supports_thinking is True
        assert "reasoning_effort" in model.supported_params
        assert model.accepted_reasoning_efforts == {"low", "medium", "high"}
        assert "stop" not in model.supported_params  # rejected by reasoning models per xAI docs
        assert "tools" in model.supported_params

    def test_grok_4_20_reasoning_config(self):
        """grok-4.20 has reasoning always on; rejects reasoning_effort and stop per xAI docs."""
        model = MODEL_CONFIG["grok-4.20"]
        assert model.provider == "xai"
        assert model.is_xai is True
        assert model.supports_thinking is True
        assert "reasoning_effort" not in model.supported_params
        assert "stop" not in model.supported_params  # rejected by reasoning models per xAI docs
        assert "tools" in model.supported_params

    def test_grok_4_20_non_reasoning_config(self):
        """grok-4.20-non-reasoning is the latency-optimized sibling; reasoning off, stop allowed."""
        model = MODEL_CONFIG["grok-4.20-non-reasoning"]
        assert model.provider == "xai"
        assert model.supports_thinking is False
        assert "stop" in model.supported_params
        assert "reasoning_effort" not in model.supported_params

    @pytest.mark.parametrize("alias", ["gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"])
    def test_gpt_5_6_family_config(self, alias):
        model = MODEL_CONFIG[alias]
        assert model.provider == "openai"
        assert model.supports_thinking is True
        assert "reasoning_effort" in model.supported_params
        assert "stream" in model.supported_params
        assert "tools" in model.supported_params
        # temperature rejected by the API (only default 1), so not in supported params
        assert "temperature" not in model.supported_params
        # same effort vocabulary as gpt-5.5
        assert model.accepted_reasoning_efforts == {"none", "low", "medium", "high", "xhigh"}

    def test_gpt_6_astra_config(self):
        model = MODEL_CONFIG["gpt-6-astra"]
        assert model.name == "openai/gpt-6-astra"
        assert MODEL_CONFIG[model.name] is model
        assert model.provider == "openai"
        assert model.supports_thinking is True
        assert {"reasoning_effort", "stream", "tools", "tool_choice"} <= model.supported_params
        assert "temperature" not in model.supported_params
        assert "top_p" not in model.supported_params
        assert model.accepted_reasoning_efforts == {"low", "medium", "high", "xhigh", "max"}
        assert model.pricing == {"input": 10.00, "cached_input": 1.00, "cache_write": 12.50, "output": 50.00,
                                 "long_context_threshold": 272_000, "long_context_input_multiplier": 2.0,
                                 "long_context_output_multiplier": 1.5}
        assert model.use_responses_api is True
        assert model.authoritative_pricing is True

    @pytest.mark.parametrize("alias", ["gpt-6.3-astra", "gpt-6.2-astra"])
    def test_gpt_6_2_and_6_3_astra_config(self, alias):
        model = MODEL_CONFIG[alias]
        assert model.name == f"openai/{alias}"
        assert MODEL_CONFIG[model.name] is model
        assert model.provider == "openai"
        assert model.supports_thinking is True
        assert {"reasoning_effort", "stream", "tools", "tool_choice"} <= model.supported_params
        assert "temperature" not in model.supported_params
        assert "top_p" not in model.supported_params
        assert model.accepted_reasoning_efforts == {"low", "medium", "high", "xhigh", "max"}
        assert model.pricing == {"input": 8.00, "cached_input": 0.40, "cache_write": 10.00, "output": 40.00,
                                 "long_context_threshold": 272_000, "long_context_input_multiplier": 2.0,
                                 "long_context_output_multiplier": 1.5}
        assert model.max_output_tokens == 128_000
        assert model.use_responses_api is True
        assert model.authoritative_pricing is True

    def test_gpt_6_1_sol_config(self):
        model = MODEL_CONFIG["gpt-6.1-sol"]
        assert model.name == "openai/gpt-6.1-sol"
        assert MODEL_CONFIG[model.name] is model
        assert model.provider == "openai"
        assert model.supports_thinking is True
        assert {"reasoning_effort", "stream", "tools", "tool_choice"} <= model.supported_params
        assert "temperature" not in model.supported_params
        assert "top_p" not in model.supported_params
        assert model.accepted_reasoning_efforts == {"low", "medium", "high", "xhigh", "max"}
        assert model.pricing == {"input": 2.00, "cached_input": 0.10, "cache_write": 2.50, "output": 10.00,
                                 "long_context_threshold": 272_000, "long_context_input_multiplier": 2.0,
                                 "long_context_output_multiplier": 1.5}
        assert model.max_output_tokens == 128_000
        assert model.use_responses_api is True
        assert model.authoritative_pricing is True

    def test_gpt_6_1_terra_config(self):
        model = MODEL_CONFIG["gpt-6.1-terra"]
        assert model.name == "openai/gpt-6.1-terra"
        assert MODEL_CONFIG[model.name] is model
        assert model.provider == "openai"
        assert model.supports_thinking is True
        assert {"reasoning_effort", "stream", "tools", "tool_choice"} <= model.supported_params
        assert "temperature" not in model.supported_params
        assert "top_p" not in model.supported_params
        assert model.accepted_reasoning_efforts == {"none", "low", "medium", "high", "xhigh", "max"}
        assert model.pricing == {"input": 1.00, "cached_input": 0.05, "cache_write": 1.25, "output": 5.00,
                                 "long_context_threshold": 272_000, "long_context_input_multiplier": 2.0,
                                 "long_context_output_multiplier": 1.5}
        assert model.max_output_tokens == 128_000
        assert model.use_responses_api is True
        assert model.authoritative_pricing is True

    @pytest.mark.parametrize("alias,pricing", [
        ("gpt-6-sol", {"input": 2.00, "cached_input": 0.20, "cache_write": 2.50, "output": 10.00}),
        ("gpt-6-luna", {"input": 0.10, "cached_input": 0.01, "cache_write": 0.125, "output": 0.50}),
    ])
    def test_gpt_6_sol_luna_config(self, alias, pricing):
        model = MODEL_CONFIG[alias]
        assert model.name == f"openai/{alias}"
        assert MODEL_CONFIG[model.name] is model
        assert model.provider == "openai"
        assert model.supports_thinking is True
        assert {"reasoning_effort", "stream", "tools", "tool_choice"} <= model.supported_params
        assert "temperature" not in model.supported_params
        assert "top_p" not in model.supported_params
        assert model.accepted_reasoning_efforts == {"none", "low", "medium", "high", "xhigh", "max"}
        assert model.pricing == {**pricing, "long_context_threshold": 272_000,
                                 "long_context_input_multiplier": 2.0, "long_context_output_multiplier": 1.5}
        assert model.use_responses_api is True
        assert model.authoritative_pricing is True

    def test_gpt_5_5_config(self):
        model = MODEL_CONFIG["gpt-5.5"]
        assert model.provider == "openai"
        assert model.supports_thinking is True
        assert "reasoning_effort" in model.supported_params
        assert "stream" in model.supported_params
        assert "tools" in model.supported_params
        # gpt-5.5 uses a different effort vocabulary: drops "minimal", adds "none" + "xhigh"
        assert model.accepted_reasoning_efforts == {"none", "low", "medium", "high", "xhigh"}

    @pytest.mark.parametrize("alias", ["gpt-5.4-mini", "gpt-5.4-nano"])
    def test_gpt_5_4_models_config(self, alias):
        model = MODEL_CONFIG[alias]
        assert model.provider == "openai"
        assert model.supports_thinking is True
        assert "reasoning_effort" in model.supported_params
        assert "stream" in model.supported_params
        assert "tools" in model.supported_params
        assert model.accepted_reasoning_efforts == {"minimal", "low", "medium", "high"}

    @pytest.mark.parametrize("alias", [
        "nemotron-3-super", "nemotron-3-nano-30b",
    ])
    def test_deepinfra_nemotron_models(self, alias):
        model = MODEL_CONFIG[alias]
        assert model.provider == "deepinfra"
        assert model.is_deepinfra is True
        assert model.supports_thinking is False
        assert "stream" in model.supported_params
        assert "tools" in model.supported_params
        assert "temperature" in model.supported_params
        assert model.name.startswith("deepinfra/nvidia/")

    @pytest.mark.parametrize("alias,name_prefix", [
        ("deepseek-v4.1-flash", "deepinfra/deepseek-ai/"),
        ("deepseek-v4-pro", "deepinfra/deepseek-ai/"),
        ("deepseek-v4-flash", "deepinfra/deepseek-ai/"),
        ("glm-5.2", "deepinfra/zai-org/"),
        ("minimax-m3", "deepinfra/MiniMaxAI/"),
        ("qwen3.5-397b", "deepinfra/Qwen/"),
        ("nemotron-3-ultra", "deepinfra/nvidia/"),
    ])
    def test_deepinfra_open_weight_models(self, alias, name_prefix):
        model = MODEL_CONFIG[alias]
        assert model.provider == "deepinfra"
        assert model.is_deepinfra is True
        assert model.supports_thinking is True  # these reason server-side by default
        assert model.name.startswith(name_prefix)
        assert "stream" in model.supported_params
        assert "tools" in model.supported_params
        assert "temperature" in model.supported_params
        # LiteLLM's cost map lags new DeepInfra models, so each carries fallback pricing.
        assert model.pricing and "input" in model.pricing and "output" in model.pricing

    @pytest.mark.parametrize("alias", ["deepseek-v4.1-flash", "deepseek-v4-pro", "deepseek-v4-flash"])
    def test_deepseek_v4_family_reasoning_effort(self, alias):
        """DeepInfra validates reasoning_effort for the DeepSeek V4 family; omitting it disables thinking entirely."""
        model = MODEL_CONFIG[alias]
        assert "reasoning_effort" in model.supported_params
        assert model.accepted_reasoning_efforts == {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
        assert model.name.startswith("deepinfra/deepseek-ai/DeepSeek-V4")

    def test_qwen38_max_partner_model(self):
        """Qwen3.8-Max is a closed-weight partner model on DeepInfra, served non-reasoning."""
        model = MODEL_CONFIG["qwen3.8-max"]
        assert model.provider == "deepinfra"
        assert model.is_deepinfra is True
        assert model.supports_thinking is True  # DeepInfra deployment reasons by default (probe 2026-09-12)
        assert model.name == "deepinfra/Qwen/Qwen3.8-Max"
        assert "tools" in model.supported_params
        assert model.pricing == {"input": 1.65, "cached_input": 0.206, "output": 4.95}

    def test_nemotron_3_super_is_120b_moe(self):
        model = MODEL_CONFIG["nemotron-3-super"]
        assert "120B" in model.name
        assert "A12B" in model.name  # 12B active params


# ---------------------------------------------------------------------------
# EmbeddingModel registry
# ---------------------------------------------------------------------------

class TestEmbeddingModel:

    def test_class_basic_fields(self):
        m = EmbeddingModel(
            name="provider/some-model",
            provider="openai",
            supported_inputs={"text"},
            max_dimensions=1024,
            default_dimensions=1024,
        )
        assert m.name == "provider/some-model"
        assert m.provider == "openai"
        assert m.supported_inputs == {"text"}
        assert m.max_dimensions == 1024
        assert m.default_dimensions == 1024
        assert m.recommended_dimensions == ()
        assert m.max_input_tokens is None
        assert m.supports_aggregation is False

    def test_provider_helpers(self):
        oa = EmbeddingModel(
            name="openai/x", provider="openai",
            supported_inputs={"text"}, max_dimensions=1, default_dimensions=1,
        )
        gm = EmbeddingModel(
            name="gemini/x", provider="gemini",
            supported_inputs={"text"}, max_dimensions=1, default_dimensions=1,
        )
        assert oa.is_openai is True and oa.is_gemini is False
        assert gm.is_openai is False and gm.is_gemini is True


class TestEmbeddingRegistry:

    def test_three_aliases_registered(self):
        assert "openai-embedding-3-large" in EMBEDDING_MODEL_CONFIG
        assert "openai-embedding-3-small" in EMBEDDING_MODEL_CONFIG
        assert "gemini-embedding-2" in EMBEDDING_MODEL_CONFIG

    def test_full_names_also_keyed(self):
        assert "openai/text-embedding-3-large" in EMBEDDING_MODEL_CONFIG
        assert "openai/text-embedding-3-small" in EMBEDDING_MODEL_CONFIG
        assert "gemini/gemini-embedding-2" in EMBEDDING_MODEL_CONFIG

    def test_alias_and_fullname_resolve_to_same_object(self):
        a = EMBEDDING_MODEL_CONFIG["openai-embedding-3-large"]
        b = EMBEDDING_MODEL_CONFIG["openai/text-embedding-3-large"]
        assert a is b

    def test_openai_large_specs(self):
        m = EMBEDDING_MODEL_CONFIG["openai-embedding-3-large"]
        assert m.provider == "openai"
        assert m.supported_inputs == {"text"}
        assert m.max_dimensions == 3072
        assert m.default_dimensions == 3072
        assert m.recommended_dimensions == (256, 1024, 3072)
        assert m.max_input_tokens == 8192
        assert m.supports_aggregation is False

    def test_openai_small_specs(self):
        m = EMBEDDING_MODEL_CONFIG["openai-embedding-3-small"]
        assert m.max_dimensions == 1536
        assert m.default_dimensions == 1536
        assert m.recommended_dimensions == (512, 1536)
        assert m.supported_inputs == {"text"}
        assert m.supports_aggregation is False

    def test_gemini_specs(self):
        m = EMBEDDING_MODEL_CONFIG["gemini-embedding-2"]
        assert m.provider == "gemini"
        assert m.supported_inputs == {"text", "image", "audio", "video", "pdf"}
        assert m.max_dimensions == 3072
        assert m.default_dimensions == 3072
        assert m.recommended_dimensions == (768, 1536, 3072)
        assert m.max_input_tokens == 8192
        assert m.supports_aggregation is True


class TestResolveEmbeddingAlias:

    def test_known_alias(self):
        m = resolve_embedding_alias("openai-embedding-3-large")
        assert m.name == "openai/text-embedding-3-large"

    def test_full_name_lookup(self):
        m = resolve_embedding_alias("gemini/gemini-embedding-2")
        assert m.provider == "gemini"

    def test_unknown_alias_raises(self):
        with pytest.raises(RouterError) as exc:
            resolve_embedding_alias("not-a-real-model")
        assert exc.value.code == "INVALID_MODEL"
        assert "not-a-real-model" in exc.value.message


class TestGroqHosted:
    @pytest.mark.parametrize("alias", ["gpt-oss-120b", "gpt-oss-20b"])
    def test_gpt_oss_is_groq_provider(self, alias):
        model = MODEL_CONFIG[alias]
        assert model.provider == "groq"
        assert model.is_groq is True
        assert model.name.startswith("groq/openai/")

