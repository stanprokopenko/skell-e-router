"""Gemini finish reason MALFORMED_RESPONSE: retry when safe, otherwise a clear error."""

import threading
import time
import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from skell_e_router.errors import MalformedProviderResponse
from skell_e_router.gemini_direct import (
    _call_gemini_direct,
    _call_gemini_direct_stream,
    _chunk_has_output,
    _client_cache,
    _malformed_finish_reason,
    _retry_malformed_stream,
)
from tests.helpers import FAKE_GEMINI_KEY, make_gemini_response, make_model


def _chunk(text=None, finish_reason=None):
    """A stream chunk with real attribute lookups (a MagicMock would invent fields)."""
    part = SimpleNamespace(text=text, function_call=None)
    candidate = SimpleNamespace(content=SimpleNamespace(parts=[part]), finish_reason=finish_reason)
    return SimpleNamespace(candidates=[candidate])


def _malformed_chunk(text=None):
    return _chunk(text=text, finish_reason="MALFORMED_RESPONSE")


def _bare_config():
    config = MagicMock()
    for attr in ("max_output_tokens", "temperature", "top_p", "top_k", "stop_sequences",
                 "thinking_config", "safety_settings", "candidate_count", "tool_config",
                 "http_options"):
        setattr(config, attr, None)
    return config


@pytest.fixture(autouse=True)
def clear_client_cache():
    _client_cache.clear()


class TestMalformedFinishReason:
    @pytest.mark.parametrize("reason", ["MALFORMED_RESPONSE", "MALFORMED_FUNCTION_CALL"])
    def test_plain_string(self, reason):
        assert _malformed_finish_reason(make_gemini_response(finish_reason=reason)) == reason

    @pytest.mark.parametrize("reason", ["STOP", "MAX_TOKENS", "SAFETY", "UNEXPECTED_TOOL_CALL", None])
    def test_other_reasons_are_not_malformed(self, reason):
        assert _malformed_finish_reason(make_gemini_response(finish_reason=reason)) is None

    def test_no_candidates(self):
        assert _malformed_finish_reason(SimpleNamespace(candidates=None)) is None
        assert _malformed_finish_reason(SimpleNamespace(candidates=[])) is None

    def test_real_sdk_response_with_a_finish_reason_the_sdk_does_not_know(self):
        """google-genai parses an unknown finish reason into a named FinishReason member."""
        types = pytest.importorskip("google.genai.types")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            response = types.GenerateContentResponse.model_validate({"candidates": [{
                "finish_reason": "MALFORMED_RESPONSE",
                "content": {"role": "model", "parts": [{"text": "partial te"}]},
            }]})
            stop = types.GenerateContentResponse.model_validate({"candidates": [{
                "finish_reason": "STOP",
                "content": {"role": "model", "parts": [{"text": "done"}]},
            }]})
        assert _malformed_finish_reason(response) == "MALFORMED_RESPONSE"
        assert _malformed_finish_reason(stop) is None
        assert _chunk_has_output(response) is True


class TestNonStreaming:
    def _call(self, responses):
        mock_genai = MagicMock()
        generate = mock_genai.Client.return_value.models.generate_content
        generate.side_effect = responses
        with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", True), \
             patch("skell_e_router.gemini_direct.genai", mock_genai), \
             patch("skell_e_router.gemini_direct.time.sleep") as sleep:
            try:
                return _call_gemini_direct("gemini/gemini-4-hydrogen", ["hi"], None,
                                           _bare_config(), None, FAKE_GEMINI_KEY), generate, sleep
            except MalformedProviderResponse as exc:
                return exc, generate, sleep

    def test_retries_and_returns_the_good_answer(self):
        bad = make_gemini_response(text="garb", finish_reason="MALFORMED_RESPONSE")
        good = make_gemini_response(text="fine")
        (response, _duration), generate, sleep = self._call([bad, good])
        assert response is good
        assert generate.call_count == 2
        sleep.assert_not_called()

    def test_raises_after_three_malformed_answers(self):
        bad = [make_gemini_response(text="", finish_reason="MALFORMED_RESPONSE") for _ in range(3)]
        exc, generate, _ = self._call(bad)
        assert isinstance(exc, MalformedProviderResponse)
        assert (exc.finish_reason, exc.attempts, exc.partial_output) == ("MALFORMED_RESPONSE", 3, False)
        assert generate.call_count == 3

    def test_invalid_function_call_is_resent_too(self):
        bad = make_gemini_response(text="", finish_reason="MALFORMED_FUNCTION_CALL")
        good = make_gemini_response(text="", function_call_parts=[{"name": "get_weather", "args": {"city": "Paris"}}])
        (response, _duration), generate, _ = self._call([bad, good])
        assert response is good
        assert generate.call_count == 2

    def test_invalid_function_call_three_times_raises_with_its_own_finish_reason(self):
        bad = [make_gemini_response(text="", finish_reason="MALFORMED_FUNCTION_CALL") for _ in range(3)]
        exc, _, _ = self._call(bad)
        assert isinstance(exc, MalformedProviderResponse)
        assert (exc.finish_reason, exc.attempts) == ("MALFORMED_FUNCTION_CALL", 3)

    def test_discarded_responses_are_handed_back(self):
        bad1 = make_gemini_response(text="x", finish_reason="MALFORMED_RESPONSE")
        bad2 = make_gemini_response(text="", finish_reason="MALFORMED_FUNCTION_CALL")
        good = make_gemini_response(text="fine")
        mock_genai = MagicMock()
        mock_genai.Client.return_value.models.generate_content.side_effect = [bad1, bad2, good]
        discarded = []
        with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", True), \
             patch("skell_e_router.gemini_direct.genai", mock_genai):
            response, _ = _call_gemini_direct("gemini/gemini-4-hydrogen", ["hi"], None,
                                              _bare_config(), None, FAKE_GEMINI_KEY, discarded=discarded)
        assert response is good
        assert discarded == [bad1, bad2]

    def test_transient_error_and_malformed_answer_share_the_attempt_limit(self):
        class TimeoutError_(Exception):
            pass
        bad = make_gemini_response(text="", finish_reason="MALFORMED_RESPONSE")
        exc, generate, sleep = self._call([TimeoutError_(), bad, bad])
        assert isinstance(exc, MalformedProviderResponse)
        assert exc.attempts == 3
        assert generate.call_count == 3
        assert sleep.call_count == 1

    def test_ask_ai_surfaces_a_provider_error_with_its_own_category(self):
        from skell_e_router.utils import RouterError, _ask_ai_direct_gemini
        model = make_model(provider="gemini", name="gemini/gemini-4-hydrogen",
                           supported_params={"max_tokens", "stream"})
        with patch("skell_e_router.utils._call_gemini_direct",
                   side_effect=MalformedProviderResponse("MALFORMED_RESPONSE", attempts=3)), \
             patch("skell_e_router.utils._convert_messages_to_contents", return_value=(None, ["<content>"])), \
             patch("skell_e_router.utils._build_generate_config", return_value=(MagicMock(), None)):
            with pytest.raises(RouterError) as caught:
                _ask_ai_direct_gemini(model, [{"role": "user", "content": "hi"}],
                                      FAKE_GEMINI_KEY, "none", True, None, {})
        error = caught.value
        assert error.code == "PROVIDER_ERROR"
        assert error.message == "Provider returned a malformed response."
        assert error.details == {
            "provider": "gemini", "model": "gemini/gemini-4-hydrogen", "direct_sdk": True,
            "category": "malformed_response", "finish_reason": "MALFORMED_RESPONSE",
            "attempts": 3, "partial_output": False,
        }
        assert error.__cause__ is None and error.__context__ is None


class TestDiscardedAttemptCost:
    """gemini-4-hydrogen: $1.50 in, $7.50 out, $0.075 cached per 1M tokens."""

    MODEL = "gemini/gemini-4-hydrogen"

    def test_cost_without_discarded_attempts_is_unchanged(self):
        from skell_e_router.gemini_direct import _build_response
        good = make_gemini_response(prompt_tokens=1000, completion_tokens=200, reasoning_tokens=300)
        result = _build_response(good, self.MODEL, 0.1)
        assert result.cost == pytest.approx((1000 * 1.50 + 500 * 7.50) / 1e6)
        assert result.provider_specific_fields is None

    def test_cost_includes_discarded_attempts_and_tokens_stay_final(self):
        from skell_e_router.gemini_direct import _build_response
        bad = make_gemini_response(text="x", prompt_tokens=1000, completion_tokens=40, reasoning_tokens=60,
                                   cached_tokens=400, finish_reason="MALFORMED_RESPONSE")
        good = make_gemini_response(prompt_tokens=1000, completion_tokens=200, reasoning_tokens=300)
        result = _build_response(good, self.MODEL, 0.1, discarded=[bad])
        final_cost = (1000 * 1.50 + 500 * 7.50) / 1e6
        bad_cost = (600 * 1.50 + 400 * 0.075 + 100 * 7.50) / 1e6
        assert result.cost == pytest.approx(final_cost + bad_cost)
        assert (result.prompt_tokens, result.completion_tokens, result.reasoning_tokens) == (1000, 200, 300)
        assert result.finish_reason == "STOP"
        (record,) = result.provider_specific_fields["discarded_attempts"]
        assert record["finish_reason"] == "MALFORMED_RESPONSE"
        assert (record["prompt_tokens"], record["completion_tokens"], record["reasoning_tokens"]) == (1000, 40, 60)
        assert record["cost"] == pytest.approx(bad_cost)

    def test_discarded_attempt_without_usage_adds_nothing(self):
        from skell_e_router.gemini_direct import _build_response
        bad = SimpleNamespace(candidates=[SimpleNamespace(finish_reason="MALFORMED_RESPONSE", content=None)],
                              usage_metadata=None)
        good = make_gemini_response(prompt_tokens=1000, completion_tokens=200)
        result = _build_response(good, self.MODEL, 0.1, discarded=[bad])
        assert result.cost == pytest.approx((1000 * 1.50 + 200 * 7.50) / 1e6)
        assert result.provider_specific_fields["discarded_attempts"][0]["cost"] is None

    def test_a_known_charge_stays_when_the_last_answer_has_no_usage(self):
        from skell_e_router.gemini_direct import _build_response
        bad = make_gemini_response(text="x", prompt_tokens=1000, completion_tokens=100,
                                   finish_reason="MALFORMED_RESPONSE")
        good = make_gemini_response(text="fine")
        good.usage_metadata = None
        result = _build_response(good, self.MODEL, 0.1, discarded=[bad])
        assert result.cost == pytest.approx((1000 * 1.50 + 100 * 7.50) / 1e6)
        assert _build_response(good, self.MODEL, 0.1).cost is None

    def test_an_answer_cut_off_while_thinking_costs_its_input_and_thinking(self):
        from skell_e_router.gemini_direct import _build_response
        cut = make_gemini_response(text="", prompt_tokens=1000, completion_tokens=None, reasoning_tokens=300,
                                   finish_reason="MAX_TOKENS")
        result = _build_response(cut, self.MODEL, 0.1)
        assert result.cost == pytest.approx((1000 * 1.50 + 300 * 7.50) / 1e6)
        assert result.completion_tokens is None

    def test_ask_ai_reports_the_resend_in_cost(self):
        from skell_e_router.utils import _ask_ai_direct_gemini
        bad = make_gemini_response(text="x", prompt_tokens=1000, completion_tokens=100,
                                   finish_reason="MALFORMED_RESPONSE")
        good = make_gemini_response(text="fine", prompt_tokens=1000, completion_tokens=200)
        mock_genai = MagicMock()
        mock_genai.Client.return_value.models.generate_content.side_effect = [bad, good]
        model = make_model(provider="gemini", name=self.MODEL, supported_params={"max_tokens", "stream"})
        with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", True), \
             patch("skell_e_router.gemini_direct.genai", mock_genai), \
             patch("skell_e_router.utils._convert_messages_to_contents", return_value=(None, ["<content>"])), \
             patch("skell_e_router.utils._build_generate_config", return_value=(_bare_config(), None)):
            result = _ask_ai_direct_gemini(model, [{"role": "user", "content": "hi"}],
                                           FAKE_GEMINI_KEY, "none", True, None, {})
        assert result.content == "fine"
        assert result.cost == pytest.approx((2000 * 1.50 + 300 * 7.50) / 1e6)
        assert len(result.provider_specific_fields["discarded_attempts"]) == 1


class _Overloaded(Exception):
    code = 503


class TestAFailedCallSaysWhatItCost:
    """What Google billed for malformed answers reaches the caller with the error."""

    MODEL = "gemini-4-hydrogen"
    BAD_COST = (1000 * 1.50 + 100 * 7.50) / 1e6

    def _bad(self, **more):
        return make_gemini_response(**{"text": "", "prompt_tokens": 1000, "completion_tokens": 100,
                                       "finish_reason": "MALFORMED_RESPONSE", **more})

    def _ask(self, answers, **kwargs):
        from skell_e_router.utils import RouterError, ask_ai
        mock_genai = MagicMock()
        generate = mock_genai.Client.return_value.models.generate_content
        generate.side_effect = answers
        with patch("skell_e_router.gemini_direct.genai", mock_genai), \
             patch("skell_e_router.gemini_direct.time.sleep"), \
             patch.dict("os.environ", {"GEMINI_API_KEY": FAKE_GEMINI_KEY}):
            with pytest.raises(RouterError) as caught:
                ask_ai(self.MODEL, "hi", rich_response=True, **kwargs)
        return caught.value, generate

    def test_three_malformed_answers_keep_all_three_charges(self):
        error, generate = self._ask([self._bad(), self._bad(), self._bad()])
        assert generate.call_count == 3 and error.details["category"] == "malformed_response"
        assert error.details["cost"] == pytest.approx(3 * self.BAD_COST)
        assert [(r["prompt_tokens"], r["completion_tokens"]) for r in error.details["discarded_attempts"]] == [(1000, 100)] * 3

    def test_one_attempt_keeps_its_charge(self):
        error, _ = self._ask([self._bad()], max_attempts=1)
        assert error.details["cost"] == pytest.approx(self.BAD_COST) and error.details["attempts"] == 1

    def test_the_charge_survives_when_another_error_ends_the_call(self):
        error, _ = self._ask([self._bad(), _Overloaded(), _Overloaded()])
        assert error.details["category"] == "unavailable"
        assert error.details["cost"] == pytest.approx(self.BAD_COST)

    def test_an_answer_without_an_output_count_costs_its_input(self):
        error, _ = self._ask([self._bad(completion_tokens=None)], max_attempts=1)
        assert error.details["cost"] == pytest.approx(1000 * 1.50 / 1e6)

    def test_no_usage_is_an_unknown_cost_and_not_zero(self):
        bad = SimpleNamespace(candidates=[SimpleNamespace(finish_reason="MALFORMED_RESPONSE", content=None)],
                              usage_metadata=None)
        error, _ = self._ask([bad], max_attempts=1)
        assert error.details["cost"] is None and len(error.details["discarded_attempts"]) == 1

    def test_a_call_that_got_no_answer_names_no_cost(self):
        error, _ = self._ask([_Overloaded()] * 3)
        assert "cost" not in error.details and "discarded_attempts" not in error.details


class TestCancelEvent:
    """After it is set nothing more is sent. The answer under way still counts."""

    _bad = TestAFailedCallSaysWhatItCost._bad
    _ask = TestAFailedCallSaysWhatItCost._ask
    MODEL = TestAFailedCallSaysWhatItCost.MODEL

    def _sets(self, event, result):
        def answer(**_kwargs):
            event.set()
            if isinstance(result, Exception):
                raise result
            return result
        return answer

    @pytest.mark.parametrize("ends", ["overloaded", "malformed"])
    def test_no_retry_after_it_is_set(self, ends):
        event = threading.Event()
        error, generate = self._ask(self._sets(event, _Overloaded() if ends == "overloaded" else self._bad()),
                                    cancel_event=event)
        assert generate.call_count == 1
        if ends == "malformed":
            assert error.details["attempts"] == 1 and error.details["cost"] > 0

    def test_it_ends_the_wait_between_two_attempts(self):
        event = threading.Event()
        timer = threading.Timer(0.05, event.set)

        def answer(**_kwargs):
            timer.start()
            raise _Overloaded()

        started = time.monotonic()
        _error, generate = self._ask(answer, cancel_event=event)
        assert generate.call_count == 1 and time.monotonic() - started < 1.5

    def test_set_before_the_call_sends_nothing(self):
        event = threading.Event()
        event.set()
        error, generate = self._ask([], cancel_event=event)
        assert error.code == "CANCELLED" and generate.call_count == 0

    @pytest.mark.parametrize("stream", [False, True])
    def test_set_while_the_client_starts_sends_nothing(self, stream):
        from skell_e_router.utils import RouterError, ask_ai
        event, sent = threading.Event(), []
        client = MagicMock()
        client.models.generate_content.side_effect = lambda **_kwargs: sent.append(1)

        def lazy(**_kwargs):  # as the SDK's own: nothing goes out before the first chunk
            sent.append(1)
            yield _chunk(text="x")

        client.models.generate_content_stream.side_effect = lazy

        def start(_api_key):
            event.set()
            return client

        with patch("skell_e_router.gemini_direct._get_gemini_client", start),              patch.dict("os.environ", {"GEMINI_API_KEY": FAKE_GEMINI_KEY}):
            with pytest.raises(RouterError) as caught:
                list(ask_ai(self.MODEL, "hi", cancel_event=event, stream=stream))
        assert caught.value.code == "CANCELLED" and sent == []

    def test_an_answer_that_arrives_is_returned(self):
        from skell_e_router.utils import ask_ai
        event = threading.Event()
        mock_genai = MagicMock()
        mock_genai.Client.return_value.models.generate_content.side_effect = self._sets(
            event, make_gemini_response(text="fine"))
        with patch("skell_e_router.gemini_direct.genai", mock_genai), \
             patch.dict("os.environ", {"GEMINI_API_KEY": FAKE_GEMINI_KEY}):
            assert ask_ai(self.MODEL, "hi", cancel_event=event) == "fine"

    def test_a_malformed_stream_is_not_opened_again(self):
        event = threading.Event()
        opened = []

        def stream():
            event.set()
            yield _malformed_chunk()

        with pytest.raises(MalformedProviderResponse):
            list(_retry_malformed_stream(stream(), lambda: opened.append(1), 3, event))
        assert opened == []

    @pytest.mark.parametrize(("model", "more"), [
        ("claude-haiku-4-5", {}), ("gpt-6.1-sol", {}), ("gemini-4-hydrogen", {"direct_sdk": False})])
    def test_other_routes_refuse_it_before_anything_is_sent(self, model, more):
        from skell_e_router.utils import RouterError, ask_ai
        keys = {f"{name}_API_KEY": "k" for name in ("GEMINI", "ANTHROPIC", "OPENAI")}
        with patch("skell_e_router.utils._perform_completion") as completion, \
             patch("skell_e_router.utils._ask_ai_direct_anthropic") as anthropic, patch.dict("os.environ", keys):
            with pytest.raises(RouterError) as caught:
                ask_ai(model, "hi", cancel_event=threading.Event(), **more)
        assert caught.value.code == "INVALID_PARAM" and "cancel_event" in caught.value.message
        completion.assert_not_called()
        anthropic.assert_not_called()


class TestXhighNeedsDirectSdk:
    def test_litellm_path_rejects_xhigh_with_a_clear_message(self):
        from skell_e_router.utils import RouterError, ask_ai
        with patch("skell_e_router.utils._perform_completion") as completion, \
             patch.dict("os.environ", {"GEMINI_API_KEY": FAKE_GEMINI_KEY}):
            with pytest.raises(RouterError) as caught:
                ask_ai("gemini-4-hydrogen", "hi", reasoning_effort="xhigh", direct_sdk=False)
        assert caught.value.code == "INVALID_PARAM"
        assert "direct_sdk=False" in caught.value.message
        assert "xhigh" in caught.value.message
        completion.assert_not_called()

    def test_litellm_path_still_takes_high(self):
        from skell_e_router.utils import ask_ai
        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock()]
        mock_resp.choices[0].message.content = "from litellm"
        with patch("skell_e_router.utils._perform_completion", return_value=(mock_resp, 0.5)) as completion, \
             patch.dict("os.environ", {"GEMINI_API_KEY": FAKE_GEMINI_KEY}):
            assert ask_ai("gemini-4-hydrogen", "hi", reasoning_effort="high", direct_sdk=False) == "from litellm"
        completion.assert_called_once()

    def test_a_model_that_does_not_accept_xhigh_keeps_its_own_error(self):
        from skell_e_router.utils import RouterError, ask_ai
        with patch.dict("os.environ", {"GEMINI_API_KEY": FAKE_GEMINI_KEY}):
            with pytest.raises(RouterError, match="must be one of"):
                ask_ai("gemini-4-carbon", "hi", reasoning_effort="xhigh", direct_sdk=False)


class TestStreaming:
    def test_restarts_when_nothing_was_delivered(self):
        first = iter([_chunk(), _malformed_chunk()])
        good = [_chunk(), _chunk("Hel"), _chunk("lo", finish_reason="STOP")]
        reopen = MagicMock(return_value=iter(good))
        assert list(_retry_malformed_stream(first, reopen)) == good
        reopen.assert_called_once()

    def test_raises_after_output_was_delivered(self):
        delivered = _chunk("Hel")
        reopen = MagicMock()
        stream = _retry_malformed_stream(iter([delivered, _malformed_chunk("lo")]), reopen)
        assert next(stream) is delivered
        with pytest.raises(MalformedProviderResponse) as caught:
            next(stream)
        assert (caught.value.attempts, caught.value.partial_output) == (1, True)
        reopen.assert_not_called()

    def test_gives_up_after_three_empty_malformed_streams(self):
        reopen = MagicMock(side_effect=lambda: iter([_malformed_chunk()]))
        with pytest.raises(MalformedProviderResponse) as caught:
            list(_retry_malformed_stream(iter([_malformed_chunk()]), reopen))
        assert (caught.value.attempts, caught.value.partial_output) == (3, False)
        assert reopen.call_count == 2

    def test_healthy_stream_keeps_every_chunk_in_order(self):
        chunks = [_chunk(), _chunk("a"), _chunk(), _chunk("b", finish_reason="STOP")]
        reopen = MagicMock()
        assert list(_retry_malformed_stream(iter(chunks), reopen)) == chunks
        reopen.assert_not_called()

    def test_stream_with_no_output_at_all_still_yields_its_chunks(self):
        chunks = [_chunk(), _chunk(finish_reason="STOP")]
        assert list(_retry_malformed_stream(iter(chunks), MagicMock())) == chunks

    def test_call_gemini_direct_stream_reopens_through_the_sdk(self):
        mock_genai = MagicMock()
        good = [_chunk("ok", finish_reason="STOP")]
        open_stream = mock_genai.Client.return_value.models.generate_content_stream
        open_stream.side_effect = [iter([_malformed_chunk()]), iter(good)]
        with patch("skell_e_router.gemini_direct.GENAI_AVAILABLE", True), \
             patch("skell_e_router.gemini_direct.genai", mock_genai):
            stream = _call_gemini_direct_stream("gemini/gemini-4-hydrogen", ["hi"], None,
                                                _bare_config(), None, FAKE_GEMINI_KEY)
            assert open_stream.call_count == 1  # first stream opens at call time
            assert list(stream) == good
        assert open_stream.call_count == 2
        assert open_stream.call_args_list[0] == open_stream.call_args_list[1]

    def test_ask_ai_stream_ends_with_a_provider_error(self):
        from skell_e_router.utils import RouterError, _ask_ai_direct_gemini
        model = make_model(provider="gemini", name="gemini/gemini-4-hydrogen",
                           supported_params={"max_tokens", "stream"})
        delivered = _chunk("Hel")
        source = _retry_malformed_stream(iter([delivered, _malformed_chunk()]), MagicMock())
        with patch("skell_e_router.utils._call_gemini_direct_stream", return_value=source), \
             patch("skell_e_router.utils._convert_messages_to_contents", return_value=(None, ["<content>"])), \
             patch("skell_e_router.utils._build_generate_config", return_value=(MagicMock(), None)):
            stream = _ask_ai_direct_gemini(model, [{"role": "user", "content": "hi"}],
                                           FAKE_GEMINI_KEY, "none", False, None, {"stream": True})
        assert next(stream) is delivered
        with pytest.raises(RouterError) as caught:
            next(stream)
        assert caught.value.code == "PROVIDER_ERROR"
        assert caught.value.details["category"] == "malformed_response"
        assert caught.value.details["partial_output"] is True
        assert caught.value.details["attempts"] == 1
