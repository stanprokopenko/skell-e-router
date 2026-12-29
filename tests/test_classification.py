"""Offline contract checks for TypeSafe classification, with no paid requests."""

from copy import deepcopy
from functools import partial
from types import SimpleNamespace
from tenacity import Retrying
import base64
import json
import math
import traceback
from unittest.mock import MagicMock

import pytest
import requests

from skell_e_router import classify, ClassificationResponse, RouterError, resolve_classification_alias
from skell_e_router import classification as implementation
from skell_e_router.model_config import MODEL_CONFIG


QUESTIONS = {
    "route": {"type": "choice", "instructions": "Choose queue", "criteria": {"billing": "Refunds", "tech": None}},
    "urgent": {"type": "noul", "instructions": "Is this urgent?"},
    "severity": {"type": "score", "instructions": "Rate severity", "criteria": ["Low", "High"]},
}
ANSWER = {
    "model": "jev-1.13.0",
    "answers": {
        "route": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.9, "tech": 0.1}, "confidence": 0.6},
        "urgent": {"type": "noul", "noul": 0.7},
        "severity": {"type": "score", "score": 0.8, "probabilities": {"0": 0.2, "1": 0.8}, "confidence": 0.5,
                     "legend": {"0": "Low", "1": "High"}},
    },
    "usage": {"input_tokens": 1000, "output_tokens": 40},
}


def http_response(data=None, status=200, headers=None, content=None):
    """A streamed response stand-in: status and headers first, then a body.

    ``_request`` reads ``status_code`` and ``headers`` before the body, reads
    ``content`` (bytes) only for a 200 and ``json()`` only for a 429.
    """
    response = MagicMock()
    response.status_code = status
    response.headers = headers or {}
    if content is None:
        content = json.dumps(ANSWER if data is None else data).encode()
    response.content = content
    response.json.side_effect = lambda: json.loads(response.content)
    response.__enter__.return_value = response
    return response


def sent_headers(call):
    """The headers a request would carry, including the auth callable's."""
    request = SimpleNamespace(headers=dict(call.kwargs["headers"]))
    call.kwargs["auth"](request)
    return request.headers


@pytest.fixture
def transport(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "env-key")
    post = MagicMock(return_value=http_response())
    monkeypatch.setattr(implementation, "_http", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr(implementation, "Retrying", partial(Retrying, sleep=lambda _: None))
    return post


def test_contract_and_native_probabilities(transport):
    result = classify("jev", {"message": "Refund me", "amount": 15}, QUESTIONS,
                      config={"typesafe_api_key": "explicit-key"}, timeout=2.5)
    assert isinstance(result, ClassificationResponse)
    assert result.answers == ANSWER["answers"]
    assert result.model == "jev-1.13.0"
    assert (result.input_tokens, result.output_tokens) == (1000, 40)
    assert result.cost == pytest.approx(0.000042)
    assert result.duration_seconds >= 0
    transport.assert_called_once_with(
        "https://api.typesafe.ai/v1/systemone",
        json={"model": "jev-1.13.0", "state": {"message": "Refund me", "amount": 15}, "questions": QUESTIONS},
        headers={}, auth=transport.call_args.kwargs["auth"], timeout=2.5, allow_redirects=False,
        stream=True)
    assert sent_headers(transport.call_args) == {"Authorization": "Bearer explicit-key"}


@pytest.mark.parametrize("image_format", ["png", "jpg", "jpeg"])
def test_image_assets_use_preview_header_and_preserve_references(image_format, transport):
    assets = {"frame-id": {"type": "image", "format": image_format,
                           "data_base64": base64.b64encode(b"provider-validates-image-bytes").decode()}}
    state = {"frame": "frame-id"}
    questions = deepcopy(QUESTIONS)
    questions["urgent"]["instructions"] = "Does frame-id show an urgent problem?"
    questions["route"]["criteria"]["billing"] = {"example": "frame-id"}
    original = deepcopy((assets, state, questions))
    result = classify("jev-latest", state, questions, assets=assets, timeout=7)
    sent = transport.call_args.kwargs
    assert sent["json"] == {"model": "jev-latest", "state": state, "questions": questions, "assets": assets}
    assert sent_headers(transport.call_args) == {"Authorization": "Bearer env-key",
                                                 "TypeSafe-Danger-Zone-Images": "true"}
    assert sent["timeout"] == 7 and sent["allow_redirects"] is False and sent["stream"] is True
    assert result.answers == ANSWER["answers"] and result.input_tokens == 1000
    # TypeSafe bills image tokens at the text input rate and counts them in
    # usage.input_tokens (docs.typesafe.ai/images, "Image tokens").
    assert result.cost == pytest.approx(1000 * 0.042 / 1_000_000)
    assert (assets, state, questions) == original


@pytest.mark.parametrize("assets", [
    {}, [], "private-image", {"": {}}, {1: {}}, {"x": None},
    {"x": {"type": "image", "format": "webp", "data_base64": "eA=="}},
    {"x": {"type": "audio", "format": "png", "data_base64": "eA=="}},
    {"x": {"type": "image", "format": "png", "data_base64": "private-image!"}},
    {"x": {"type": "image", "format": "png", "data_base64": ""}},
    {"x": {"type": "image", "format": "png", "data_base64": b"eA=="}},
    {"x": {"type": "image", "format": "png", "data_base64": "\u2603"}},
    {"x": {"type": "image", "format": "png", "part": "private-image"}},
    {"x": {"type": "image", "format": "png", "data_base64": "eA==", "part": "private-image"}},
])
def test_invalid_assets_fail_before_transport_without_echoing_data(assets, transport):
    with pytest.raises(RouterError) as caught:
        classify("jev", "frame-id", QUESTIONS, assets=assets)
    assert caught.value.code == "INVALID_INPUT"
    assert "private-image" not in str(caught.value)
    assert caught.value.__context__ is None
    transport.assert_not_called()


def test_image_assets_survive_retry_and_provider_rejection(transport):
    assets = {"frame-id": {"type": "image", "format": "png", "data_base64": "eA=="}}
    transport.side_effect = [http_response({}, 529), http_response()]
    classify("jev", "frame-id", QUESTIONS, assets=assets)
    assert transport.call_count == 2
    for call in transport.call_args_list:
        assert call.kwargs["json"]["assets"] == assets
        assert call.kwargs["headers"]["TypeSafe-Danger-Zone-Images"] == "true"
    transport.reset_mock(side_effect=True)
    transport.return_value = http_response({"error": {"message": "private-image env-key"}}, 400)
    with pytest.raises(RouterError) as caught:
        classify("jev", "frame-id", QUESTIONS, assets=assets)
    assert transport.call_count == 1
    assert caught.value.details["status_code"] == 400
    assert "private-image" not in str(caught.value) and "env-key" not in str(caught.value)


@pytest.mark.parametrize("alias,expected", [
    ("jev", "jev-1.13.0"), ("jev-latest", "jev-latest"),
    ("jev-1.13.0", "jev-1.13.0"), ("jev-1.14.0", "jev-1.14.0"),
    ("jev-1.16.0", "jev-1.16.0"),
])
def test_aliases_and_chat_rejection(alias, expected):
    from skell_e_router import ask_ai
    model = resolve_classification_alias(alias)
    assert model.name == expected
    assert model.provider == "typesafe"
    assert model.input_cost_per_million == 0.042 and model.output_cost_per_million == 0.0
    assert model.max_input_tokens == 64000 and model.max_state_question_tokens == 32000
    assert alias not in MODEL_CONFIG
    with pytest.raises(RouterError, match="requires classify"):
        ask_ai(alias, "Hello")


@pytest.mark.parametrize("version", ["jev-1.14.0", "jev-1.16.0"])
def test_versioned_ids_leave_the_short_alias_pinned(version):
    pinned = resolve_classification_alias("jev")
    assert resolve_classification_alias("jev-1.13.0") is pinned
    newer = resolve_classification_alias(version)
    assert newer is not pinned and newer is not resolve_classification_alias("jev-latest")


@pytest.mark.parametrize("alias,box", [
    ("jev", False), ("jev-1.13.0", False), ("jev-1.14.0", True), ("jev-1.16.0", True),
    ("jev-latest", True),
])
def test_question_types_follow_the_provider_table(alias, box):
    types = resolve_classification_alias(alias).question_types
    assert {"choice", "score", "noul"} <= types
    assert ("box" in types) is box


@pytest.mark.parametrize("version", ["jev-1.14.0", "jev-1.16.0"])
def test_versioned_id_is_sent_to_the_provider_unchanged(transport, version):
    transport.return_value = http_response({**deepcopy(ANSWER), "model": version})
    result = classify(version, "Refund me", QUESTIONS)
    assert transport.call_args.kwargs["json"]["model"] == version
    assert result.model == version
    assert result.cost == pytest.approx(0.000042)


def test_versioned_id_is_named_in_provider_errors(transport):
    transport.return_value = http_response({}, status=400)
    with pytest.raises(RouterError) as caught:
        classify("jev-1.14.0", "text", QUESTIONS)
    assert caught.value.details["model"] == "jev-1.14.0"
    assert caught.value.details["status_code"] == 400
    assert transport.call_count == 1


@pytest.mark.parametrize("alias", ["jev-1.14", "jev-1.14.1", "jev-1.15.0", "jev-1.16", "jev-1.16.1", "JEV-1.14.0", " jev-1.14.0", "jev-preview"])
def test_unregistered_jev_ids_are_rejected_before_transport(alias, transport):
    with pytest.raises(RouterError) as caught:
        classify(alias, "text", QUESTIONS)
    assert caught.value.code == "INVALID_MODEL"
    transport.assert_not_called()


@pytest.mark.parametrize("alias", ["unknown", [], None])
def test_invalid_model(alias, transport):
    with pytest.raises(RouterError) as caught:
        classify(alias, "text", QUESTIONS)
    assert caught.value.code == "INVALID_MODEL"
    transport.assert_not_called()


@pytest.mark.parametrize("usage,expected", [(None, (None, None, None)), ({}, (None, None, None)),
    ({"input_tokens": 0}, (0, None, 0.0)), ({"output_tokens": 9}, (None, 9, None))])
def test_unknown_usage_is_not_zero(usage, expected, transport):
    data = deepcopy(ANSWER)
    data["usage"] = usage
    transport.return_value = http_response(data)
    result = classify("jev", "text", QUESTIONS)
    assert (result.input_tokens, result.output_tokens, result.cost) == expected


@pytest.mark.parametrize("usage,expected", [
    ({"input_tokens": 1000, "output_tokens": 40}, 0.000042 + 0.00002),
    ({"input_tokens": 1000}, None)])
def test_output_rate_is_billed_when_a_model_charges_for_it(usage, expected, transport, monkeypatch):
    monkeypatch.setattr(resolve_classification_alias("jev"), "output_cost_per_million", 0.5)
    data = deepcopy(ANSWER)
    data["usage"] = usage
    transport.return_value = http_response(data)
    result = classify("jev", "text", QUESTIONS)
    assert result.cost == (pytest.approx(expected) if expected is not None else None)


@pytest.mark.parametrize("timeout", [False, 0, -1, "3", float("nan"), float("inf")])
def test_bad_timeout(timeout, transport):
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, timeout=timeout)
    assert caught.value.code == "INVALID_PARAM"
    transport.assert_not_called()


@pytest.mark.parametrize("state,questions", [(None, QUESTIONS), (b"bytes", QUESTIONS),
    ({"x": float("nan")}, QUESTIONS), ("text", {}), ("text", {"q": {"type": "chat", "instructions": "Hi"}}),
    ("text", {"q": {"type": "score", "instructions": "Rate", "criteria": ["Only"]}}),
    ("text", {"q": {"type": "noul", "instructions": "Check", "reasoning_effort": "high"}}),
    ("text", {"q": {"type": "choice", "instructions": "Choose", "criteria": {"a": 5, "b": None}}}),
    ("text", {"q": {"type": "noul", "instructions": "Check", "criteria": {"maybe": "Perhaps"}}})])
def test_invalid_input(state, questions, transport):
    with pytest.raises(RouterError) as caught:
        classify("jev", state, questions)
    assert caught.value.code == "INVALID_INPUT"
    transport.assert_not_called()


def test_cyclic_state_is_safe(transport):
    state = {}
    state["secret"] = state
    with pytest.raises(RouterError, match="INVALID_INPUT"):
        classify("jev", state, QUESTIONS)
    transport.assert_not_called()


@pytest.mark.parametrize("count", [2, 10, 11])
def test_score_level_boundaries(count, transport):
    criteria = [f"Level {i}" for i in range(count)]
    questions = {"q": {"type": "score", "instructions": "Rate", "criteria": criteria}}
    if count > 10:
        with pytest.raises(RouterError, match="INVALID_INPUT"):
            classify("jev", "text", questions)
        transport.assert_not_called()
    else:
        data = {
            "model": "jev-1.13.0",
            "answers": {"q": {"type": "score", "score": 0, "confidence": 1,
                              "probabilities": {str(i): int(i == 0) for i in range(count)},
                              "legend": {str(i): value for i, value in enumerate(criteria)}}},
        }
        transport.return_value = http_response(data)
        assert classify("jev", "text", questions).answers["q"]["score"] == 0
        transport.assert_called_once()


def test_structured_descriptions_and_environment_key(transport):
    questions = deepcopy(QUESTIONS)
    questions["route"]["instructions"] = {"task": "Choose queue"}
    questions["route"]["criteria"]["billing"] = {"examples": ["Refund me"]}
    classify("jev", ["message"], questions)
    assert sent_headers(transport.call_args)["Authorization"] == "Bearer env-key"


def test_choice_maximum_options(transport):
    questions = {"q": {"type": "choice", "instructions": "Choose", "criteria": {str(i): None for i in range(256)}}}
    with pytest.raises(RouterError, match="INVALID_INPUT"):
        classify("jev", "text", questions)
    transport.assert_not_called()


def test_choice_255_options_is_valid(transport):
    criteria = {str(i): None for i in range(255)}
    questions = {"q": {"type": "choice", "instructions": "Choose", "criteria": criteria}}
    transport.return_value = http_response({"model": "jev-1.13.0", "answers": {"q": {
        "type": "choice", "choice": "0", "confidence": 1,
        "probabilities": {k: 1 if k == "0" else 0 for k in criteria}}}})
    assert classify("jev", "text", questions).answers["q"]["choice"] == "0"


@pytest.mark.parametrize("config", [{}, {"typesafe_api_key": ""}, {"typesafe_api_key": 1}])
def test_explicit_config_never_falls_back(config, transport):
    with pytest.raises(RouterError, match="MISSING_ENV"):
        classify("jev", "text", QUESTIONS, config=config)
    transport.assert_not_called()


@pytest.mark.parametrize("status,attempts", [(401, 1), (403, 1), (422, 1), (302, 1), (429, 3), (503, 3), (529, 3)])
def test_safe_http_errors_and_retry_cap(status, attempts, transport):
    transport.return_value = http_response({"error": {"message": "env-key private-state"}}, status)
    state = "private-state"
    with pytest.raises(RouterError) as caught:
        classify("jev", state, QUESTIONS)
    assert transport.call_count == attempts
    err = caught.value
    assert err.details["status_code"] == status
    assert err.__context__ is None and err.__cause__ is None
    trace = "".join(traceback.format_exception(err))
    assert "env-key" not in trace and "private-state" not in trace


@pytest.mark.parametrize("status,headers,body", [(429, {}, {"error": {"code": "insufficient_quota"}}),
    (529, {"Retry-After": "121"}, {}), (429, {"Retry-After": "121"}, {})])
def test_quota_and_excessive_backoff_are_not_retried(status, headers, body, transport):
    transport.return_value = http_response(body, status, headers)
    with pytest.raises(RouterError):
        classify("jev", "text", QUESTIONS)
    assert transport.call_count == 1


def test_missing_environment_key(monkeypatch, transport):
    monkeypatch.delenv("TYPESAFE_API_KEY")
    with pytest.raises(RouterError, match="MISSING_ENV"):
        classify("jev", "text", QUESTIONS)
    transport.assert_not_called()


@pytest.mark.parametrize("attempts", [1, 2, 7])
def test_public_attempt_control_and_safe_errors(attempts, transport):
    transport.return_value = http_response({"error": {"message": "env-key private-state"}}, 503)
    state = "private-state"
    with pytest.raises(RouterError) as caught:
        classify("jev", state, QUESTIONS, max_attempts=attempts)
    assert transport.call_count == attempts
    assert caught.value.__context__ is None
    trace = "".join(traceback.format_exception(caught.value))
    assert "env-key" not in trace and "private-state" not in trace


@pytest.mark.parametrize("attempts", [False, True, 0, -1, 1.5, "1", None])
def test_invalid_attempt_control_fails_before_transport(attempts, transport):
    with pytest.raises(RouterError, match="INVALID_PARAM"):
        classify("jev", "text", QUESTIONS, max_attempts=attempts)
    transport.assert_not_called()


def test_attempt_control_is_independent_across_concurrent_calls(transport):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Lock

    barrier, lock = Barrier(2), Lock()
    counts = {"single": 0, "default": 0}

    def fail(_url, *, json, **kwargs):
        label = json["state"]
        with lock:
            counts[label] += 1
            first = counts[label] == 1
        if first:
            barrier.wait(timeout=5)
        return http_response({}, 503)

    transport.side_effect = fail

    def run(label, kwargs):
        with pytest.raises(RouterError):
            classify("jev", label, QUESTIONS, **kwargs)

    with ThreadPoolExecutor(max_workers=2) as pool:
        single = pool.submit(run, "single", {"max_attempts": 1})
        default = pool.submit(run, "default", {})
        single.result(timeout=10)
        default.result(timeout=10)
    assert counts == {"single": 1, "default": 3}


@pytest.mark.parametrize("delay,expected", [("2", 2), ("0", 0), ("120", 120),
                                          ("121", None), ("nan", None), ("inf", None),
                                          ("env-key", None), ("-1", None)])
def test_single_attempt_exposes_only_safe_retry_metadata(delay, expected, transport):
    transport.return_value = http_response({}, 429, {"Retry-After": delay, "Secret": "env-key"})
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, max_attempts=1)
    assert transport.call_count == 1
    details = caught.value.details
    assert type(details["retryable"]) is bool
    assert details.get("retry_after_seconds") == expected
    if delay in ("121", "inf"):
        assert details["retryable"] is False
    assert "env-key" not in repr(details)


def test_non_dictionary_config(transport):
    with pytest.raises(RouterError, match="INVALID_PARAM"):
        classify("jev", "text", QUESTIONS, config=[])
    transport.assert_not_called()


def test_header_failure_is_sanitized_without_retry(transport):
    transport.side_effect = requests.exceptions.InvalidHeader("env-key\\r\\n")
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS)
    assert transport.call_count == 1
    assert "env-key" not in str(caught.value)
    assert caught.value.__context__ is None


def test_transient_then_success_honors_retry_after(transport, monkeypatch):
    sleep = MagicMock()
    monkeypatch.setattr(implementation, "Retrying", partial(Retrying, sleep=sleep))
    transport.side_effect = [http_response({}, 529, {"Retry-After": "2"}), http_response()]
    assert classify("jev", "text", QUESTIONS).answers == ANSWER["answers"]
    sleep.assert_called_once_with(2)


def test_connection_error_of_unknown_phase_is_safe_and_not_retried(transport):
    # The failure never reached a tracked connection, so the request may have
    # gone out: it is never sent again.
    transport.side_effect = requests.ConnectionError("env-key private-state")
    with pytest.raises(RouterError) as caught:
        classify("jev", "private-state", QUESTIONS)
    assert transport.call_count == 1
    assert caught.value.details["category"] == "connection"
    assert caught.value.details["retryable"] is False
    assert caught.value.details["request_sent"] is True
    assert "env-key" not in str(caught.value) and "private-state" not in str(caught.value)
    assert caught.value.__context__ is None


def test_connection_error_before_anything_was_sent_is_safe_and_retried(transport):
    def post(*args, **kwargs):
        implementation._exchange.sent = False  # a connection was still being opened
        raise requests.ConnectionError("env-key private-state")

    transport.side_effect = post
    with pytest.raises(RouterError) as caught:
        classify("jev", "private-state", QUESTIONS)
    assert transport.call_count == 3
    assert caught.value.details["category"] == "connection"
    assert caught.value.details["retryable"] is True
    assert "request_sent" not in caught.value.details
    assert "env-key" not in str(caught.value) and "private-state" not in str(caught.value)
    assert caught.value.__context__ is None


@pytest.mark.parametrize("path,value", [(('answers', 'route', 'choice'), 'unknown'),
    (('answers', 'route', 'choice'), 'tech'), (('answers', 'route', 'confidence'), float('nan')),
    (('answers', 'route', 'probabilities'), {'billing': 0.1, 'tech': 0.1}),
    (('answers', 'urgent', 'noul'), True), (('answers', 'urgent', 'type'), 'boolean'),
    (('answers', 'severity', 'score'), 5), (('answers', 'severity', 'legend'), {}),
    (('answers', 'severity', 'score'), 0.2), (('answers', 'severity', 'legend'), {'0': 5, '1': 'High'}),
    (('answers',), {}), (('model',), ''), (('usage', 'input_tokens'), -1), (('usage',), [])])
def test_malformed_success_fails_without_retry(path, value, transport):
    data = deepcopy(ANSWER)
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    transport.return_value = http_response(data)
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, max_attempts=3)
    assert caught.value.code == "PROVIDER_ERROR"
    assert caught.value.message == "Provider returned a malformed response."
    assert caught.value.details["category"] == "malformed_response"
    assert caught.value.details["retryable"] is False
    assert caught.value.__context__ is None
    assert transport.call_count == 1


@pytest.mark.parametrize("count", [10 ** 320, 1_000_000_001], ids=["321-digits", "over-the-ceiling"])
def test_out_of_range_token_count_on_a_malformed_success_is_not_reported(count, transport):
    # A count no request can have is unknown, not a number for a ledger.
    data = deepcopy(ANSWER)
    data["answers"] = {}
    data["usage"] = {"input_tokens": count, "output_tokens": 2}
    transport.return_value = http_response(data)
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, max_attempts=3)
    assert transport.call_count == 1
    assert caught.value.details["category"] == "malformed_response"
    assert caught.value.details["retryable"] is False
    assert "input_tokens" not in caught.value.details
    assert caught.value.details["output_tokens"] == 2


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens"])
@pytest.mark.parametrize("count", [10 ** 320, 1_000_000_001], ids=["321-digits", "over-the-ceiling"])
def test_out_of_range_token_count_on_a_usable_answer_is_a_malformed_response(count, field, transport):
    data = deepcopy(ANSWER)
    data["usage"][field] = count
    transport.return_value = http_response(data)
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, max_attempts=3)
    assert transport.call_count == 1
    assert caught.value.message == "Provider returned a malformed response."
    assert caught.value.details["category"] == "malformed_response"
    assert caught.value.details["retryable"] is False
    assert field not in caught.value.details
    other = "output_tokens" if field == "input_tokens" else "input_tokens"
    assert caught.value.details[other] == ANSWER["usage"][other]


def test_token_count_at_the_ceiling_is_accepted(transport):
    assert implementation._MAX_TOKEN_COUNT == 1_000_000_000
    data = deepcopy(ANSWER)
    data["usage"] = {"input_tokens": implementation._MAX_TOKEN_COUNT, "output_tokens": 0}
    transport.return_value = http_response(data)
    result = classify("jev", "text", QUESTIONS)
    assert result.input_tokens == 1_000_000_000
    assert result.cost is not None and math.isfinite(result.cost)


@pytest.mark.parametrize("headers", [{}, {"Retry-After": "1"}], ids=["bare", "retry-after"])
@pytest.mark.parametrize("status", [501, 505])
def test_permanent_5xx_is_sent_once_and_is_not_retryable(status, headers, transport):
    # 501 Not Implemented and 505 HTTP Version Not Supported do not pass
    # with time: one request, never marked safe to send again.
    transport.return_value = http_response({}, status, headers)
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, max_attempts=3)
    assert transport.call_count == 1
    assert caught.value.details["status_code"] == status
    assert caught.value.details["retryable"] is False
    assert "retry_after_seconds" not in caught.value.details
    assert "request_sent" not in caught.value.details


BOX_QUESTION = {"tip": {"type": "box", "instructions": "The tip of the pencil in `frame`."}}
BOX_ANSWER = {
    "model": "jev-1.14.0",
    "answers": {"tip": {"type": "box", "box": {"top": 0.64, "bottom": 0.68, "left": 0.55, "right": 0.58},
                        "confidence": 0.8}},
    "usage": {"input_tokens": 1881, "output_tokens": 0},
}


@pytest.mark.parametrize("confidence", [0.8, 0, 1, None])
def test_box_answer_is_returned_unchanged(confidence, transport):
    data = deepcopy(BOX_ANSWER)
    data["answers"]["tip"]["confidence"] = confidence
    transport.return_value = http_response(data)
    result = classify("jev-latest", {"frame": "asset-id"}, BOX_QUESTION)
    assert result.answers == data["answers"]
    assert result.model == "jev-1.14.0"
    body = transport.call_args.kwargs["json"]
    assert body["questions"] == BOX_QUESTION
    assert "criteria" not in body["questions"]["tip"]


@pytest.mark.parametrize("question", [
    {"type": "box", "instructions": "Find it", "criteria": {"a": "b"}},
    {"type": "box", "instructions": "Find it", "criteria": None},
    {"type": "box", "instructions": ""},
    {"type": "box"},
])
def test_invalid_box_question_fails_before_transport(question, transport):
    with pytest.raises(RouterError) as caught:
        classify("jev-latest", "text", {"tip": question})
    assert caught.value.code == "INVALID_INPUT"
    transport.assert_not_called()


@pytest.mark.parametrize("path,value", [
    (("box",), None), (("box",), [0.1, 0.2, 0.3, 0.4]),
    (("box",), {"top": 0.1, "bottom": 0.2, "left": 0.3}),
    (("box",), {"top": 0.1, "bottom": 0.2, "left": 0.3, "right": 0.4, "extra": 0.5}),
    (("box", "top"), "0.1"), (("box", "top"), True), (("box", "top"), float("nan")),
    (("box", "right"), 1.5), (("box", "left"), -0.1),
    (("box", "left"), 0.58), (("box", "left"), 0.6),
    (("box", "top"), 0.68), (("box", "top"), 0.9),
    (("confidence",), 1.5), (("confidence",), "high"), (("confidence",), float("inf")),
    (("confidence",), True), (("confidence",), "missing"),
    (("type",), "choice"),
])
def test_malformed_box_answer_fails_without_retry(path, value, transport):
    data = deepcopy(BOX_ANSWER)
    target = data["answers"]["tip"]
    for key in path[:-1]:
        target = target[key]
    if value == "missing":
        del target[path[-1]]
    else:
        target[path[-1]] = value
    transport.return_value = http_response(data)
    with pytest.raises(RouterError) as caught:
        classify("jev-latest", "text", BOX_QUESTION, max_attempts=3)
    assert caught.value.code == "PROVIDER_ERROR"
    assert caught.value.details["category"] == "malformed_response"
    assert caught.value.details["retryable"] is False
    assert caught.value.__context__ is None
    assert transport.call_count == 1


def test_box_question_mixes_with_other_types(transport):
    data = deepcopy(ANSWER)
    data["answers"]["tip"] = deepcopy(BOX_ANSWER["answers"]["tip"])
    transport.return_value = http_response(data)
    questions = {**QUESTIONS, **BOX_QUESTION}
    result = classify("jev", "text", questions)
    assert set(result.answers) == set(questions)
    assert result.answers["tip"]["box"]["right"] == 0.58


def test_invalid_json_body_is_sanitized(transport):
    transport.return_value = http_response(content=b"env-key private-state")
    with pytest.raises(RouterError) as caught:
        classify("jev", "text", QUESTIONS, max_attempts=3)
    assert "env-key" not in str(caught.value)
    assert caught.value.details["category"] == "malformed_response"
    assert caught.value.details["retryable"] is False
    assert "input_tokens" not in caught.value.details
    assert caught.value.__context__ is None
    assert transport.call_count == 1
