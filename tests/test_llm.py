import httpx2
import pytest
from conftest import completion, http_error

from lad.llm import CallStats, LLMError
from lad.schemas import RouteDecision, SentimentResult

GOOD = {"label": "mixed"}
MESSAGES = [{"role": "user", "content": "текст"}]


def test_success_sends_strict_schema_and_counts_tokens(service):
    service.queue(completion(GOOD))
    stats = CallStats()

    assert service.llm.parse(MESSAGES, SentimentResult, stats).label == "mixed"
    assert (stats.llm_calls, stats.token_usage) == (1, 15)
    response_format = service.requests[0]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True


def test_missing_usage_is_reported_as_unknown(service):
    service.queue(completion(GOOD, usage=False))
    stats = CallStats()
    service.llm.parse(MESSAGES, SentimentResult, stats)
    assert stats.token_usage is None


@pytest.mark.parametrize(
    ("failure", "sleeps"),
    [
        (http_error(429), [1.0]),
        (http_error(503), [1.0]),
        (httpx2.ReadTimeout("timeout"), [1.0]),
        (httpx2.ConnectError("refused"), [1.0]),
        (completion("**Просто текст**"), []),
        (completion({"label": "angry"}), []),
        (completion(""), []),
    ],
    ids=["429", "503", "timeout", "connect", "not-json", "bad-label", "empty"],
)
def test_temporary_failure_is_retried_and_counted(service, failure, sleeps):
    service.queue(failure, completion(GOOD))
    stats = CallStats()

    assert service.llm.parse(MESSAGES, SentimentResult, stats).label == "mixed"
    assert stats.llm_calls == len(service.requests) == 2
    assert service.sleeps == sleeps


@pytest.mark.parametrize(
    ("make_failure", "message"),
    [
        (lambda: http_error(503), "недоступен после 3 попыток"),
        (lambda: httpx2.ReadTimeout("timeout"), "нет ответа"),
        (lambda: completion("не json"), "не соответствует схеме"),
        (lambda: completion(""), "пустой ответ"),
    ],
    ids=["503", "timeout", "not-json", "empty"],
)
def test_retries_are_limited(service, make_failure, message):
    service.queue(*(make_failure() for _ in range(3)))
    stats = CallStats()

    with pytest.raises(LLMError, match=message):
        service.llm.parse(MESSAGES, SentimentResult, stats)
    assert stats.llm_calls == len(service.requests) == 3


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (http_error(400), "json_schema"),
        (http_error(401), "OPENAI_API_KEY"),
        (http_error(404), "LLM_MODEL"),
        (completion("{", finish_reason="length"), "обрезан"),
        (completion("", finish_reason="content_filter"), "фильтр"),
        (completion(None, refusal="не могу"), "отказалась"),
        (
            httpx2.Response(200, text="<html>", headers={"content-type": "text/html"}),
            "OPENAI_BASE_URL",
        ),
    ],
    ids=["400", "401", "404", "length", "filter", "refusal", "html"],
)
def test_permanent_failure_is_not_retried(service, failure, message):
    service.queue(failure)
    stats = CallStats()

    with pytest.raises(LLMError, match=message):
        service.llm.parse(MESSAGES, SentimentResult, stats)
    assert stats.llm_calls == 1


def test_rejected_key_is_not_shown(service):
    service.queue(http_error(401, "Incorrect API key: sk-secret"))
    with pytest.raises(LLMError) as error:
        service.llm.parse(MESSAGES, SentimentResult, CallStats())
    assert "sk-secret" not in str(error.value)


@pytest.mark.parametrize("route", ["clarify", "knowledge"])
def test_route_without_required_question_is_retried(service, route):
    empty = {"route": route, "standalone_question": "", "clarify_question": None}
    full = {"route": route, "standalone_question": "Вопрос?", "clarify_question": "Какой тариф?"}
    service.queue(completion(empty), completion(full))

    decision = service.llm.parse(MESSAGES, RouteDecision, CallStats())
    assert decision.standalone_question == "Вопрос?"
    assert len(service.requests) == 2
