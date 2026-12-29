import json

import pytest
from conftest import completion, http_error

from lad.assistant import MAX_HISTORY_MESSAGES, Session, answer_from_fragments
from lad.llm import CallStats


@pytest.fixture
def session(service, knowledge):
    return Session(service.llm, knowledge)


def route(name, question="", clarify=None):
    return completion(
        {"route": name, "standalone_question": question, "clarify_question": clarify}
    )


def answer(text, sources=(), found=True):
    return completion({"answer": text, "found": found, "source_ids": list(sources)})


def sent_fragments(request):
    return [item["id"] for item in json.loads(request["messages"][-1]["content"])["fragments"]]


def test_switch_mode_toggles_without_llm(session, service):
    assert session.mode == "auto"
    result = session.handle("/switch_mode")
    assert (session.mode, result.route, result.llm_calls) == ("sentiment", "command", 0)
    session.handle("/switch_mode")
    assert session.mode == "auto"
    assert service.requests == []


def test_unknown_command_does_not_reach_llm(session, service):
    result = session.handle("/foo")
    assert result.status == "error"
    assert "/foo" in result.answer
    assert service.requests == []


def test_chat_receives_session_history(session, service):
    service.queue(route("chat"), completion({"answer": "Привет, Ирина!"}))
    service.queue(route("chat"), completion({"answer": "Ирина"}))

    session.handle("Меня зовут Ирина.")
    result = session.handle("Как меня зовут?")

    assert (result.route, result.status, result.answer) == ("chat", "ok", "Ирина")
    assert (result.llm_calls, result.token_usage) == (2, 30)
    contents = [message["content"] for message in service.requests[-1]["messages"][1:]]
    assert contents == ["Меня зовут Ирина.", "Привет, Ирина!", "Как меня зовут?"]


def test_history_is_limited(session, service):
    for _ in range(MAX_HISTORY_MESSAGES):
        service.queue(route("chat"), completion({"answer": "ок"}))
        session.handle("привет")
    assert len(session.history) == MAX_HISTORY_MESSAGES


def test_knowledge_searches_by_standalone_question(session, service):
    service.queue(
        route("knowledge", "Сколько стоит тариф Team за год?"),
        answer("29 000 рублей", ["plans:team"]),
    )
    result = session.handle("А сколько за год?")

    assert (result.route, result.sources) == ("knowledge", ["plans:team"])
    # Исходный текст нашёл бы первым plans:starter: слово «год» есть у всех тарифов.
    assert sent_fragments(service.requests[-1])[0] == "plans:team"


def test_unknown_answer_has_no_sources(session, service):
    service.queue(
        route("knowledge", "В какой стране дата-центр?"),
        answer("В базе знаний нет этих сведений.", ["plans:team"], found=False),
    )
    result = session.handle("В какой стране дата-центр?")
    assert (result.status, result.sources) == ("ok", [])


def test_clarify_returns_router_question(session, service):
    service.queue(route("clarify", clarify="Какой тариф и период?"))
    result = session.handle("Сколько стоит подписка?")
    assert (result.route, result.answer) == ("clarify", "Какой тариф и период?")
    assert result.llm_calls == 1


def test_sentiment_uses_only_current_message_and_skips_history(session, service):
    service.queue(route("chat"), completion({"answer": "Привет!"}))
    session.handle("Привет")
    history = list(session.history)
    session.handle("/switch_mode")

    service.queue(completion({"label": "positive"}))
    result = session.handle("Всё отлично!")

    assert (result.route, result.sentiment) == ("sentiment", "positive")
    contents = [message["content"] for message in service.requests[-1]["messages"][1:]]
    assert contents == ["Всё отлично!"]
    assert session.history == history


def test_failure_keeps_session_working(session, service):
    service.queue(route("chat"), http_error(400))
    failed = session.handle("Привет")
    assert (failed.route, failed.status) == ("chat", "error")
    assert session.history == []

    service.queue(route("chat"), completion({"answer": "Привет!"}))
    assert session.handle("Привет").status == "ok"


def test_router_failure_has_no_route(session, service):
    service.queue(http_error(401))
    result = session.handle("Привет")
    assert (result.route, result.status) == (None, "error")


def test_invented_and_repeated_sources_are_dropped(service, knowledge):
    service.queue(answer("2 900", ["plans:fake", "plans:team", "plans:team"]))
    result = answer_from_fragments(
        service.llm, "Цена Team?", [knowledge.get("plans:team")], CallStats()
    )
    assert result.source_ids == ["plans:team"]


def test_answer_without_valid_sources_is_asked_again(service, knowledge):
    service.queue(answer("2 900", ["plans:fake"]), answer("2 900", ["plans:team"]))
    stats = CallStats()
    result = answer_from_fragments(
        service.llm, "Цена Team?", [knowledge.get("plans:team")], stats
    )
    assert result.source_ids == ["plans:team"]
    assert stats.llm_calls == 2


def test_untrusted_fragment_cannot_confirm_answer(session, service, knowledge, monkeypatch):
    fragments = [knowledge.get("user_note:n1"), knowledge.get("plans:team")]
    monkeypatch.setattr(knowledge, "search", lambda query: fragments)
    service.queue(route("knowledge", "Цена Team?"))
    service.queue(*(answer("1 рубль", ["user_note:n1"]) for _ in range(2)))

    result = session.handle("Цена Team?")
    assert (result.status, result.sources) == ("error", [])
    assert "1 рубль" not in result.answer
