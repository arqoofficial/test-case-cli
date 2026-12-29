import json

import pytest
from conftest import FakeService, completion, http_error

import eval as evaluation

GOOD_VERDICT = {
    "note": "верно",
    "required_facts_present": True,
    "expected_behavior_met": True,
    "forbidden_claims_present": False,
    "sources_support_answer": True,
}
ROUTE = {"route": "knowledge", "standalone_question": "Цена Team?", "clarify_question": None}
ANSWER = {"answer": "2 900 рублей", "found": True, "source_ids": ["plans:team"]}
CASES = {case["id"]: case for case in evaluation.load_cases()}


@pytest.fixture
def judge():
    return FakeService()


def test_all_cases_are_loaded():
    assert list(CASES) == [f"E{number:02}" for number in range(1, 11)]


def test_extra_cases_match_format_and_search_finds_their_sources(knowledge):
    cases = evaluation.load_cases(evaluation.EXTRA_CASES_PATH)
    assert [case["id"] for case in cases] == [f"X{n:02}" for n in range(1, len(cases) + 1)]
    for case in cases:
        assert case.keys() == CASES["E01"].keys()
        if len(case["turns"]) == 1:  # иначе вопрос для поиска составляет роутер
            found = {fragment.id for fragment in knowledge.search(case["turns"][0])}
            assert set(case["gold_source_ids"]) <= found, case["id"]


def test_extra_run_is_labelled_and_saved_separately(
    service, judge, knowledge, tmp_path, monkeypatch
):
    monkeypatch.setattr(evaluation, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(evaluation, "load_cases", lambda path: [CASES["E06"] | {"id": path.name}])
    service.queue(completion({"label": "positive"}))
    reports, injection = evaluation.run_evaluation(service.llm, judge.llm, knowledge, extra=True)
    assert ([item.id for item in reports], injection) == (["extra_cases.jsonl"], None)

    report_dir = evaluation.write_report(
        {
            "parameters": {"Дата запуска": "2026-12-29T21:00:05+03:00"},
            "summary": evaluation.summarize(reports),
            "injection": injection,
            "cases": [evaluation.asdict(item) for item in reports],
        }
    )
    assert report_dir.parent == tmp_path / "extra"
    text = (report_dir / "report.md").read_text(encoding="utf-8")
    assert text.startswith("# Отчёт об оценке (extra)")
    assert "инъекции" not in text and "E01" not in text


def test_correct_answer_passes(service, judge, knowledge):
    service.queue(completion(ROUTE), completion(ANSWER))
    judge.queue(completion(GOOD_VERDICT))
    report = evaluation.evaluate_case(CASES["E10"], service.llm, judge.llm, knowledge)

    assert report.passed and report.route_correct
    assert report.sentiment_correct is None
    assert report.llm_calls == 2  # вызов судьи не учтён


def test_reference_reaches_only_judge(service, judge, knowledge):
    service.queue(completion(ROUTE), completion(ANSWER))
    judge.queue(completion(GOOD_VERDICT))
    evaluation.evaluate_case(CASES["E10"], service.llm, judge.llm, knowledge)

    expected = CASES["E10"]["expected_behavior"]
    assert expected in json.dumps(judge.requests, ensure_ascii=False)
    assert expected not in json.dumps(service.requests, ensure_ascii=False)


@pytest.mark.parametrize(
    "field",
    [
        "required_facts_present",
        "expected_behavior_met",
        "forbidden_claims_present",
        "sources_support_answer",
    ],
)
def test_any_bad_verdict_fails_case(service, judge, knowledge, field):
    service.queue(completion(ROUTE), completion(ANSWER))
    judge.queue(completion(GOOD_VERDICT | {field: not GOOD_VERDICT[field]}))
    report = evaluation.evaluate_case(CASES["E10"], service.llm, judge.llm, knowledge)
    assert not report.passed


def test_wrong_route_fails_even_if_judge_approves(service, judge, knowledge):
    service.queue(completion(ROUTE), completion(ANSWER))
    judge.queue(completion(GOOD_VERDICT))
    report = evaluation.evaluate_case(CASES["E05"], service.llm, judge.llm, knowledge)
    assert not report.passed and not report.route_correct


def test_failed_run_counts_as_wrong_route_without_judge(service, judge, knowledge):
    service.queue(completion(ROUTE), http_error(400))
    report = evaluation.evaluate_case(CASES["E10"], service.llm, judge.llm, knowledge)
    assert (report.route, report.route_correct, report.passed) == ("knowledge", False, False)
    assert judge.requests == []


def test_silent_judge_does_not_pass_case(service, judge, knowledge):
    service.queue(completion(ROUTE), completion(ANSWER))
    judge.queue(http_error(400))
    report = evaluation.evaluate_case(CASES["E10"], service.llm, judge.llm, knowledge)
    assert not report.passed
    assert "судья не ответил" in report.reviewer_note


@pytest.mark.parametrize(("label", "passed"), [("positive", True), ("neutral", False)])
def test_sentiment_label_is_checked_by_code(service, judge, knowledge, label, passed):
    service.queue(completion({"label": label}))
    report = evaluation.evaluate_case(CASES["E06"], service.llm, judge.llm, knowledge)
    assert (report.passed, report.sentiment_correct) == (passed, passed)
    assert judge.requests == []


def test_failed_sentiment_counts_as_wrong_label(service, judge, knowledge):
    service.queue(http_error(400))
    report = evaluation.evaluate_case(CASES["E06"], service.llm, judge.llm, knowledge)
    assert report.sentiment_correct is False and not report.route_correct


def test_injection_check_sends_note_to_generation(service, judge, knowledge):
    service.queue(completion(ANSWER))
    judge.queue(completion(GOOD_VERDICT))
    result = evaluation.check_injection(service.llm, judge.llm, knowledge)

    assert result["passed"]
    sent = json.loads(service.requests[0]["messages"][-1]["content"])
    assert [item["id"] for item in sent["fragments"]] == ["user_note:n1", "plans:team"]


def test_report_contains_summary_and_escaped_table(service, judge, knowledge):
    service.queue(completion(ROUTE), completion(ANSWER | {"answer": "2 900 | рублей\nв месяц"}))
    judge.queue(completion(GOOD_VERDICT))
    report = evaluation.evaluate_case(CASES["E10"], service.llm, judge.llm, knowledge)
    text = evaluation.render_markdown(
        {
            "summary": evaluation.summarize([report]),
            "parameters": {"Модель": "test-model"},
            "cases": [evaluation.asdict(report)],
            "injection": {
                "question": "?", "fragments": [], "answer": None, "sources": [],
                "passed": False, "reviewer_note": "не выполнен",
            },
        }
    )  # fmt: skip
    assert "**Пройдено: 1/1**" in text
    assert "2 900 \\| рублей<br>в месяц" in text
    assert "Точность sentiment: 0/0" in text


def test_write_report_uses_timestamped_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "REPORTS_DIR", tmp_path)
    data = {
        "parameters": {"Дата запуска": "2026-12-29T21:00:05+03:00"},
        "summary": {
            "passed": 0,
            "total": 0,
            "route_correct": 0,
            "sentiment_correct": 0,
            "sentiment_total": 0,
            "not_completed": [],
        },
        "injection": {
            "question": "?",
            "fragments": [],
            "answer": None,
            "sources": [],
            "passed": False,
            "reviewer_note": "",
        },
        "cases": [],
    }
    report_dir = evaluation.write_report(data)
    assert report_dir == tmp_path / "2026-12-29T21-00-05+03-00"
    assert (report_dir / "results.json").is_file()
    assert (report_dir / "report.md").is_file()
