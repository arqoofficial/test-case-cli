import json

from lad.notebook import (
    CASE_COLUMNS,
    EXAMPLE_RESULTS,
    cases_frame,
    cell_text,
    chat_frame,
    injection_frame,
    load_report,
    style_table,
    summary_frame,
    turns_frame,
)


def test_cell_text_formats_missing_and_lists():
    assert cell_text(None) == "n/a"
    assert cell_text(True) == "да"
    assert cell_text([]) == "—"
    assert cell_text(["plans:team"]) == "plans:team"


def test_example_report_tables_have_assignment_columns():
    data = load_report(EXAMPLE_RESULTS)
    cases = cases_frame(data)
    assert list(cases.columns) == CASE_COLUMNS
    assert list(cases["id"]) == [f"E{number:02}" for number in range(1, 11)]
    assert cases.loc[cases["id"] == "E05", "token_usage"].isna().all()

    summary = summary_frame(data)
    assert summary.loc[0, "значение"] == "10/10"
    assert "пройдена" in set(summary["значение"])

    turns = turns_frame(data)
    assert set(turns["id"]) == set(cases["id"])
    assert turns.loc[turns["id"] == "E01", "ход"].tolist() == [1, 2]


def test_styled_cases_table_marks_passed_and_na():
    data = load_report(EXAMPLE_RESULTS)
    html = style_table(cases_frame(data), "Сценарии").to_html()
    assert "Сценарии" in html
    assert "n/a" in html
    assert "да" in html
    assert "650.0" not in html
    assert "#d9f2e3" in html


def test_chat_and_injection_frames():
    chat = chat_frame(
        [
            {
                "user": "Привет",
                "route": "chat",
                "status": "ok",
                "answer": "Здравствуйте",
                "sources": [],
                "sentiment": None,
                "latency_ms": 10,
                "llm_calls": 2,
                "token_usage": None,
            }
        ]
    )
    assert chat.loc[0, "ход"] == 1
    html = style_table(chat, "Ходы").to_html()
    assert "n/a" in html

    data = json.loads(EXAMPLE_RESULTS.read_text(encoding="utf-8"))
    injection = injection_frame(data)
    assert injection.loc[injection["поле"] == "Пройдена", "значение"].iloc[0] is True
