import json

from lad.notebook import (
    CASE_COLUMNS,
    EXAMPLE_RESULTS,
    cases_frame,
    cell_text,
    chat_frame,
    injection_frame,
    latest_report_path,
    load_report,
    show_eval_report,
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
    data["cases"][4]["token_usage"] = None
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
    data["cases"][0]["token_usage"] = 650
    data["cases"][4]["token_usage"] = None  # из-за пропуска pandas мог бы показать 650.0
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


def test_extra_report_is_shown_without_injection(monkeypatch):
    captions = []
    monkeypatch.setattr("lad.notebook.show_table", lambda _, caption: captions.append(caption))
    show_eval_report(load_report(EXAMPLE_RESULTS) | {"injection": None})
    assert captions[0] == "Итог оценки (extra)"
    assert "Проверка инъекции" not in captions


def test_latest_report_path_picks_newest_run(tmp_path, monkeypatch):
    older = tmp_path / "2026-12-29T20-00-00+03-00"
    newer = tmp_path / "2026-12-29T21-00-05+03-00"
    older.mkdir()
    newer.mkdir()
    (older / "results.json").write_text("{}", encoding="utf-8")
    (newer / "results.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("lad.notebook.REPORTS_DIR", tmp_path)
    monkeypatch.setattr("lad.notebook.LATEST_RESULTS", tmp_path / "results.json")
    monkeypatch.setattr("lad.notebook.EXAMPLE_RESULTS", tmp_path / "results_example.json")
    assert latest_report_path() == newer / "results.json"
