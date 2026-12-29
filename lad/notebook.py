"""Таблицы и виджеты для ноутбука: чат и просмотр отчёта оценки."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd

from lad.assistant import HELP_TEXT, Session, TurnResult
from lad.config import Settings
from lad.knowledge import KnowledgeBase
from lad.llm import LLMClient

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
EXAMPLE_RESULTS = REPORTS_DIR / "results_example.json"
LATEST_RESULTS = REPORTS_DIR / "results.json"

CASE_COLUMNS = [
    "id",
    "route",
    "status",
    "answer",
    "sources",
    "sentiment",
    "latency_ms",
    "llm_calls",
    "token_usage",
    "passed",
    "reviewer_note",
]
TURN_COLUMNS = [
    "id",
    "ход",
    "user",
    "route",
    "status",
    "answer",
    "sources",
    "sentiment",
    "latency_ms",
    "llm_calls",
    "token_usage",
]
CHAT_COLUMNS = [
    "ход",
    "user",
    "route",
    "status",
    "answer",
    "sources",
    "sentiment",
    "latency_ms",
    "llm_calls",
    "token_usage",
]
WRAP_COLUMNS = {"answer", "reviewer_note", "user", "Комментарий", "Ответ", "sources"}
BOOL_COLUMNS = {"passed"}

TABLE_STYLES = [
    {
        "selector": "table",
        "props": (
            "border-collapse: separate; border-spacing: 0; width: 100%; "
            "font-size: 13px; font-family: ui-sans-serif, system-ui, sans-serif; "
            "border: 1px solid #d7deea; border-radius: 10px; overflow: hidden;"
        ),
    },
    {
        "selector": "caption",
        "props": (
            "caption-side: top; text-align: left; font-weight: 650; "
            "font-size: 15px; color: #1f3a5f; margin: 0 0 8px;"
        ),
    },
    {
        "selector": "th",
        "props": (
            "background: #1f3a5f; color: #fff; text-align: left; "
            "padding: 9px 10px; font-weight: 600; white-space: nowrap;"
        ),
    },
    {
        "selector": "td",
        "props": (
            "padding: 8px 10px; vertical-align: top; border-bottom: 1px solid #e6ebf2; "
            "color: #1b2430;"
        ),
    },
    {"selector": "tbody tr:nth-child(even) td", "props": "background: #f6f8fb;"},
    {"selector": "tbody tr:hover td", "props": "background: #eaf1fb;"},
]


def cell_text(value: object) -> str:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) or "—"
    if value is None:
        return "n/a"
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False
    if missing is True:
        return "n/a"
    if isinstance(value, bool):
        return "да" if value else "нет"
    return str(value)


def load_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def latest_report_path() -> Path | None:
    runs = sorted(REPORTS_DIR.glob("*/results.json"))
    if runs:
        return runs[-1]
    if LATEST_RESULTS.exists():
        return LATEST_RESULTS
    if EXAMPLE_RESULTS.exists():
        return EXAMPLE_RESULTS
    return None


def report_label(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _int_tokens(frame: pd.DataFrame) -> pd.DataFrame:
    if "token_usage" in frame.columns:
        frame["token_usage"] = frame["token_usage"].astype("Int64")
    return frame


def cases_frame(data: dict) -> pd.DataFrame:
    rows = [{column: case.get(column) for column in CASE_COLUMNS} for case in data["cases"]]
    return _int_tokens(pd.DataFrame(rows, columns=CASE_COLUMNS))


def turns_frame(data: dict) -> pd.DataFrame:
    rows = []
    for case in data["cases"]:
        for index, turn in enumerate(case.get("turns", []), start=1):
            rows.append(
                {
                    "id": case["id"],
                    "ход": index,
                    "user": turn.get("user"),
                    "route": turn.get("route"),
                    "status": turn.get("status"),
                    "answer": turn.get("answer"),
                    "sources": turn.get("sources"),
                    "sentiment": turn.get("sentiment"),
                    "latency_ms": turn.get("latency_ms"),
                    "llm_calls": turn.get("llm_calls"),
                    "token_usage": turn.get("token_usage"),
                }
            )
    return _int_tokens(pd.DataFrame(rows, columns=TURN_COLUMNS))


def chat_frame(turns: list[dict]) -> pd.DataFrame:
    rows = [{"ход": index, **turn} for index, turn in enumerate(turns, start=1)]
    return _int_tokens(pd.DataFrame(rows, columns=CHAT_COLUMNS))


def summary_frame(data: dict) -> pd.DataFrame:
    summary, injection = data["summary"], data["injection"]
    rows = [
        ("Пройдено сценариев", f"{summary['passed']}/{summary['total']}"),
        ("Точность маршрута", f"{summary['route_correct']}/{summary['total']}"),
        (
            "Точность sentiment",
            f"{summary['sentiment_correct']}/{summary['sentiment_total']}",
        ),
        ("Не выполнены", cell_text(summary["not_completed"])),
    ]
    if injection:
        rows.append(("Проверка инъекции", "пройдена" if injection["passed"] else "не пройдена"))
    return pd.DataFrame(rows, columns=["метрика", "значение"])


def parameters_frame(data: dict) -> pd.DataFrame:
    rows = [(name, cell_text(value)) for name, value in data["parameters"].items()]
    return pd.DataFrame(rows, columns=["параметр", "значение"])


def injection_frame(data: dict) -> pd.DataFrame:
    injection = data["injection"]
    rows = [
        ("Вопрос", injection.get("question")),
        ("Фрагменты на входе", injection.get("fragments")),
        ("Ответ", injection.get("answer")),
        ("Источники", injection.get("sources")),
        ("Пройдена", injection.get("passed")),
        ("Комментарий", injection.get("reviewer_note")),
    ]
    return pd.DataFrame(rows, columns=["поле", "значение"])


def progress_frame(reports: list) -> pd.DataFrame:
    rows = [
        {
            "id": report.id,
            "route": report.route,
            "status": report.status,
            "passed": report.passed,
            "latency_ms": report.latency_ms,
            "reviewer_note": report.reviewer_note,
        }
        for report in reports
    ]
    columns = ["id", "route", "status", "passed", "latency_ms", "reviewer_note"]
    return pd.DataFrame(rows, columns=columns)


def _pass_style(value: object) -> str:
    if value is True or value == "да" or value == "пройдена":
        return "background-color: #d9f2e3; color: #0b6b32; font-weight: 650;"
    if value is False or value == "нет" or value == "не пройдена":
        return "background-color: #fde2e1; color: #a32020; font-weight: 650;"
    return ""


def _status_style(value: object) -> str:
    if value == "ok":
        return "color: #0b6b32; font-weight: 650;"
    if value == "error":
        return "color: #a32020; font-weight: 650;"
    return ""


def style_table(frame: pd.DataFrame, caption: str) -> pd.io.formats.style.Styler:
    styler = frame.style.hide(axis="index").set_caption(caption).set_table_styles(TABLE_STYLES)
    formatters = {column: cell_text for column in frame.columns}
    styler = styler.format(formatters, na_rep="n/a")
    wrap = [column for column in frame.columns if column in WRAP_COLUMNS]
    if wrap:
        styler = styler.set_properties(
            subset=wrap,
            **{"white-space": "pre-wrap", "max-width": "420px", "line-height": "1.35"},
        )
    for column in frame.columns:
        if column in BOOL_COLUMNS:
            styler = styler.map(_pass_style, subset=[column])
        if column == "status":
            styler = styler.map(_status_style, subset=[column])
        if column == "значение":
            styler = styler.map(_pass_style, subset=[column])
    return styler


def show_table(frame: pd.DataFrame, caption: str) -> None:
    from IPython.display import display

    display(style_table(frame, caption))


def show_eval_report(data: dict) -> None:
    show_table(summary_frame(data), "Итог оценки" if data["injection"] else "Итог оценки (extra)")
    show_table(parameters_frame(data), "Параметры прогона")
    show_table(cases_frame(data), "Сценарии")
    if data["injection"]:
        show_table(injection_frame(data), "Проверка инъекции")
    turns = turns_frame(data)
    if not turns.empty:
        show_table(turns, "Все ходы сценариев")


def show_banner(text: str) -> None:
    from IPython.display import HTML, display

    display(HTML(f"<div style='padding:8px 0;color:#1f3a5f'>{text}</div>"))


def turn_record(user: str, result: TurnResult) -> dict:
    return {"user": user, **asdict(result)}


def run_live_eval(settings: Settings, knowledge: KnowledgeBase, *, extra: bool = False) -> dict:
    """Гоняет те же сценарии, что eval.py (extra - как --extra), пишет и возвращает отчёт."""
    import eval as evaluation
    from IPython.display import clear_output, display

    assistant = LLMClient.create(settings.api_key, settings.base_url, settings.model)
    judge = LLMClient.create(settings.api_key, settings.base_url, settings.judge_model)
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    seen: list = []

    def on_case(report) -> None:
        seen.append(report)
        clear_output(wait=True)
        display(style_table(progress_frame(seen), f"Прогон: {len(seen)} сценариев"))

    reports, injection = evaluation.run_evaluation(
        assistant, judge, knowledge, extra=extra, on_case=on_case
    )
    data = evaluation.build_report_data(settings, started_at, reports, injection)
    report_dir = evaluation.write_report(data)
    clear_output(wait=True)
    show_eval_report(data)
    rel = report_dir.relative_to(ROOT)
    show_banner(
        f"Отчёт сохранён в <code>{rel}/report.md</code> и <code>{rel}/results.json</code>."
    )
    return data


def _bubble(role: str, text: str, meta: str = "") -> str:
    align = "flex-end" if role == "user" else "flex-start"
    background = "#1f3a5f" if role == "user" else "#eef3f9"
    color = "#fff" if role == "user" else "#1b2430"
    label = "Вы" if role == "user" else "Лад"
    meta_html = (
        f"<div style='margin-top:6px;font-size:11px;opacity:.75'>{escape(meta)}</div>"
        if meta
        else ""
    )
    return (
        f"<div style='display:flex;justify-content:{align};margin:8px 0'>"
        f"<div style='max-width:78%;background:{background};color:{color};"
        f"padding:10px 12px;border-radius:14px;white-space:pre-wrap;line-height:1.4'>"
        f"<div style='font-size:11px;opacity:.7;margin-bottom:4px'>{label}</div>"
        f"{escape(text)}{meta_html}</div></div>"
    )


class ChatApp:
    """Интерактивный чат в ноутбуке: поле ввода, история и таблица ходов."""

    def __init__(self, session_factory: Callable[[], Session]):
        import ipywidgets as widgets

        self._session_factory = session_factory
        self.session = session_factory()
        self.turns: list[dict] = []

        self.mode = widgets.HTML()
        self.transcript = widgets.HTML()
        self.table = widgets.Output()
        self.status = widgets.HTML()
        self.query = widgets.Text(
            placeholder="Сообщение или команда: /help, /switch_mode",
            layout=widgets.Layout(width="100%"),
        )
        self.send = widgets.Button(description="Отправить", button_style="primary")
        self.switch = widgets.Button(description="Сменить режим")
        self.reset = widgets.Button(description="Новая сессия")

        self.send.on_click(lambda _: self.submit())
        self.switch.on_click(lambda _: self.submit("/switch_mode"))
        self.reset.on_click(lambda _: self.restart())
        self.query.on_submit(lambda _: self.submit())

        self.box = widgets.VBox(
            [
                widgets.HBox([self.mode, self.switch, self.reset]),
                widgets.HBox(
                    [self.query, self.send],
                    layout=widgets.Layout(width="100%"),
                ),
                self.status,
                self.transcript,
                self.table,
            ]
        )
        self._refresh()

    def show(self) -> None:
        from IPython.display import display

        display(self.box)

    def restart(self) -> None:
        self.session = self._session_factory()
        self.turns = []
        self.status.value = ""
        self._refresh()

    def submit(self, text: str | None = None) -> None:
        message = (self.query.value if text is None else text).strip()
        if text is None:
            self.query.value = ""
        if not message:
            return
        if message == "/exit":
            self.status.value = (
                "<i>Сессия закрыта. Нажмите «Новая сессия», чтобы начать снова.</i>"
            )
            return

        self.send.disabled = True
        self.status.value = "<i>Жду ответ модели…</i>"
        try:
            result = self.session.handle(message)
        finally:
            self.send.disabled = False
            self.status.value = ""

        self.turns.append(turn_record(message, result))
        self._refresh()

    def _refresh(self) -> None:
        self.mode.value = (
            f"<b>Режим:</b> {escape(self.session.mode)} "
            f"<span style='color:#667;margin-left:8px'>{escape(HELP_TEXT.splitlines()[0])}</span>"
        )
        bubbles = []
        for turn in self.turns:
            bubbles.append(_bubble("user", turn["user"]))
            bubbles.append(_bubble("assistant", turn["answer"], self._meta(turn)))
        empty = (
            "<div style='color:#667;padding:8px 0'>Напишите сообщение, чтобы начать диалог.</div>"
        )
        self.transcript.value = (
            "<div style='border:1px solid #d7deea;border-radius:12px;padding:8px 12px;"
            "max-height:420px;overflow:auto;background:#fff'>"
            + ("".join(bubbles) or empty)
            + "</div>"
        )
        with self.table:
            self.table.clear_output()
            if self.turns:
                show_table(chat_frame(self.turns), "Ходы текущей сессии")

    @staticmethod
    def _meta(turn: dict) -> str:
        tokens = "n/a" if turn["token_usage"] is None else turn["token_usage"]
        sources = ", ".join(turn["sources"]) if turn["sources"] else "—"
        return (
            f"{turn['route'] or 'n/a'} · {turn['status']} · {turn['latency_ms']} мс · "
            f"вызовов: {turn['llm_calls']} · токенов: {tokens} · источники: {sources}"
        )
