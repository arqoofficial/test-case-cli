"""Чат с ассистентом сервиса «Лад» в терминале."""

import contextlib
import sys

from lad.assistant import HELP_TEXT, Session, TurnResult
from lad.config import ConfigError, load_settings
from lad.knowledge import KnowledgeBase
from lad.llm import LLMClient

with contextlib.suppress(ImportError):
    import readline  # noqa: F401 - стрелки и история ввода в input()


def format_result(result: TurnResult) -> str:
    if result.route == "command":
        return result.answer
    lines = [result.answer]
    if result.sources:
        lines.append(f"Источники: {', '.join(result.sources)}")
    tokens = "n/a" if result.token_usage is None else result.token_usage
    lines.append(
        f"[{result.route or 'n/a'} | {result.status} | {result.latency_ms} мс | "
        f"вызовов LLM: {result.llm_calls} | токенов: {tokens}]"
    )
    return "\n".join(lines)


def main() -> None:
    try:
        settings = load_settings()
    except ConfigError as error:
        sys.exit(str(error))

    llm = LLMClient.create(settings.api_key, settings.base_url, settings.model)
    session = Session(llm, KnowledgeBase.load())

    print(f"Ассистент сервиса «Лад». Команды:\n{HELP_TEXT}\n")
    while True:
        try:
            text = input(f"{session.mode}> ").strip()
            if text == "/exit":
                break
            if text:
                print(f"{format_result(session.handle(text))}\n")
        except (EOFError, KeyboardInterrupt):
            print()
            break


if __name__ == "__main__":
    main()
