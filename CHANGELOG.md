# Changelog

## [v0.3.1](https://github.com/arqoofficial/test-case-cli/compare/v0.3.0...v0.3.1) - 2026-12-30

### Добавлено

- Black и Ruff: форматирование и линтер с длиной строки 120, команды в README.

## [v0.3.0](https://github.com/arqoofficial/test-case-cli/compare/v0.2.0...v0.3.0) - 2026-12-30

### Добавлено

- 18 дополнительных сценариев оценки (`extra_cases.jsonl`) и флаг `uv run eval.py --extra`
с отдельным отчётом в `reports/extra/<время>/`.
- Запуск дополнительных сценариев из Jupyter-ноутбука.
- Описание механики поиска: [docs/search.md](docs/search.md).
- В README: повторяемость прогонов, сбои в дополнительных сценариях, ограничения поиска.

### Изменено

- Отчёты оценки сохраняются в `reports/<время>/`, а не перезаписывают `reports/report.md`
и `reports/results.json`.
- В `.env.example` заданы модели по умолчанию: `gpt-oss-20b` для ответов
и `deepseek-v4-flash-0731` для судьи.

### Исправлено

- Поиск терял тариф Business на вопросе «Какие есть тарифы?»: `top_k` увеличен с 3 до 5.

## [v0.2.0](https://github.com/arqoofficial/test-case-cli/compare/v0.1.0...v0.2.0) - 2026-12-29

### Добавлено

- Jupyter-ноутбук с интерактивным чатом, живым прогоном оценки и таблицами результатов
(`uv sync --extra notebook`).
- Примеры работы в CLI и Jupyter со скриншотами в README.

## [v0.1.0](https://github.com/arqoofficial/test-case-cli/releases/tag/v0.1.0) - 2026-12-29

Первая версия.

### Добавлено

- Чат в терминале с режимами `auto` и `sentiment`, команды `/switch_mode`, `/help`, `/exit`.
- Маршрутизация вопросов: `chat`, `knowledge`, `clarify`.
- Поиск по базе знаний и ответы с проверкой источников.
- Structured output с проверкой Pydantic-схемами, повторы при сбоях и невалидных ответах модели.
- Оценка `eval.py`: 10 сценариев, LLM-судья, проверка инъекции и отчёт.
- Тесты без сети и ключа, README со схемой работы.
