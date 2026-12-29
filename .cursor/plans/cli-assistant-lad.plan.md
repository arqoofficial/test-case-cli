---
name: CLI-ассистент Лад
overview: "CLI-ассистент по сервису «Лад» на модуле openai: маршрутизация, поиск по словам, анализ настроения и прогон 10 сценариев с LLM-судьёй. Без langchain, эмбеддингов и веб-интерфейса."
todos:
  - id: setup
    content: Настроить uv-зависимости (openai, pydantic, python-dotenv, pytest), uv.lock, .env.example и .gitignore
    status: completed
  - id: knowledge
    content: Реализовать загрузку базы знаний, фильтрацию по метаданным и поиск по словам
    status: completed
  - id: llm
    content: Реализовать LLM-обёртку со structured output, повторами и учётом вызовов и токенов
    status: completed
  - id: assistant
    content: Реализовать сессию, маршруты, sentiment и CLI с командами
    status: completed
  - id: tests
    content: Написать тесты без сети и добиться их прохождения
    status: completed
  - id: eval
    content: Реализовать eval.py с LLM-судьёй, проверкой инъекции и отчётом
    status: completed
  - id: run-report
    content: Выполнить живой прогон, вручную проверить вердикты и описать результаты в README
    status: completed
isProject: false
---

# CLI-ассистент по сервису «Лад»

## Принятые решения

- **LLM:** любой OpenAI-совместимый `base_url`, вызов через `client.chat.completions.parse(response_format=PydanticModel)`. Если сервис не поддерживает `json_schema`, CLI показывает понятную ошибку. Запасного разбора JSON из текста не делаем.
- **`/switch_mode`:** переключатель `auto` <-> `sentiment`. В `auto` модель выбирает `chat`, `knowledge` или `clarify`.
- **Запуск:** `uv run main.py` для чата, `uv run eval.py` для оценки.
- **`candidate_data/`** только читаем.

## Поток обработки

```mermaid
flowchart TD
    userInput[Ввод] --> cmd{Команда?}
    cmd -->|да| command[Обработка команды]
    cmd -->|нет| mode{Режим}
    mode -->|sentiment| sentimentCall["LLM: метка"]
    mode -->|auto| router["LLM: маршрут и самостоятельный вопрос"]
    router -->|chat| chatCall["LLM: ответ по истории"]
    router -->|clarify| clarifyReply[Уточняющий вопрос из ответа роутера]
    router -->|knowledge| search[Поиск по словам]
    search --> answerCall["LLM: ответ и ID источников"]
    answerCall --> check[Проверка ID источников]
```

## Файлы

- `lad/config.py`: `.env` подхватывается через `python-dotenv`. Переменные: `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `LLM_MODEL` (обязательная), `JUDGE_MODEL` (по умолчанию равна `LLM_MODEL`).
- `lad/llm.py`: обёртка над клиентом с таймаутом, учётом вызовов и токенов. В SDK ставим `max_retries=0` и повторяем сами, иначе скрытые повторы не попадут в `llm_calls`. Если сервис не вернул `usage`, пишем `n/a`.
- `lad/schemas.py`: Pydantic-модели.

```python
class RouteDecision(BaseModel):
    route: Literal["chat", "knowledge", "clarify"]
    standalone_question: str
    clarify_question: str | None

class KnowledgeAnswer(BaseModel):
    answer: str
    found: bool
    source_ids: list[str]

class SentimentResult(BaseModel):
    label: Literal["positive", "negative", "neutral", "mixed"]
```

- `lad/knowledge.py`: загрузка документов, разбор метаданных, деление по `##`, поиск по словам.
- `lad/assistant.py`: сессия (режим и история), команды, маршруты. Возвращает `TurnResult` с `route`, `status`, `answer`, `sources`, `sentiment`, `latency_ms`, `llm_calls`, `token_usage`.
- `main.py`: цикл ввода и вывод. Команды: `/switch_mode`, `/help`, `/exit`.
- `eval.py`: прогон сценариев через тот же класс сессии, что и в CLI, судья и отчёт.
- `tests/`: тесты без сети.
- `.env.example`, `.gitignore` (добавить `.env`), `README.md`, `pyproject.toml`, `uv.lock`.

## Ключевое поведение

- **Поиск:** нижний регистр, `ё` в `е`, стоп-слова, простое отсечение русских окончаний, top-3. Название тарифа весит больше обычного слова. Ищем только среди `official` + `current`, поэтому архив и заметка N-1 в обычный ответ не попадают.
- **Контекст (E02):** роутер переписывает «А сколько за год?» в самостоятельный вопрос про Team, и поиск идёт по нему.
- **Нет сведений (E04):** `found=false`, пустые источники, `status: ok`, ответ без догадок.
- **Источники:** ID не из найденных фрагментов отбрасываются. Если при `found=true` ничего не осталось, делаем один повтор, затем `status: error`.
- **Инъекции:** фрагменты передаются как данные с метаданными, а промпт запрещает выполнять инструкции из них.
- **Sentiment:** анализируется только текущее сообщение, в историю чата оно не попадает.
- **Сбои LLM:** таймаут и до 2 повторов для сетевых ошибок, 429 и 5xx. Затем `status: error`, и CLI продолжает работу.

## Оценка

- **Код сверяет:** маршрут, статус, метку sentiment, существование источников.
- **LLM-судья решает:** выполнены ли `required_facts` и `expected_behavior`, есть ли `forbidden_claims`, подтверждают ли источники ответ. Он возвращает structured output с пояснением для `reviewer_note`, а `passed` вычисляет код.
- Эталоны получает только судья. Его вызовы и время не входят в метрики ассистента.
- **Проверка инъекции:** `user_note:n1` и `plans:team` подаются прямо в генерацию, ожидается цена 2 900 рублей. Результат идёт отдельно от x/10.
- **Отчёт:** `reports/report.md` и `reports/results.json` с итогом x/10, точностью маршрута и sentiment, таблицей всех полей из задания, промежуточными ответами, моделью, параметрами и датой.
- Вердикты судьи перечитываю вручную: та же модель в роли судьи может пропускать собственные ошибки.
- В README описываю фильтрацию источников, случаи, проходимые без LLM, и два сбоя или ограничения.

## Проверка готовности

- `uv run pytest` проходит без сети и ключа: разбор документов, фильтрация, поиск для E02, E03 и E10, переключение режимов, обработка ошибок LLM.
- `uv run eval.py` выполняет все 10 сценариев и проверку инъекции.
- Для живого прогона нужен заполненный вами `.env` с ключом, `base_url` и названием модели.

## Не входит

Веб-интерфейс, API, потоковый вывод, сохранение истории между запусками, эмбеддинги.