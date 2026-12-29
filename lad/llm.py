"""Обёртка над OpenAI-совместимым API: structured output, повторы, учёт вызовов."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import openai
from pydantic import BaseModel, ValidationError

TEMPERATURE = 0.0
TIMEOUT_SECONDS = 60.0
MAX_RETRIES = 2
RETRY_DELAY_SECONDS = 1.0

# APITimeoutError - подкласс APIConnectionError, InternalServerError - все 5xx.
RETRYABLE = (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError)

SchemaT = TypeVar("SchemaT", bound=BaseModel)
Message = dict[str, str]


class LLMError(Exception):
    """Модель не дала пригодного ответа. Текст можно показывать пользователю."""


class InvalidResponseError(LLMError):
    """Ответ пустой или не по схеме. У части моделей это случайный сбой, его повторяем."""


@dataclass
class CallStats:
    """Вызовы и токены одного хода, включая повторы."""

    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usage_complete: bool = True

    def add_usage(self, usage: openai.types.CompletionUsage | None) -> None:
        if usage is None:
            self.usage_complete = False
            return
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens

    @property
    def token_usage(self) -> int | None:
        """Всего токенов или None (n/a), если расход известен не полностью."""
        if not self.usage_complete:
            return None
        return self.prompt_tokens + self.completion_tokens


class LLMClient:
    def __init__(
        self,
        client: openai.OpenAI,
        model: str,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._client = client
        self.model = model
        self._sleep = sleep

    @classmethod
    def create(cls, api_key: str, base_url: str, model: str) -> "LLMClient":
        # Повторы SDK отключены: иначе они не попали бы в llm_calls.
        client = openai.OpenAI(
            api_key=api_key, base_url=base_url, timeout=TIMEOUT_SECONDS, max_retries=0
        )
        return cls(client, model)

    def parse(
        self, messages: list[Message], schema: type[SchemaT], stats: CallStats
    ) -> SchemaT:
        """Запрашивает ответ по схеме. Временные сбои повторяет, остальные - LLMError."""
        for attempt in range(MAX_RETRIES + 1):
            stats.llm_calls += 1
            try:
                return self._request(messages, schema, stats)
            except InvalidResponseError:
                # Сервис доступен, поэтому повторяем сразу, без паузы.
                if attempt == MAX_RETRIES:
                    raise
            except RETRYABLE as error:
                stats.usage_complete = False
                if attempt == MAX_RETRIES:
                    raise LLMError(
                        f"Сервис модели недоступен после {attempt + 1} попыток: "
                        f"{_describe(error)}"
                    ) from error
                self._sleep(RETRY_DELAY_SECONDS * 2**attempt)
        raise AssertionError("недостижимо")

    def _request(
        self, messages: list[Message], schema: type[SchemaT], stats: CallStats
    ) -> SchemaT:
        try:
            completion = self._client.chat.completions.parse(
                model=self.model,
                messages=messages,
                response_format=schema,
                temperature=TEMPERATURE,
            )
        except RETRYABLE:
            raise
        except (openai.LengthFinishReasonError, openai.ContentFilterFinishReasonError) as error:
            stats.add_usage(error.completion.usage if error.completion else None)
            reason = (
                "ответ обрезан по длине"
                if isinstance(error, openai.LengthFinishReasonError)
                else "сработал фильтр содержимого"
            )
            raise LLMError(f"Модель не завершила ответ: {reason}.") from error
        except ValidationError as error:
            stats.usage_complete = False
            raise InvalidResponseError(
                f"Ответ модели {self.model} не соответствует схеме. "
                "Возможно, она не поддерживает structured output (json_schema)."
            ) from error
        except openai.OpenAIError as error:
            stats.usage_complete = False
            raise LLMError(_describe(error)) from error
        except (AttributeError, TypeError) as error:
            # SDK так падает, если сервис вернул 200, но не chat completion.
            stats.usage_complete = False
            raise LLMError(
                "Сервис вернул ответ неизвестного формата. Проверьте OPENAI_BASE_URL."
            ) from error

        stats.add_usage(completion.usage)
        if not completion.choices:
            raise InvalidResponseError("Сервис вернул пустой ответ.")
        message = completion.choices[0].message
        if message.refusal:
            raise LLMError(f"Модель отказалась отвечать: {message.refusal}")
        if message.parsed is None:
            raise InvalidResponseError("Сервис вернул пустой ответ.")
        return message.parsed


def _describe(error: openai.OpenAIError) -> str:
    if isinstance(error, openai.APITimeoutError):
        return f"нет ответа за {TIMEOUT_SECONDS:.0f} с."
    if isinstance(error, openai.APIConnectionError):
        return "не удалось подключиться."
    if isinstance(error, openai.AuthenticationError):
        # Текст сервиса не показываем: в нём бывает часть ключа.
        return "Сервис отклонил ключ (401). Проверьте OPENAI_API_KEY."
    if isinstance(error, openai.NotFoundError):
        return "Модель или адрес не найдены (404). Проверьте LLM_MODEL и OPENAI_BASE_URL."
    if isinstance(error, (openai.BadRequestError, openai.UnprocessableEntityError)):
        return (
            f"Сервис отклонил запрос ({error.status_code}). Возможно, модель не "
            f"поддерживает structured output (json_schema). Ответ: {error.message}"
        )
    if isinstance(error, openai.APIStatusError):
        return f"код {error.status_code}: {error.message}"
    return str(error)
