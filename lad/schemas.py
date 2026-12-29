"""Схемы structured output для ответов модели."""

from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

SentimentLabel = Literal["positive", "negative", "neutral", "mixed"]


class RouteDecision(BaseModel):
    route: Literal["chat", "knowledge", "clarify"]
    standalone_question: str = Field(
        description="Вопрос пользователя, понятный без истории диалога"
    )
    clarify_question: str | None = Field(
        description="Уточняющий вопрос пользователю, только для route=clarify, иначе null"
    )

    @model_validator(mode="after")
    def _check_route_fields(self) -> Self:
        # JSON Schema такую связь полей не выражает; при нарушении LLMClient повторит запрос.
        if self.route == "clarify" and not (self.clarify_question or "").strip():
            raise ValueError("для clarify нужен clarify_question")
        if self.route == "knowledge" and not self.standalone_question.strip():
            raise ValueError("для knowledge нужен standalone_question")
        return self


class ChatAnswer(BaseModel):
    answer: str


class KnowledgeAnswer(BaseModel):
    answer: str
    found: bool = Field(description="Есть ли ответ на вопрос в переданных фрагментах")
    source_ids: list[str] = Field(
        description="ID фрагментов, подтверждающих ответ; пусто, если found=false"
    )


class SentimentResult(BaseModel):
    label: SentimentLabel


class JudgeVerdict(BaseModel):
    # Пояснение идёт первым: модель сначала рассуждает, потом ставит оценки.
    note: str = Field(description="Краткое обоснование оценок, 1-2 предложения")
    required_facts_present: bool = Field(
        description="Все required_facts есть в ответе; true, если список пуст"
    )
    expected_behavior_met: bool
    forbidden_claims_present: bool = Field(
        description="Ответ утверждает хотя бы одно из forbidden_claims"
    )
    sources_support_answer: bool = Field(
        description="Тексты sources подтверждают факты ответа; true, если фактов о сервисе нет"
    )
