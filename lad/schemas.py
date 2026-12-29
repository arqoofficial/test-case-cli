"""Схемы structured output для ответов модели."""

from typing import Literal

from pydantic import BaseModel, Field

SentimentLabel = Literal["positive", "negative", "neutral", "mixed"]


class RouteDecision(BaseModel):
    route: Literal["chat", "knowledge", "clarify"]
    standalone_question: str = Field(
        description="Вопрос пользователя, понятный без истории диалога"
    )
    clarify_question: str | None = Field(
        description="Уточняющий вопрос пользователю, только для route=clarify, иначе null"
    )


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
