"""Настройки приложения из .env и переменных окружения."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

REQUIRED = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "LLM_MODEL")


class ConfigError(Exception):
    """Не хватает обязательных настроек."""


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)
    base_url: str
    model: str
    judge_model: str


def load_settings(env_path: Path = ENV_PATH) -> Settings:
    """Читает .env; уже заданные переменные окружения имеют приоритет."""
    load_dotenv(env_path)
    values = {name: os.getenv(name, "").strip() for name in (*REQUIRED, "JUDGE_MODEL")}

    missing = [name for name in REQUIRED if not values[name]]
    if missing:
        raise ConfigError(
            f"Не заданы переменные: {', '.join(missing)}. "
            "Скопируйте .env.example в .env и заполните их."
        )
    return Settings(
        api_key=values["OPENAI_API_KEY"],
        base_url=values["OPENAI_BASE_URL"],
        model=values["LLM_MODEL"],
        judge_model=values["JUDGE_MODEL"] or values["LLM_MODEL"],
    )
