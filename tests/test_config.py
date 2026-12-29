import os

import pytest

from lad.config import ConfigError, load_settings

NAMES = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "LLM_MODEL", "JUDGE_MODEL")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    # Копия окружения: load_dotenv пишет в os.environ, после теста всё вернётся.
    clean = {key: value for key, value in os.environ.items() if key not in NAMES}
    monkeypatch.setattr(os, "environ", clean)


def write_env(tmp_path, text):
    path = tmp_path / "test.env"
    path.write_text(text, encoding="utf-8")
    return path


def test_env_file_is_loaded_and_judge_defaults_to_main_model(tmp_path):
    path = write_env(
        tmp_path, "OPENAI_API_KEY=secret\nOPENAI_BASE_URL=http://x/v1\nLLM_MODEL=main\nJUDGE_MODEL=\n"
    )
    settings = load_settings(path)

    assert (settings.model, settings.judge_model) == ("main", "main")
    assert settings.api_key == "secret"
    assert "secret" not in repr(settings)


def test_missing_variables_are_listed(tmp_path):
    path = write_env(tmp_path, "OPENAI_API_KEY=secret\nLLM_MODEL=\n")
    with pytest.raises(ConfigError) as error:
        load_settings(path)
    assert "OPENAI_BASE_URL, LLM_MODEL" in str(error.value)
    assert "secret" not in str(error.value)
