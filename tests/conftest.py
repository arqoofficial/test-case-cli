"""Поддельный сервис модели: подменяется только HTTP, SDK работает настоящий."""

import json

import httpx2
import openai
import pytest

from lad.knowledge import KnowledgeBase
from lad.llm import LLMClient


def completion(content, *, usage=True, finish_reason="stop", refusal=None) -> httpx2.Response:
    """Ответ chat completions. Словарь в content превращается в JSON."""
    if isinstance(content, dict):
        content = json.dumps(content, ensure_ascii=False)
    body = {
        "id": "test",
        "object": "chat.completion",
        "created": 1,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content, "refusal": refusal},
            }
        ],
    }
    if usage:
        body["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    return httpx2.Response(200, json=body)


def http_error(code: int, message: str = "boom") -> httpx2.Response:
    return httpx2.Response(code, json={"error": {"message": message}})


class FakeService:
    """Отдаёт ответы по очереди и запоминает запросы. Исключения бросает."""

    def __init__(self):
        self.replies = []
        self.requests = []
        self.sleeps = []
        transport = httpx2.MockTransport(self._handle)
        client = openai.OpenAI(
            api_key="test-key",
            base_url="http://test/v1",
            max_retries=0,
            http_client=httpx2.Client(transport=transport),
        )
        self.llm = LLMClient(client, "test-model", sleep=self.sleeps.append)

    def queue(self, *replies) -> None:
        self.replies += replies

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        assert self.replies, "лишний запрос к модели"
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def service() -> FakeService:
    return FakeService()


@pytest.fixture(scope="session")
def knowledge() -> KnowledgeBase:
    return KnowledgeBase.load()
