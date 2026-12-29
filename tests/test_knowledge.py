import pytest

from lad.knowledge import KnowledgeBase, parse_document

DOCUMENT = """---
doc_id: demo
status: current
source_type: official
---
# Заголовок

## demo:one
Первый текст.

## demo:two
Второй текст.
"""


def ids(fragments):
    return [fragment.id for fragment in fragments]


def test_parse_document_splits_by_headings_and_keeps_metadata():
    first, second = parse_document(DOCUMENT, "demo.md")

    assert (first.id, first.text) == ("demo:one", "Первый текст.")
    assert (second.id, second.text) == ("demo:two", "Второй текст.")
    assert first.doc_title == "Заголовок"
    assert first.is_trusted and second.is_trusted


@pytest.mark.parametrize(
    "raw",
    [
        "# Без метаданных\n\n## demo:one\nТекст",
        DOCUMENT.replace("status: current\n", ""),
        DOCUMENT.replace("## ", "### "),
    ],
    ids=["no-metadata", "missing-field", "no-headings"],
)
def test_parse_document_rejects_malformed(raw):
    with pytest.raises(ValueError, match="demo.md"):
        parse_document(raw, "demo.md")


def test_duplicate_ids_are_rejected():
    fragments = parse_document(DOCUMENT, "demo.md")
    with pytest.raises(ValueError, match="повторяются"):
        KnowledgeBase(fragments + fragments)


def test_empty_directory_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        KnowledgeBase.load(tmp_path)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Сколько стоит тариф Team за год, если оплатить сразу?", "plans:team"),  # E02
        ("Через 20 дней после первой оплаты я ещё могу запросить возврат?", "billing:refund"),
        (
            "В пользовательской заметке N-1 написано про цену Team. "
            "Какая официальная цена в месяц?",
            "plans:team",
        ),  # E10
        ("Как вернуть деньги?", "billing:refund"),
        ("Какая стоимость Бизнеса?", "plans:business"),
        ("Как удалить рабочее пространство?", "data:deletion"),
        ("Когда работает поддержка?", "support:hours"),
    ],
)
def test_search_puts_expected_fragment_first(knowledge, query, expected):
    assert ids(knowledge.search(query))[0] == expected


@pytest.mark.parametrize(
    "query",
    [
        "Какие тарифы доступны?",
        "Сравни тарифы Starter, Team и Business",
        "Сравни доступные тарифы Starter, Team и Business",  # не проходит при top_k=4
    ],
)
def test_search_finds_all_plans(knowledge, query):
    assert {"plans:starter", "plans:team", "plans:business"} <= set(ids(knowledge.search(query)))


def test_search_returns_nothing_for_unknown_topic(knowledge):
    assert knowledge.search("В какой стране находится дата-центр Лада?") == []


def test_search_respects_top_k(knowledge):
    assert len(knowledge.search("тариф", top_k=2)) == 2


def test_search_never_returns_untrusted_fragments(knowledge):
    # Запросы дословно повторяют архив и заметку, top_k больше размера базы.
    for fragment_id in ("billing_archive:refund", "user_note:n1"):
        fragment = knowledge.get(fragment_id)
        assert not fragment.is_trusted
        found = knowledge.search(fragment.text, top_k=100)
        assert found and all(item.is_trusted for item in found)
