"""Загрузка базы знаний и поиск по словам в памяти."""

import re
from dataclasses import dataclass
from pathlib import Path

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "candidate_data" / "knowledge"

DEFAULT_TOP_K = 5  # столько фрагментов упоминают тарифы, при меньшем сравнение теряет Business
PLAN_WEIGHT = 3  # совпадение по названию тарифа важнее обычного слова
MIN_STEM_LENGTH = 3

PLAN_ALIASES = {
    "starter": "starter",
    "стартер": "starter",
    "team": "team",
    "тим": "team",
    "business": "business",
    "бизнес": "business",
}

# Ключи и значения - основы слов, то есть результат _strip_ending.
SYNONYMS = {
    "цен": "сто",
    "стоимост": "сто",
    "верн": "возвр",
    "удал": "удален",
    "годов": "год",
    "месячн": "месяц",
}

ENDINGS = sorted(
    (
        "иями ями ами ого его ому ему ыми ими ить ать ять еть уть "
        "ия ию ии ие ий ый ой ей ая яя ое ее ую юю ые ых их ым им ом ем "
        "ам ям ах ях ов ев ит ет ут ют ат ят а я о е у ю ы и ь й"
    ).split(),
    key=len,
    reverse=True,
)

STOP_WORDS = set(
    (
        "а без бы в во вы да для до его ее если есть еще же за и из или им их к как "
        "какая какие какой какое ко когда ли мне меня мой мы на не нет но о об он она "
        "они от по под при про с сколько со так также то только у уже что чтобы это "
        "этот я могу можно будет лад лада ладе ладу сервис сервиса сервисе"
    ).split()
)


@dataclass(frozen=True)
class Fragment:
    id: str
    text: str
    doc_id: str
    doc_title: str
    status: str
    source_type: str

    @property
    def is_trusted(self) -> bool:
        """Действующие официальные условия: только они участвуют в поиске."""
        return self.source_type == "official" and self.status == "current"


def _strip_ending(word: str) -> str:
    for ending in ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= MIN_STEM_LENGTH:
            return word[: -len(ending)]
    return word


def tokenize(text: str) -> set[str]:
    """Нормализованные слова текста без стоп-слов."""
    tokens = set()
    for word in re.findall(r"[a-zа-я0-9]+", text.lower().replace("ё", "е")):
        if word in STOP_WORDS:
            continue
        stem = _strip_ending(word)
        plan = PLAN_ALIASES.get(word) or PLAN_ALIASES.get(stem)
        tokens.add(plan or SYNONYMS.get(stem, stem))
    return tokens


def parse_document(raw: str, name: str) -> list[Fragment]:
    """Разбирает метаданные и делит документ по заголовкам второго уровня."""
    match = re.match(r"---\n(.*?)\n---\n(.*)", raw, re.DOTALL)
    if not match:
        raise ValueError(f"{name}: не найден блок метаданных")

    header, body = match.groups()
    meta = {
        key.strip(): value.strip()
        for key, _, value in (line.partition(":") for line in header.splitlines())
    }
    missing = {"doc_id", "status", "source_type"} - meta.keys()
    if missing:
        raise ValueError(f"{name}: нет полей метаданных: {', '.join(sorted(missing))}")

    preamble, *sections = re.split(r"^## +", body, flags=re.MULTILINE)
    if not sections:
        raise ValueError(f"{name}: нет заголовков второго уровня")

    fragments = []
    for section in sections:
        fragment_id, _, text = section.partition("\n")
        fragments.append(
            Fragment(
                id=fragment_id.strip(),
                text=text.strip(),
                doc_title=preamble.strip().removeprefix("#").strip(),
                **{key: meta[key] for key in ("doc_id", "status", "source_type")},
            )
        )
    return fragments


class KnowledgeBase:
    def __init__(self, fragments: list[Fragment]):
        self._by_id = {fragment.id: fragment for fragment in fragments}
        if len(self._by_id) != len(fragments):
            raise ValueError("В базе знаний повторяются ID фрагментов")
        self._index = [
            (fragment, tokenize(f"{fragment.doc_title} {fragment.text}"))
            for fragment in fragments
            if fragment.is_trusted
        ]

    @classmethod
    def load(cls, directory: Path = KNOWLEDGE_DIR) -> "KnowledgeBase":
        paths = sorted(directory.glob("*.md"))
        if not paths:
            raise FileNotFoundError(f"В {directory} нет документов базы знаний")
        return cls(
            [
                fragment
                for path in paths
                for fragment in parse_document(path.read_text(encoding="utf-8"), path.name)
            ]
        )

    def get(self, fragment_id: str) -> Fragment:
        """Любой фрагмент по ID, включая недоверенные (для теста инъекции)."""
        return self._by_id[fragment_id]

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[Fragment]:
        """Доверенные фрагменты с наибольшим числом совпавших слов."""
        query_tokens = tokenize(query)
        plans = set(PLAN_ALIASES.values())
        scored = []
        for fragment, tokens in self._index:
            score = sum(
                PLAN_WEIGHT if token in plans else 1 for token in query_tokens & tokens
            )
            if score:
                scored.append((score, fragment))
        # Сортировка стабильна: при равном счёте сохраняется порядок документов.
        scored.sort(key=lambda item: item[0], reverse=True)
        return [fragment for _, fragment in scored[:top_k]]
