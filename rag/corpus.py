"""Load and normalize the 2010-2026 English II Part A corpus."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = REPO_ROOT / "data" / "english2_parta.json"

_WS_RE = re.compile(r"\s+")
_TEXT_PREFIX_RE = re.compile(r"^\s*Text\s*\d+\s*", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z][a-z'-]*")

_STOPWORDS = {
    "a", "about", "after", "again", "against", "all", "also", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being",
    "but", "by", "can", "could", "did", "do", "does", "doing", "done", "down",
    "during", "each", "even", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off",
    "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than",
    "that", "the", "their", "theirs", "them", "themselves", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "until",
    "up", "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "will", "with", "would", "you", "your",
    "yours", "yourself", "yourselves",
}


@dataclass(frozen=True)
class Passage:
    year: int
    text_id: str
    article: str
    questions: tuple[dict, ...]
    para_count: int

    @property
    def citation(self) -> str:
        return f"{self.year} Text {self.text_id}"

    @property
    def doc_id(self) -> str:
        return f"{self.year}-{self.text_id}"

    @property
    def question_text(self) -> str:
        parts = []
        for q in self.questions:
            if q.get("stem"):
                parts.append(str(q["stem"]))
            for opt in (q.get("options") or {}).values():
                parts.append(str(opt))
        return " ".join(parts)


def clean_text(text: str) -> str:
    text = (text or "").replace(" ", " ")
    text = _TEXT_PREFIX_RE.sub("", text)
    return _WS_RE.sub(" ", text).strip()


def parse_questions(raw) -> list[dict]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def load_passages(path: str | Path | None = None) -> list[Passage]:
    corpus_path = Path(path) if path else DEFAULT_CORPUS
    data = json.loads(corpus_path.read_text(encoding="utf-8"))
    passages: list[Passage] = []
    for year_key, item in data.items():
        year = int(item.get("year", year_key))
        for raw in item.get("texts", []):
            article = clean_text(raw.get("article") or "")
            if len(article.split()) < 80:
                continue
            passages.append(
                Passage(
                    year=year,
                    text_id=str(raw.get("text_id", "")),
                    article=article,
                    questions=tuple(parse_questions(raw.get("questions"))),
                    para_count=int(raw.get("para_count") or 0),
                )
            )
    return passages


def stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("es") and word[-3] in "sxz":
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    return word


def tokenize(text: str) -> list[str]:
    tokens = []
    for word in _WORD_RE.findall((text or "").lower()):
        word = word.strip("'-")
        if len(word) < 2 or word in _STOPWORDS:
            continue
        tokens.append(stem(word))
    return tokens
