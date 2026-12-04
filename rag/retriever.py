"""BM25 retriever with an optional OpenAI-compatible embedding backend."""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .corpus import REPO_ROOT, Passage, load_passages, tokenize


@dataclass(frozen=True)
class RetrievalResult:
    passage: Passage
    score: float
    rank: int
    source: str = "bm25"


class BM25Index:
    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75):
        if not passages:
            raise ValueError("BM25Index 需要至少一篇文档")
        self.passages = list(passages)
        self.k1 = k1
        self.b = b
        self.doc_tokens = [
            tokenize(p.article + " " + p.question_text) for p in self.passages
        ]
        self.doc_len = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = sum(self.doc_len) / len(self.doc_len)
        self.term_freq = [Counter(tokens) for tokens in self.doc_tokens]
        df = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n = len(self.passages)
        self.idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def _score(self, query_tokens: list[str], doc_idx: int) -> float:
        freqs = self.term_freq[doc_idx]
        dl = self.doc_len[doc_idx]
        score = 0.0
        for term in query_tokens:
            tf = freqs.get(term)
            if not tf:
                continue
            idf = self.idf.get(term, 0.0)
            denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += idf * tf * (self.k1 + 1) / denom
        return score

    def search(
        self, query: str, top_k: int = 5, exclude: set[str] | None = None
    ) -> list[RetrievalResult]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        exclude = exclude or set()
        scored: list[tuple[float, int]] = []
        for idx, passage in enumerate(self.passages):
            if passage.doc_id in exclude:
                continue
            score = self._score(query_tokens, idx)
            if score > 0:
                scored.append((score, idx))
        scored.sort(key=lambda pair: (-pair[0], self.passages[pair[1]].doc_id))
        return [
            RetrievalResult(
                passage=self.passages[idx],
                score=round(score, 6),
                rank=rank,
                source="bm25",
            )
            for rank, (score, idx) in enumerate(scored[:top_k], 1)
        ]


class EmbeddingIndex:
    def __init__(
        self,
        passages: list[Passage],
        model: str,
        base_url: str,
        api_key: str,
        cache_path: str | Path | None = None,
        batch_size: int = 32,
    ):
        if not model:
            raise ValueError("EMBEDDING_MODEL 为空")
        if not base_url:
            raise ValueError("EMBEDDING_BASE_URL / OPENAI_BASE_URL 为空")
        self.passages = list(passages)
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.batch_size = batch_size
        self.cache_path = Path(cache_path) if cache_path else REPO_ROOT / "data" / ".embedding_cache.json"
        self._lock = threading.Lock()
        self._cache = self._load_cache()
        self.doc_vectors = self._embed_many([p.article for p in self.passages])

    def _load_cache(self) -> dict[str, list[float]]:
        if not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._cache), encoding="utf-8")
        tmp.replace(self.cache_path)

    def _key(self, text: str) -> str:
        raw = f"{self.model}\0{text}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _embed_many(self, texts: list[str]) -> list[list[float]]:
        missing = []
        for text in texts:
            key = self._key(text)
            if key not in self._cache and key not in [self._key(t) for t in missing]:
                missing.append(text)
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start:start + self.batch_size]
            vectors = self._request_embeddings(batch)
            with self._lock:
                for text, vector in zip(batch, vectors):
                    self._cache[self._key(text)] = vector
                self._save_cache()
        return [self._cache[self._key(text)] for text in texts]

    def _request_embeddings(self, texts: list[str]) -> list[list[float]]:
        import requests

        response = requests.post(
            f"{self.base_url}/embeddings",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={"model": self.model, "input": texts},
            timeout=90,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"Embedding HTTP {response.status_code}: {response.text[:200]}")
        payload = response.json()
        rows = sorted(payload["data"], key=lambda item: item.get("index", 0))
        return [row["embedding"] for row in rows]

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        query_vector = self._embed_many([query])[0]
        scored = [
            (self._cosine(query_vector, vector), idx)
            for idx, vector in enumerate(self.doc_vectors)
        ]
        scored.sort(key=lambda pair: (-pair[0], self.passages[pair[1]].doc_id))
        return [
            RetrievalResult(
                passage=self.passages[idx],
                score=round(score, 6),
                rank=rank,
                source="embedding",
            )
            for rank, (score, idx) in enumerate(scored[:top_k], 1)
        ]

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        dot = sum(a * b for a, b in zip(left, right))
        norm_left = math.sqrt(sum(a * a for a in left))
        norm_right = math.sqrt(sum(b * b for b in right))
        if not norm_left or not norm_right:
            return 0.0
        return dot / (norm_left * norm_right)


class Retriever:
    def __init__(
        self,
        passages: list[Passage] | None = None,
        mode: str | None = None,
        embedding_model: str | None = None,
    ):
        self.passages = list(passages or load_passages())
        self.mode = (mode or os.getenv("RAG_RETRIEVAL_MODE", "bm25")).strip().lower()
        if self.mode not in {"bm25", "embedding", "hybrid"}:
            self.mode = "bm25"
        self.bm25 = BM25Index(self.passages)
        self.embedding: EmbeddingIndex | None = None
        self.embedding_error = ""
        if self.mode in {"embedding", "hybrid"}:
            model = embedding_model or os.getenv("EMBEDDING_MODEL", "")
            if not model:
                self.embedding_error = "EMBEDDING_MODEL 未配置，已回退 BM25"
                self.mode = "bm25"
            else:
                try:
                    self.embedding = EmbeddingIndex(
                        self.passages,
                        model=model,
                        base_url=os.getenv("EMBEDDING_BASE_URL")
                        or os.getenv("OPENAI_BASE_URL", ""),
                        api_key=os.getenv("EMBEDDING_API_KEY")
                        or os.getenv("OPENAI_API_KEY", ""),
                    )
                except Exception as exc:
                    self.embedding_error = f"Embedding 初始化失败，已回退 BM25: {exc}"
                    self.mode = "bm25"

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        if self.mode == "bm25" or self.embedding is None:
            return self.bm25.search(query, top_k=top_k)
        try:
            if self.mode == "embedding":
                return self.embedding.search(query, top_k=top_k)
            bm25_hits = self.bm25.search(query, top_k=max(top_k * 3, 10))
            embedding_hits = self.embedding.search(query, top_k=max(top_k * 3, 10))
            return self._rrf(bm25_hits, embedding_hits, top_k)
        except Exception as exc:
            self.embedding_error = f"Embedding 检索失败，本次回退 BM25: {exc}"
            return self.bm25.search(query, top_k=top_k)

    def _rrf(
        self,
        bm25_hits: list[RetrievalResult],
        embedding_hits: list[RetrievalResult],
        top_k: int,
        k: int = 60,
    ) -> list[RetrievalResult]:
        by_id = {passage.doc_id: passage for passage in self.passages}
        scores: dict[str, float] = {}
        for result in bm25_hits:
            scores[result.passage.doc_id] = scores.get(result.passage.doc_id, 0) + 1 / (k + result.rank)
        for result in embedding_hits:
            scores[result.passage.doc_id] = scores.get(result.passage.doc_id, 0) + 1 / (k + result.rank)
        order = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))[:top_k]
        return [
            RetrievalResult(
                passage=by_id[doc_id],
                score=round(scores[doc_id], 6),
                rank=rank,
                source="hybrid",
            )
            for rank, doc_id in enumerate(order, 1)
        ]

    def describe(self) -> str:
        text = f"retrieval={self.mode}, docs={len(self.passages)}"
        if self.embedding:
            text += f", embedding={self.embedding.model}"
        if self.embedding_error:
            text += f" ({self.embedding_error})"
        return text
