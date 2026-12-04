"""Format retrieved passages for prompts, PDFs, and structured output."""

from __future__ import annotations

from .retriever import RetrievalResult


def format_references(results: list[RetrievalResult]) -> list[str]:
    return [result.passage.citation for result in results]


def build_retrieval_metadata(results: list[RetrievalResult]) -> list[dict]:
    return [
        {
            "doc_id": result.passage.doc_id,
            "citation": result.passage.citation,
            "score": result.score,
            "rank": result.rank,
            "source": result.source,
        }
        for result in results
    ]


def build_prompt_context(results: list[RetrievalResult], max_chars: int = 800) -> str:
    blocks = []
    for result in results:
        article = result.passage.article
        if len(article) > max_chars:
            article = article[:max_chars].rsplit(" ", 1)[0] + " ..."
        blocks.append(f"[{result.passage.citation}]\n{article}")
    return "\n\n".join(blocks)
