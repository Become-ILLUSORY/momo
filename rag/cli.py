"""Small CLI for inspecting retrieval results without calling the LLM."""

from __future__ import annotations

import argparse

from .citations import build_prompt_context
from .eval import evaluate
from .retriever import Retriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Momo RAG retriever CLI")
    parser.add_argument("query", nargs="?", help="query text")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--mode", choices=["bm25", "embedding", "hybrid"], default=None)
    parser.add_argument("--eval", action="store_true", help="run the offline evaluation set")
    parser.add_argument("--excerpt", action="store_true", help="show retrieved excerpts")
    args = parser.parse_args()

    retriever = Retriever(mode=args.mode)
    print(retriever.describe())

    if args.eval:
        report = evaluate(retriever, top_k=max(args.top_k, 5))
        print(f"Recall@1 {report['recall@1']:.2%} | Recall@3 {report['recall@3']:.2%} "
              f"| Recall@5 {report['recall@5']:.2%} | MRR {report['mrr']:.4f}")
        return

    if not args.query:
        parser.error("provide a query or use --eval")

    results = retriever.search(args.query, top_k=args.top_k)
    for result in results:
        print(f"{result.rank}. {result.passage.citation}  score={result.score:.4f}  "
              f"source={result.source}")
        if args.excerpt:
            excerpt = result.passage.article[:220].rsplit(" ", 1)[0]
            print(f"   {excerpt}...")
    if results:
        print("\n--- prompt context preview ---")
        print(build_prompt_context(results, max_chars=300))


if __name__ == "__main__":
    main()
