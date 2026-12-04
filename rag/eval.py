"""Offline retrieval evaluation for Momo's corpus."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path

from .corpus import REPO_ROOT, Passage, load_passages, tokenize
from .retriever import Retriever

ANALYSIS_PATH = REPO_ROOT / "data" / "english2_analysis.json"


def load_domains(path: str | Path | None = None) -> dict[str, str]:
    analysis_path = Path(path) if path else ANALYSIS_PATH
    data = json.loads(analysis_path.read_text(encoding="utf-8"))
    domains = {}
    for year_key, item in data.items():
        year = int(item.get("year", year_key))
        for text in item.get("texts", []):
            domain = text.get("domain")
            if domain:
                domains[f"{year}-{text.get('text_id')}"] = domain
    return domains


def build_queries(passages: list[Passage]) -> list[tuple[str, str]]:
    queries = []
    for passage in passages:
        stems = [str(q.get("stem", "")) for q in passage.questions if q.get("stem")]
        query = " ".join(stems).strip()
        if len(query.split()) < 8:
            query = " ".join(passage.article.split()[:60])
        queries.append((query, passage.doc_id))
    return queries


def build_keyword_queries(retriever: Retriever, terms: int = 8) -> list[tuple[str, str]]:
    queries = []
    idf = retriever.bm25.idf
    for passage in retriever.passages:
        tf = Counter(tokenize(passage.article))
        ranked = sorted(tf, key=lambda term: (-(tf[term] * idf.get(term, 0)), term))
        queries.append((" ".join(ranked[:terms]), passage.doc_id))
    return queries


def evaluate(retriever: Retriever, top_k: int = 5) -> dict:
    """Self-retrieval sanity check: question stems should find their own passage."""
    queries = build_queries(retriever.passages)
    hits = {1: 0, 3: 0, 5: 0}
    reciprocal_ranks = []
    latencies = []
    misses = []

    for query, target in queries:
        started = time.perf_counter()
        results = retriever.search(query, top_k=max(top_k, 5))
        latencies.append((time.perf_counter() - started) * 1000)
        doc_ids = [result.passage.doc_id for result in results]
        for k in hits:
            if target in doc_ids[:k]:
                hits[k] += 1
        if target in doc_ids:
            reciprocal_ranks.append(1 / (doc_ids.index(target) + 1))
        else:
            reciprocal_ranks.append(0.0)
            misses.append({"target": target, "query": query[:160], "top": doc_ids[:3]})

    count = len(queries)
    return {
        "mode": retriever.mode,
        "documents": len(retriever.passages),
        "queries": count,
        "recall@1": round(hits[1] / count, 4),
        "recall@3": round(hits[3] / count, 4),
        "recall@5": round(hits[5] / count, 4),
        "mrr": round(sum(reciprocal_ranks) / count, 4),
        "avg_latency_ms": round(statistics.mean(latencies), 3),
        "misses": misses[:10],
    }


def _random_baseline(domains: dict[str, str], n: int, top_k: int) -> tuple[float, float]:
    counts = Counter(domains.values())
    total = sum(counts.values())
    precision = sum(size * (size - 1) / (n - 1) for size in counts.values()) / total
    hit = sum(
        size * (1 - math.comb(n - size, top_k) / math.comb(n - 1, top_k))
        for size in counts.values()
    ) / total
    return precision, hit


def _same_domain_metrics(
    retriever: Retriever,
    queries: list[tuple[str, str]],
    domains: dict[str, str],
    top_k: int,
) -> tuple[dict, int]:
    domain_counts = Counter(domains.values())
    per_domain_hits = {domain: [] for domain in domain_counts}
    precisions = []
    hits = 0
    mrr_values = []
    latencies = []
    misses = []

    for query, source in queries:
        domain = domains.get(source)
        if not domain:
            continue
        started = time.perf_counter()
        # Pull extra candidates, drop the source passage, then take top_k.
        results = retriever.search(query, top_k=top_k + 5)
        latencies.append((time.perf_counter() - started) * 1000)
        results = [r for r in results if r.passage.doc_id != source][:top_k]
        same = sum(1 for r in results if domains.get(r.passage.doc_id) == domain)
        precisions.append(same / top_k)
        per_domain_hits[domain].append(same)
        if same:
            hits += 1
            first = next(i for i, r in enumerate(results, 1) if domains.get(r.passage.doc_id) == domain)
            mrr_values.append(1 / first)
        else:
            mrr_values.append(0.0)
            misses.append({
                "source": source,
                "domain": domain,
                "top": [r.passage.citation for r in results[:3]],
            })

    count = len(precisions)
    return {
        "mode": retriever.mode,
        "documents": len(retriever.passages),
        "queries": count,
        "same_domain_precision@k": round(statistics.mean(precisions), 4),
        "same_domain_hit@k": round(hits / count, 4),
        "same_domain_mrr": round(statistics.mean(mrr_values), 4),
        "avg_latency_ms": round(statistics.mean(latencies), 3),
        "per_domain_avg": {
            domain: round(statistics.mean(values), 4)
            for domain, values in per_domain_hits.items()
            if values
        },
        "misses": misses[:10],
    }, count


def evaluate_domain(retriever: Retriever, top_k: int = 5, domains: dict[str, str] | None = None) -> dict:
    """Question-stem queries; exclude the source passage, then measure same-domain hits."""
    domains = domains or load_domains()
    queries = build_queries(retriever.passages)
    metrics, _ = _same_domain_metrics(retriever, queries, domains, top_k)
    precision, hit = _random_baseline(domains, len(retriever.passages), top_k)
    metrics["random_precision@k"] = round(precision, 4)
    metrics["random_hit@k"] = round(hit, 4)
    metrics["query_type"] = "question_stems"
    return metrics


def evaluate_keyword(retriever: Retriever, top_k: int = 5, terms: int = 8,
                     domains: dict[str, str] | None = None) -> dict:
    """Keyword queries mimic the target-word query used at generation time."""
    domains = domains or load_domains()
    queries = build_keyword_queries(retriever, terms=terms)
    metrics, _ = _same_domain_metrics(retriever, queries, domains, top_k)
    precision, hit = _random_baseline(domains, len(retriever.passages), top_k)
    metrics["random_precision@k"] = round(precision, 4)
    metrics["random_hit@k"] = round(hit, 4)
    metrics["query_type"] = f"top_{terms}_keywords"
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Momo RAG retrieval")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", choices=["bm25", "embedding", "hybrid"], default=None)
    parser.add_argument("--json", action="store_true", help="print raw JSON")
    parser.add_argument("--verbose", action="store_true", help="print per-query misses")
    args = parser.parse_args()

    retriever = Retriever(mode=args.mode)
    self_report = evaluate(retriever, top_k=args.top_k)
    stem_report = evaluate_domain(retriever, top_k=args.top_k)
    keyword_report = evaluate_keyword(retriever, top_k=args.top_k)
    if args.json:
        print(json.dumps({
            "self_retrieval": self_report,
            "domain_retrieval": stem_report,
            "keyword_retrieval": keyword_report,
        }, ensure_ascii=False, indent=2))
        return

    print(f"Retriever: {retriever.describe()}")
    print(f"Documents: {self_report['documents']}  Queries: {self_report['queries']}")
    print("\n[Self-retrieval sanity check]")
    print(f"Recall@1: {self_report['recall@1']:.2%}  Recall@3: {self_report['recall@3']:.2%}  "
          f"Recall@5: {self_report['recall@5']:.2%}  MRR: {self_report['mrr']:.4f}")
    print(f"Latency:  {self_report['avg_latency_ms']:.3f} ms/query")

    print("\n[Same-domain retrieval, source passage excluded]")
    print(f"Question stems: Precision@{args.top_k} {stem_report['same_domain_precision@k']:.2%}  "
          f"Hit@{args.top_k} {stem_report['same_domain_hit@k']:.2%}  "
          f"MRR {stem_report['same_domain_mrr']:.4f}")
    print(f"Top-8 keywords: Precision@{args.top_k} {keyword_report['same_domain_precision@k']:.2%}  "
          f"Hit@{args.top_k} {keyword_report['same_domain_hit@k']:.2%}  "
          f"MRR {keyword_report['same_domain_mrr']:.4f}")
    print(f"Random baseline: Precision {stem_report['random_precision@k']:.2%}  "
          f"Hit {stem_report['random_hit@k']:.2%}")
    print(f"Per-domain:      {stem_report['per_domain_avg']}")
    if args.verbose and stem_report["misses"]:
        print("\nMisses (question stems):")
        for miss in stem_report["misses"]:
            print(f"  {miss['source']} ({miss['domain']}) -> {miss['top']}")


if __name__ == "__main__":
    main()
