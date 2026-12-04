"""RAG retrieval tests that do not require an LLM or network access."""

import unittest

from rag.citations import build_prompt_context, format_references
from rag.corpus import load_passages, tokenize
from rag.eval import evaluate, evaluate_domain, evaluate_keyword
from rag.retriever import Retriever


class TestCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.passages = load_passages()
        cls.retriever = Retriever(mode="bm25")

    def test_corpus_is_complete(self):
        self.assertGreaterEqual(len(self.passages), 60)
        for passage in self.passages[:5]:
            self.assertGreaterEqual(len(passage.article.split()), 80)
            self.assertIn("Text", passage.citation)

    def test_doc_id_is_stable(self):
        passage = self.passages[0]
        self.assertEqual(passage.doc_id, f"{passage.year}-{passage.text_id}")

    def test_tokenize_removes_stopwords_and_stems(self):
        tokens = tokenize("The markets and the policies were changing")
        self.assertIn("market", tokens)
        self.assertIn("policy", tokens)
        self.assertNotIn("the", tokens)
        self.assertNotIn("were", tokens)

    def test_self_retrieval_sanity(self):
        report = evaluate(self.retriever, top_k=5)
        self.assertEqual(report["recall@5"], 1.0)
        self.assertEqual(report["mrr"], 1.0)

    def test_same_domain_retrieval_beats_random(self):
        report = evaluate_domain(self.retriever, top_k=5)
        self.assertGreater(report["same_domain_precision@k"], report["random_precision@k"])
        self.assertGreater(report["same_domain_hit@k"], report["random_hit@k"])

    def test_keyword_retrieval_beats_random(self):
        report = evaluate_keyword(self.retriever, top_k=5)
        self.assertGreater(report["same_domain_precision@k"], report["random_precision@k"])
        self.assertGreater(report["same_domain_hit@k"], report["random_hit@k"])

    def test_prompt_context_contains_citations(self):
        results = self.retriever.search("housing policy and rent", top_k=2)
        self.assertTrue(results)
        context = build_prompt_context(results, max_chars=200)
        self.assertIn(results[0].passage.citation, context)
        self.assertEqual(len(format_references(results)), len(results))


if __name__ == "__main__":
    unittest.main()
