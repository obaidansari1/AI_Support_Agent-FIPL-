from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .knowledge_base import Document, KnowledgeBase, tokenize

ERROR_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+){1,4}\b")


class HybridRetriever:
    """Weighted RRF over BM25 and MiniLM cosine retrieval.

    Exact error/config matches are deterministic high-precision evidence, while
    semantic rank handles vocabulary mismatch. Lexical-only operation remains a
    deliberate fallback when embeddings are unavailable.
    """
    def __init__(self, kb: KnowledgeBase, embedding_model: str, retrieval_mode: str = "hybrid", cache_dir: str | None = None,
                 bm25_weight: float = 1.0, semantic_weight: float = .8):
        self.kb, self.retrieval_mode = kb, retrieval_mode
        self.bm25_weight, self.semantic_weight = bm25_weight, semantic_weight
        self.tokens = [tokenize(d.text) for d in kb.documents]
        self.bm25 = BM25Okapi(self.tokens)
        self.encoder = self.embeddings = None
        try:
            from sentence_transformers import SentenceTransformer
            model_path = cache_dir if cache_dir and Path(cache_dir).exists() else embedding_model
            self.encoder = SentenceTransformer(model_path, device="cpu", local_files_only=True)
            self.embeddings = self.encoder.encode([d.text for d in kb.documents], normalize_embeddings=True, show_progress_bar=False)
        except Exception:
            self.encoder = self.embeddings = None

    @staticmethod
    def _ranks(scores: list[float]) -> list[int]:
        ranks = [0] * len(scores)
        for rank, index in enumerate(sorted(range(len(scores)), key=lambda i: scores[i], reverse=True), 1):
            ranks[index] = rank
        return ranks

    def search(self, query: str, top_k: int = 5, module_hint: str | None = None) -> list[tuple[Document, float]]:
        terms = set(tokenize(query)); codes = set(ERROR_RE.findall(query.upper())); upper_query = query.upper()
        bm = self.bm25.get_scores(list(terms)).tolist(); bm_rank = self._ranks(bm)
        semantic = None
        if self.encoder is not None and self.retrieval_mode == "hybrid":
            qv = self.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
            semantic = np.dot(self.embeddings, qv).tolist(); semantic_rank = self._ranks(semantic)
        scores, details = [], []
        for i, doc in enumerate(self.kb.documents):
            code_match = bool(codes & set(doc.error_codes or []))
            config_match = any(key and key.upper() in upper_query for key in (doc.config_keys or []))
            score = self.bm25_weight / (60 + bm_rank[i])
            if semantic is not None: score += self.semantic_weight / (60 + semantic_rank[i])
            score += .080 if code_match else 0
            score += .045 if config_match else 0
            overlap = len(terms & set(self.tokens[i])) / max(1, len(terms))
            contextual = overlap + (max(0.0, semantic[i]) if semantic is not None else 0.0) * .35
            details.append((code_match, config_match, contextual)); scores.append(score)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        # Always preserve exact structured evidence; it cannot be displaced by
        # broad semantic similarity. The rest is weighted-RRF ranked.
        selected = [i for i in order if details[i][0] or details[i][1]][:top_k]
        selected += [i for i in order if i not in selected][:max(0, top_k-len(selected))]
        # A confident independently classified module makes its support note
        # contextual evidence. Preserve it without replacing exact identifiers.
        if module_hint and module_hint != "other" and not any(self.kb.documents[i].source_type == "module_note" and self.kb.documents[i].module == module_hint for i in selected):
            note = next((i for i, d in enumerate(self.kb.documents) if d.source_type == "module_note" and d.module == module_hint), None)
            replace = next((pos for pos in range(len(selected) - 1, -1, -1) if not details[selected[pos]][0] and not details[selected[pos]][1]), None)
            if note is not None and replace is not None: selected[replace] = note
        result = []
        for i in selected:
            code_match, config_match, contextual = details[i]
            relevance = min(1.0, contextual * 1.45 + (.45 if code_match else 0) + (.25 if config_match else 0))
            if doc.source_type == "module_note" and doc.module == module_hint: relevance = max(relevance, .30)
            result.append((self.kb.documents[i], round(relevance, 4)))
        return result
