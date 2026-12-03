"""Rankers.

All rankers take a query as {keyword: count} and return scores only for
documents that match at least one keyword.

KeywordCoverageRanker is the heuristic from the original prototype:

    score(d) = sum_q  c_q * tf(q, d) * idf(q)   *   m(d)^2 / |Q|

    c_q    = times keyword q appears in the query
    tf     = count of q in d / length of d (same field)
    idf    = log10(N / df(q)) (same field)
    m(d)   = number of distinct query keywords found in d
    |Q|    = number of distinct query keywords

The m(d)^2 / |Q| factor rewards documents that cover more of the query, so a
document that matches every keyword once beats one that repeats a single
keyword many times.
"""

from __future__ import annotations

import heapq
import math
from typing import Protocol, Sequence

from .corpus import Document
from .index import InvertedIndex

Query = dict[str, int]


class Ranker(Protocol):
    name: str

    def score_all(self, query: Query) -> dict[int, float]: ...


def top_k(scores: dict[int, float], k: int) -> list[tuple[int, float]]:
    """Highest scores first. Ties break by lower doc id, for stable output."""
    return heapq.nsmallest(k, scores.items(), key=lambda kv: (-kv[1], kv[0]))


def _coverage_score(weighted_sum: float, matched: int, n_keywords: int) -> float:
    return weighted_sum * matched * matched / n_keywords


class KeywordCoverageRanker:
    """The prototype heuristic, computed with an inverted index."""

    name = "coverage-index"

    def __init__(self, index: InvertedIndex):
        self.index = index

    def score_all(self, query: Query) -> dict[int, float]:
        if not query:
            return {}
        sums: dict[int, float] = {}
        matched: dict[int, int] = {}
        doc_len = self.index.doc_len
        for word, qcount in query.items():
            postings = self.index.postings.get(word)
            if not postings:
                continue
            w = qcount * self.index.idf(word)
            for doc_id, count in postings:
                sums[doc_id] = sums.get(doc_id, 0.0) + w * count / doc_len[doc_id]
                matched[doc_id] = matched.get(doc_id, 0) + 1
        n = len(query)
        return {d: _coverage_score(s, matched[d], n) for d, s in sums.items()}


class LinearScanCoverageRanker:
    """The same heuristic, computed the way the prototype did it.

    It visits every word of every document and checks whether the query
    contains it. Kept as the latency baseline. Scores must equal
    KeywordCoverageRanker's (a test checks this).
    """

    name = "coverage-linear-scan"

    def __init__(self, docs: Sequence[Document], index: InvertedIndex):
        self.bags = [(d.doc_id, d.fields[index.field_name]) for d in docs]
        self.index = index  # used only for idf, which the prototype precomputed

    def score_all(self, query: Query) -> dict[int, float]:
        if not query:
            return {}
        idf = {w: self.index.idf(w) for w in query}
        n = len(query)
        scores: dict[int, float] = {}
        for doc_id, bag in self.bags:
            length = self.index.doc_len[doc_id]
            total, matched = 0.0, 0
            for word, count in bag.items():
                qcount = query.get(word)
                if qcount is not None:
                    total += qcount * idf[word] * count / length
                    matched += 1
            if matched:
                scores[doc_id] = _coverage_score(total, matched, n)
        return scores


class BM25Ranker:
    """Okapi BM25, the standard lexical ranking baseline."""

    name = "bm25"

    def __init__(self, index: InvertedIndex, k1: float = 1.2, b: float = 0.75):
        self.index, self.k1, self.b = index, k1, b
        self.avgdl = index.avg_doc_len or 1.0

    def idf(self, word: str) -> float:
        n, df = self.index.n_docs, self.index.df(word)
        return math.log((n - df + 0.5) / (df + 0.5) + 1.0)

    def score_all(self, query: Query) -> dict[int, float]:
        scores: dict[int, float] = {}
        k1, b, avgdl, doc_len = self.k1, self.b, self.avgdl, self.index.doc_len
        for word, qcount in query.items():
            postings = self.index.postings.get(word)
            if not postings:
                continue
            idf = self.idf(word) * qcount
            for doc_id, tf in postings:
                norm = k1 * (1 - b + b * doc_len[doc_id] / avgdl)
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf * (k1 + 1) / (tf + norm)
        return scores


def search(ranker: Ranker, query: Query, k: int = 10) -> list[tuple[int, float]]:
    return top_k(ranker.score_all(query), k)
