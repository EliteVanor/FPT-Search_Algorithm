"""Offline evaluation: relevance (known-item search) and latency.

Known-item search: each article's title becomes a query, and that article is
the one correct answer. No human labels are needed. The method has limits,
which the README lists: titles are short and clean, and the title words also
appear in the article's headings, so absolute scores run high. The numbers are
most useful for comparing rankers and segmenters against each other.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .corpus import DATA_DIR, Document
from .rank import Query, Ranker, top_k
from .text import Token, keywords, normalize

EVAL_QUERIES = DATA_DIR / "eval_queries.jsonl"


@dataclass
class KnownItemQuery:
    doc_id: int
    title: str
    tokens: list[Token]  # VnCoreNLP output for the normalized title


def build_eval_queries(docs: Sequence[Document], segmenter, path: Path = EVAL_QUERIES) -> int:
    """Segment every title once with VnCoreNLP and cache the result.

    Caching lets the evaluation run on machines without Java.
    """
    titles = [normalize(d.title) for d in docs]
    segmented = segmenter.segment(titles)
    with open(path, "w", encoding="utf-8") as f:
        for doc, title, toks in zip(docs, titles, segmented):
            f.write(json.dumps({
                "doc_id": doc.doc_id, "url": doc.url, "title": title,
                "tokens": [[t.word, t.pos] for t in toks],
            }, ensure_ascii=False) + "\n")
    return len(docs)


def load_eval_queries(docs: Sequence[Document], path: Path = EVAL_QUERIES) -> list[KnownItemQuery]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if docs[r["doc_id"]].url != r["url"]:
                raise ValueError(f"{path} is out of date with the corpus (doc {r['doc_id']})")
            out.append(KnownItemQuery(r["doc_id"], r["title"], [Token(w, p) for w, p in r["tokens"]]))
    return out


def expected_rank(scores: dict[int, float], relevant: int) -> float | None:
    """Rank of the relevant doc, averaged over random tie-breaking.

    None means the relevant doc matched no keyword at all.
    """
    if relevant not in scores:
        return None
    s = scores[relevant]
    higher = sum(1 for v in scores.values() if v > s)
    ties = sum(1 for v in scores.values() if v == s) - 1
    return higher + 1 + ties / 2


@dataclass
class RelevanceResult:
    queries: int
    mrr: float
    recall_at_1: float
    recall_at_10: float
    ndcg_at_10: float
    no_match: float  # share of queries where the relevant doc matched nothing

    def as_dict(self) -> dict:
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in self.__dict__.items()}


def evaluate_relevance(ranker: Ranker, queries: Sequence[tuple[int, Query]]) -> RelevanceResult:
    rr = r1 = r10 = ndcg = miss = 0.0
    for relevant, query in queries:
        rank = expected_rank(ranker.score_all(query), relevant)
        if rank is None:
            miss += 1
            continue
        rr += 1 / rank
        r1 += rank <= 1
        r10 += rank <= 10
        if rank <= 10:
            ndcg += 1 / math.log2(rank + 1)
    n = len(queries) or 1
    return RelevanceResult(len(queries), rr / n, r1 / n, r10 / n, ndcg / n, miss / n)


def evaluate_latency(ranker: Ranker, queries: Sequence[Query], k: int = 10,
                     repeats: int = 3, clock: Callable[[], float] = time.perf_counter) -> dict:
    """Time score + top-k per query, in milliseconds. Segmentation excluded."""
    for q in queries[:50]:  # warm-up
        top_k(ranker.score_all(q), k)
    best: list[float] = [math.inf] * len(queries)
    for _ in range(repeats):
        for i, q in enumerate(queries):
            t0 = clock()
            top_k(ranker.score_all(q), k)
            best[i] = min(best[i], (clock() - t0) * 1000)
    best.sort()
    return {
        "queries": len(queries),
        "mean_ms": round(statistics.fmean(best), 4),
        "p50_ms": round(best[len(best) // 2], 4),
        "p95_ms": round(best[int(len(best) * 0.95) - 1], 4),
    }


def keyword_queries(queries: Sequence[KnownItemQuery], use_pos: bool = True) -> list[tuple[int, Query]]:
    """VnCoreNLP-segmented queries, filtered to keywords.

    Queries that end up empty stay in the list and count as misses, so every
    configuration is scored over the same set of queries.
    """
    if use_pos:
        return [(q.doc_id, keywords(q.tokens)) for q in queries]
    return [(q.doc_id, keywords(Token(t.word) for t in q.tokens)) for q in queries]
