"""Command line: search, benchmark, build-queries."""

from __future__ import annotations

import argparse
import sys
import time

from .corpus import FIELDS, load_corpus
from .index import InvertedIndex
from .rank import BM25Ranker, KeywordCoverageRanker, search
from .text import SyllableSegmenter, VnCoreNLPSegmenter, VocabSegmenter, default_segmenter, process_queries


def _cmd_search(args: argparse.Namespace) -> int:
    docs = load_corpus()
    index = InvertedIndex.build(docs, args.field)
    if args.segmenter == "vncorenlp":
        seg = VnCoreNLPSegmenter()
    elif args.segmenter == "vocab":
        seg = VocabSegmenter(index.vocabulary)
    elif args.segmenter == "syllable":
        seg = SyllableSegmenter()
    else:
        seg = default_segmenter(index.vocabulary)
    ranker = KeywordCoverageRanker(index) if args.ranker == "coverage" else BM25Ranker(index)

    t0 = time.perf_counter()
    queries = process_queries(args.query, seg)
    t_seg = time.perf_counter() - t0
    for text, query in zip(args.query, queries):
        t1 = time.perf_counter()
        hits = search(ranker, query, args.k)
        ms = (time.perf_counter() - t1) * 1000
        print(f'\nQuery: "{text}"  keywords: {query}  ({len(hits)} hits, ranking {ms:.2f} ms)')
        for rank, (doc_id, score) in enumerate(hits, 1):
            print(f"{rank:>3}. {score:.4f}  {docs[doc_id].title}\n      {docs[doc_id].url}")
    print(f"\nSegmenter: {seg.name} ({t_seg:.2f} s for {len(args.query)} queries)", file=sys.stderr)
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from .benchmark import RESULTS_DIR, run

    res = run()
    print((RESULTS_DIR / "results.md").read_text(encoding="utf-8"))
    print(f"Wrote {RESULTS_DIR / 'results.json'} ({res['environment']['runtime_s']} s)", file=sys.stderr)
    return 0


def _cmd_build_queries(args: argparse.Namespace) -> int:
    from .evaluate import EVAL_QUERIES, build_eval_queries

    if not VnCoreNLPSegmenter.available():
        print("Java and vncorenlp/VnCoreNLP-1.2.jar are required.", file=sys.stderr)
        return 1
    n = build_eval_queries(load_corpus(), VnCoreNLPSegmenter())
    print(f"Wrote {n} queries to {EVAL_QUERIES}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vnsearch", description="Vietnamese medical article search")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search", help="search the corpus")
    s.add_argument("query", nargs="+", help="one or more queries")
    s.add_argument("-k", type=int, default=10, help="results per query (default 10)")
    s.add_argument("--field", choices=FIELDS, default="heading")
    s.add_argument("--ranker", choices=("coverage", "bm25"), default="coverage")
    s.add_argument("--segmenter", choices=("auto", "vncorenlp", "vocab", "syllable"), default="auto",
                   help="auto = VnCoreNLP if Java is installed, else dictionary longest-match")
    s.set_defaults(func=_cmd_search)

    b = sub.add_parser("benchmark", help="run relevance and latency experiments")
    b.set_defaults(func=_cmd_benchmark)

    q = sub.add_parser("build-queries", help="re-segment article titles into data/eval_queries.jsonl")
    q.set_defaults(func=_cmd_build_queries)

    args = p.parse_args(argv)
    return args.func(args)
