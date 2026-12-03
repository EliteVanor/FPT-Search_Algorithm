# Vietnamese Medical Article Search

Keyword search over 2,816 Vietnamese medical articles from [MSD Manuals](https://www.msdmanuals.com/vi/professional) (professional edition). It segments Vietnamese queries into words with VnCoreNLP, ranks articles with a TF-IDF keyword-coverage heuristic, and includes an offline benchmark for ranking quality and latency.

This is the public version of the search prototype I built during my 2024 AI engineering internship at FPT. Every number below is measured in this repo, against public baselines, and can be reproduced with one command.

> **About this version:** the original 2024 prototype is kept in [`legacy/cur.py`](legacy/cur.py). The package, the inverted index and the benchmark in this repo are a 2026 rebuild, written with AI coding assistance (Claude Code) and directed and reviewed by me. In 2024 the prototype performed about the same as the original-method results below: the "linear scan (original)" latency rows and the "VnCoreNLP + POS filter (pipeline)" quality rows, which re-measure its method in 2026.

## Results at a glance

| What | Result |
|---|---|
| Latency: inverted index vs the original full scan (same scores) | **97.8% lower** on article bodies (29.3 ms to 0.66 ms per query, 45x faster) and **94.7% lower** on headings (2.1 ms to 0.11 ms, 19x) |
| Ranking quality: VnCoreNLP word segmentation vs plain syllables (article bodies) | MRR 0.709 to **0.751** (+6%), Recall@1 0.596 to **0.646** (+8%) |
| Ranking quality: heuristic vs BM25 (article bodies) | BM25 wins on top-1 (Recall@1 0.737 vs 0.639). The heuristic wins on Recall@10 (0.927 vs 0.908) |

Measured on 2,816 known-item queries (see [Evaluation](#evaluation)). Full output: [`results/results.md`](results/results.md).

## How it works

```mermaid
flowchart LR
    Q["Query text<br/>'huyết áp cao'"] --> N["Normalize<br/>lowercase, tone marks,<br/>synonyms"]
    N --> S["Segment + POS tag<br/>VnCoreNLP"]
    S --> F["Filter keywords<br/>POS whitelist, stopwords"]
    F --> R["Rank<br/>coverage heuristic or BM25"]
    I[("Inverted index<br/>word to (article, count)")] --> R
    C[("Corpus snapshot<br/>2,816 articles,<br/>segmented bags of words")] --> I
    R --> T["Top-k articles"]
```

1. **Normalize.** Lowercase the query, unify Vietnamese tone-mark placement to the corpus style (`tủy` to `tuỷ`), and rewrite known synonyms (`huyết áp cao` to `tăng huyết áp`).
2. **Segment.** Vietnamese separates syllables with spaces, but a word often has several syllables (`huyết áp` means blood pressure). VnCoreNLP joins them into words (`huyết_áp`) and tags each word's part of speech.
3. **Filter.** Keep nouns, verbs, proper nouns, pronouns and adjectives. Drop domain stopwords such as `thông_tin` (information).
4. **Rank.** Look up only the postings of the query keywords in the inverted index, and score each matching article.

### The ranking heuristic

```
score(d) = Σ_q  c_q · tf(q, d) · idf(q)  ×  m(d)² / |Q|
```

- `c_q` is how many times keyword `q` appears in the query.
- `tf(q, d)` is the count of `q` in article `d`, divided by the article's length.
- `idf(q) = log10(N / df(q))`, where `df(q)` is the number of articles that contain `q`.
- `m(d)` is the number of distinct query keywords that `d` contains. `|Q|` is the number of distinct query keywords.

The `m(d)² / |Q|` factor rewards coverage. An article that contains every query keyword once beats an article that repeats one keyword many times.

## Quick start

Requires Python 3.10+. Java 8+ is optional: with it, queries are segmented by VnCoreNLP (bundled in `vncorenlp/`). Without it, a pure-Python dictionary segmenter is used.

```bash
git clone https://github.com/EliteVanor/FPT-Search_Algorithm.git
```

```bash
cd FPT-Search_Algorithm && pip install -e ".[dev]"
```

Search:

```bash
python -m vnsearch search "đau thắt lưng do thoát vị đĩa đệm" -k 3
```

```
Query: "đau thắt lưng do thoát vị đĩa đệm"  keywords: {'đau': 1, 'thắt_lưng': 1, 'thoát_vị': 1, 'đĩa_đệm': 1}
  1. 3.5037  thoát vị nhân tủy thắt lưng
  2. 0.8162  thoát vị nhân tủy cổ
  3. 0.5760  đánh giá đau cột sống cổ cột sống thắt lưng
```

Options: `--field heading|body` (default `heading`), `--ranker coverage|bm25`, `--segmenter auto|vncorenlp|vocab|syllable`. You can pass several queries in one call, so VnCoreNLP starts only once.

Run the tests and the benchmark:

```bash
pytest
```

```bash
python -m vnsearch benchmark
```

The benchmark takes about 5 minutes, most of it in the deliberately slow linear-scan baseline. It writes `results/results.json` and `results/results.md`.

## Evaluation

### Method: known-item search

There are no human relevance labels for this corpus. So the benchmark uses **known-item search**: each article's title becomes a query, and that article is the one correct answer. The titles come from the article URLs and are segmented once with VnCoreNLP. The output is cached in `data/eval_queries.jsonl`, so the benchmark runs without Java.

Metrics:

- **MRR** (mean reciprocal rank): the average of 1 / rank of the correct article.
- **Recall@k**: the share of queries with the correct article in the top k.
- **nDCG@10**: like Recall@10, but a hit at rank 1 counts more than a hit at rank 10.
- **No match**: the share of queries where the correct article contains none of the keywords.

When several articles have the same score, the rank of the correct article is averaged over all tie orders. This way, ties are neither rewarded nor punished.

### Ranking quality

| Field | Ranker | MRR | Recall@1 | Recall@10 | nDCG@10 |
|---|---|---|---|---|---|
| heading | coverage heuristic | 0.972 | 0.957 | 0.990 | 0.977 |
| heading | BM25 | 0.972 | 0.957 | 0.990 | 0.977 |
| body | coverage heuristic | 0.746 | 0.639 | 0.927 | 0.788 |
| body | BM25 | 0.802 | 0.737 | 0.908 | 0.825 |

The **body** rows are the meaningful test. An article's headings usually contain its title, so title queries against headings are close to a lookup, and both rankers score about 0.97. Against article bodies, BM25 puts the correct article first more often. The heuristic gets it into the top 10 more often, because its coverage factor favors articles that contain all of the keywords.

### Query processing

Same ranker (coverage heuristic) and same queries. Only the query and index processing changes.

| Field | Query processing | MRR | Recall@1 | Recall@10 |
|---|---|---|---|---|
| body | syllables, no segmentation | 0.709 | 0.596 | 0.909 |
| body | dictionary longest-match | 0.750 | 0.644 | 0.929 |
| body | VnCoreNLP, no POS filter | 0.751 | 0.646 | 0.929 |
| body | VnCoreNLP + POS filter (default) | 0.746 | 0.639 | 0.927 |

- Word segmentation helps: MRR rises from 0.709 to 0.751 when queries and articles use words instead of syllables.
- A simple dictionary longest-match segmenter gets almost the same result as VnCoreNLP on these short titles. VnCoreNLP should matter more on longer, free-form queries, but this benchmark doesn't test that.
- The POS filter costs about 0.005 MRR here. It exists to remove noise words from long, conversational queries. Titles have almost no noise words, so here it only removes a few useful ones.

### Latency

Time to score and return the top 10, per query. Segmentation is excluded. The best of 3 runs per query, over 2,812 non-empty queries.

| Field | Method | Mean | p50 | p95 |
|---|---|---|---|---|
| heading | linear scan (original) | 2.083 ms | 2.084 ms | 2.457 ms |
| heading | inverted index | 0.110 ms | 0.070 ms | 0.354 ms |
| body | linear scan (original) | 29.339 ms | 29.326 ms | 34.639 ms |
| body | inverted index | 0.655 ms | 0.660 ms | 1.342 ms |

The linear scan visits every word of every article for each query, the way the original prototype did. The inverted index visits only the articles that contain a query keyword. A test checks that both methods give identical scores.

VnCoreNLP segmentation is the slowest step in an interactive search. Starting the JVM and loading the models takes about 3 to 5 s per call. A batch of queries pays this cost once: all 2,816 titles take about 7 s.

### Limitations

- **Known-item queries are easier than real queries.** Titles are short, clean and written by the same authors as the articles. Real users write longer queries, with typos and lay terms. Treat the absolute numbers as an upper bound, and use them to compare methods.
- **The corpus is a snapshot of bags of words.** The raw article text and the crawler are not in this repo. The body vocabulary was already reduced to 3,287 words when the snapshot was made.
- **Latency was measured in Python on one machine**, with the whole index in memory. It shows the relative cost of the two methods, not production latency.

## What changed from the 2024 prototype

These changes were made in the 2026 rebuild, with AI coding assistance. The original script is kept in [`legacy/cur.py`](legacy/cur.py) for reference.

| Prototype | Now |
|---|---|
| Scanned every word of every article for each query | Inverted index: about 19 to 45x faster, with identical scores |
| TF from headings, IDF from bodies. A heading word missing from the body vocabulary got IDF 0 | TF and IDF from the same field |
| Keyword counts accumulated across queries in one run, so later queries were scored with earlier queries' keywords | Each query is processed on its own |
| Query and model path were hardcoded (`/Users/DeLL/...`) | CLI with options. VnCoreNLP is bundled and optional |
| No evaluation | Known-item benchmark, BM25 baseline, unit tests |

## Project layout

```
src/vnsearch/
  text.py        normalization, segmenters (VnCoreNLP, dictionary, syllable), keyword filter
  corpus.py      loads the corpus snapshot
  index.py       inverted index and IDF
  rank.py        coverage heuristic (index and linear scan), BM25
  evaluate.py    known-item queries, metrics, latency timing
  benchmark.py   runs all experiments and writes results/
  cli.py         command line
data/            corpus snapshot (segmented bags of words) and cached eval queries
vncorenlp/       VnCoreNLP 1.2 jar and models
results/         benchmark output
legacy/          original prototype script and its output
tests/
```

## Contributors

- **Khoi Bui** ([@EliteVanor](https://github.com/EliteVanor))
- **Duc Anh Nguyen**

Both contributors worked across the whole project: data collection, Vietnamese text processing, the ranking heuristic and evaluation.

## Data and credits

- Articles: [MSD Manuals, professional edition (Vietnamese)](https://www.msdmanuals.com/vi/professional). The content belongs to Merck & Co. This repo stores only word counts, for research and education.
- Word segmentation and POS tagging: [VnCoreNLP](https://github.com/vncorenlp/VnCoreNLP) (Vu et al., 2018).
