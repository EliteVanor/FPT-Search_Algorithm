import math
import random

import pytest

from vnsearch.corpus import Document, load_corpus, read_bags, syllable_bag
from vnsearch.evaluate import RelevanceResult, evaluate_relevance, expected_rank
from vnsearch.index import InvertedIndex
from vnsearch.rank import BM25Ranker, KeywordCoverageRanker, LinearScanCoverageRanker, search, top_k
from vnsearch.text import (
    SyllableSegmenter, Token, VnCoreNLPSegmenter, VocabSegmenter, keywords, normalize,
)


def make_docs():
    bags = [
        {"huyết_áp": 3, "tăng": 1, "tim": 1},          # 0
        {"tiểu_đường": 2, "insulin": 2},              # 1
        {"huyết_áp": 1, "tiểu_đường": 1, "thận": 2},  # 2
        {"đĩa_đệm": 4, "cột_sống": 2},                # 3
    ]
    return [Document(i, f"https://x/{i}", {"heading": b, "body": b}) for i, b in enumerate(bags)]


# --- text processing ---------------------------------------------------------

def test_normalize_lowercases_and_applies_phrase_synonyms():
    assert normalize("  Huyết áp CAO  ") == "tăng huyết áp"
    assert normalize("huyết áp thấp") == "giảm huyết áp"


def test_normalize_unifies_tone_placement_to_corpus_style():
    assert normalize("tủy sống") == "tuỷ sống"
    assert normalize("hòa") == "hoà"
    assert normalize("hoàn toàn") == "hoàn toàn"  # closed syllables are unchanged


def test_keywords_filters_pos_stopwords_and_counts_repeats():
    toks = [Token("đau", "V"), Token("về", "E"), Token("thông_tin", "N"),
            Token("đau", "V"), Token("bị", "V"), Token(",", "CH")]
    assert keywords(toks) == {"đau": 2}


def test_keywords_maps_word_synonyms():
    assert keywords([Token("đái_tháo_đường", "N")]) == {"tiểu_đường": 1}


def test_keywords_without_pos_keeps_content_words():
    assert keywords([Token("đĩa_đệm"), Token("sự")]) == {"đĩa_đệm": 1}


def test_vocab_segmenter_prefers_longest_known_word():
    seg = VocabSegmenter({"huyết_áp", "tăng_huyết_áp", "cao"})
    assert [t.word for t in seg.segment(["tăng huyết áp cao"])[0]] == ["tăng_huyết_áp", "cao"]


def test_syllable_segmenter_splits_on_spaces():
    assert [t.word for t in SyllableSegmenter().segment(["đĩa đệm"])[0]] == ["đĩa", "đệm"]


@pytest.mark.skipif(not VnCoreNLPSegmenter.available(), reason="needs Java")
def test_vncorenlp_keeps_one_group_per_input():
    out = VnCoreNLPSegmenter().segment(["đau đầu. sốt cao", "đĩa đệm"])
    assert len(out) == 2
    assert "đĩa_đệm" in [t.word for t in out[1]]


# --- corpus and index --------------------------------------------------------

def test_read_bags_parses_format(tmp_path):
    p = tmp_path / "bags.txt"
    p.write_text("u1\n2\na\n3\nb\n1\nu2\n0\n", encoding="utf-8")
    assert list(read_bags(p)) == [("u1", {"a": 3, "b": 1}), ("u2", {})]


def test_syllable_bag_splits_compounds():
    assert syllable_bag({"huyết_áp": 2, "áp_lực": 1}) == {"huyết": 2, "áp": 3, "lực": 1}


def test_index_postings_lengths_and_idf():
    idx = InvertedIndex.build(make_docs(), "heading")
    assert idx.df("huyết_áp") == 2
    assert idx.doc_len[0] == 5
    assert idx.idf("huyết_áp") == pytest.approx(math.log10(4 / 2))
    assert idx.idf("unknown") == 0.0


# --- rankers -----------------------------------------------------------------

def test_coverage_score_matches_hand_computation():
    idx = InvertedIndex.build(make_docs(), "heading")
    q = {"huyết_áp": 1, "tiểu_đường": 1}
    scores = KeywordCoverageRanker(idx).score_all(q)
    idf = math.log10(2)  # both words have df = 2 of 4
    # doc 2 has both words: (1/4 + 1/4) * idf * 2^2 / 2
    assert scores[2] == pytest.approx((0.25 + 0.25) * idf * 4 / 2)
    # doc 0 has one word: 3/5 * idf * 1^2 / 2
    assert scores[0] == pytest.approx(0.6 * idf / 2)
    assert 3 not in scores  # no keyword match, no score


def test_coverage_rewards_matching_more_keywords():
    idx = InvertedIndex.build(make_docs(), "heading")
    hits = search(KeywordCoverageRanker(idx), {"huyết_áp": 1, "tiểu_đường": 1}, k=3)
    assert hits[0][0] == 2


def test_linear_scan_gives_identical_scores_on_real_corpus():
    docs = load_corpus()
    idx = InvertedIndex.build(docs, "body")
    fast, slow = KeywordCoverageRanker(idx), LinearScanCoverageRanker(docs, idx)
    vocab = sorted(idx.vocabulary)
    rng = random.Random(0)
    for _ in range(30):
        q = {w: rng.randint(1, 2) for w in rng.sample(vocab, rng.randint(1, 4))}
        a, b = fast.score_all(q), slow.score_all(q)
        assert a.keys() == b.keys()
        for d in a:
            assert a[d] == pytest.approx(b[d], rel=1e-12)


def test_bm25_prefers_rarer_term_and_handles_empty_query():
    idx = InvertedIndex.build(make_docs(), "heading")
    r = BM25Ranker(idx)
    assert r.idf("insulin") > r.idf("huyết_áp")
    assert r.score_all({}) == {}


def test_top_k_orders_by_score_then_doc_id():
    assert top_k({5: 1.0, 2: 3.0, 1: 1.0}, 2) == [(2, 3.0), (1, 1.0)]


# --- evaluation --------------------------------------------------------------

def test_expected_rank_averages_ties_and_detects_misses():
    scores = {0: 5.0, 1: 3.0, 2: 3.0, 3: 3.0}
    assert expected_rank(scores, 0) == 1
    assert expected_rank(scores, 2) == 3  # 1 higher, 2 ties -> 1 + 1 + 1
    assert expected_rank(scores, 9) is None


def test_evaluate_relevance_metrics():
    class Fixed:
        name = "fixed"

        def score_all(self, q):
            return {0: 2.0, 1: 1.0}

    res = evaluate_relevance(Fixed(), [(0, {"a": 1}), (1, {"a": 1}), (7, {"a": 1})])
    assert isinstance(res, RelevanceResult)
    assert res.mrr == pytest.approx((1 + 0.5 + 0) / 3)
    assert res.recall_at_1 == pytest.approx(1 / 3)
    assert res.no_match == pytest.approx(1 / 3)
    assert res.ndcg_at_10 == pytest.approx((1 + 1 / math.log2(3)) / 3)
