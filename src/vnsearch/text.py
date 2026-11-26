"""Query text processing: normalization, word segmentation and keyword filtering.

Vietnamese writes one syllable per space-separated unit, but a word is often
two or more syllables ("huyết áp" = blood pressure). The corpus stores words
in VnCoreNLP format, with syllables joined by "_" ("huyết_áp"). A query must
be segmented the same way, or its keywords never match the index.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
VNCORENLP_DIR = REPO_ROOT / "vncorenlp"

# Phrase rewrites applied to raw text before segmentation (from the prototype).
PHRASE_SYNONYMS = {
    "huyết áp cao": "tăng huyết áp",
    "huyết áp thấp": "giảm huyết áp",
}
# Word rewrites applied after segmentation (from the prototype).
WORD_SYNONYMS = {"đái_tháo_đường": "tiểu_đường"}

# VnCoreNLP POS tags kept as keywords: noun, verb, proper noun, pronoun, adjective.
KEEP_POS = frozenset({"N", "V", "Np", "P", "A"})
# Words that carry no search intent in this domain (from the prototype).
STOPWORDS = frozenset(
    {"tài_liệu", "tham_khảo", "thông_tin", "thêm", "sự", "chung", "điểm", "chính"}
)

# The corpus uses the "old" tone placement for open oa/oe/uy syllables
# ("tuỷ", "hoà"), which is also what VnCoreNLP outputs. Map the new style to it.
_TONE_FIX = {
    "òa": "oà", "óa": "oá", "ỏa": "oả", "õa": "oã", "ọa": "oạ",
    "òe": "oè", "óe": "oé", "ỏe": "oẻ", "õe": "oẽ", "ọe": "oẹ",
    "ùy": "uỳ", "úy": "uý", "ủy": "uỷ", "ũy": "uỹ", "ụy": "uỵ",
}
_TONE_RE = re.compile("(" + "|".join(_TONE_FIX) + r")(?![\w])")


@dataclass(frozen=True)
class Token:
    word: str
    pos: str | None = None  # None when the segmenter has no POS tagger


def normalize(text: str) -> str:
    """Lowercase, NFC-normalize, unify tone placement and apply phrase synonyms."""
    text = unicodedata.normalize("NFC", text).lower()
    text = _TONE_RE.sub(lambda m: _TONE_FIX[m.group(1)], text)
    text = re.sub(r"\s+", " ", text).strip()
    for phrase, replacement in PHRASE_SYNONYMS.items():
        text = text.replace(phrase, replacement)
    return text


def keywords(tokens: Iterable[Token]) -> dict[str, int]:
    """Filter tokens to search keywords and count them.

    The count matters: the ranker weights a keyword by how often the query
    repeats it.
    """
    counts: dict[str, int] = {}
    for tok in tokens:
        if tok.pos is not None and tok.pos not in KEEP_POS:
            continue
        if not any(ch.isalnum() for ch in tok.word):
            continue  # punctuation
        if tok.word in STOPWORDS:
            continue
        if tok.word == "bị" and tok.pos in (None, "V"):
            continue  # passive marker, almost never the topic of a query
        word = WORD_SYNONYMS.get(tok.word, tok.word)
        counts[word] = counts.get(word, 0) + 1
    return counts


class Segmenter(Protocol):
    name: str

    def segment(self, texts: Sequence[str]) -> list[list[Token]]:
        """Segment already-normalized texts, one token list per text."""
        ...


class SyllableSegmenter:
    """Baseline: treat every space-separated syllable as a word. No POS."""

    name = "syllable"

    def segment(self, texts: Sequence[str]) -> list[list[Token]]:
        return [[Token(s) for s in re.findall(r"\w+", t)] for t in texts]


class VocabSegmenter:
    """Greedy longest-match segmentation against a known vocabulary. No POS.

    A pure-Python fallback for machines without Java. It can only form words
    the vocabulary already contains, so it misses unseen compounds.
    """

    name = "vocab"

    def __init__(self, vocabulary: Iterable[str], max_syllables: int = 4):
        self.vocab = set(vocabulary)
        self.max_syllables = max_syllables

    def segment(self, texts: Sequence[str]) -> list[list[Token]]:
        out = []
        for text in texts:
            syll = re.findall(r"\w+", text)
            tokens, i = [], 0
            while i < len(syll):
                for n in range(min(self.max_syllables, len(syll) - i), 0, -1):
                    cand = "_".join(syll[i : i + n])
                    if n == 1 or cand in self.vocab:
                        tokens.append(Token(cand))
                        i += n
                        break
            out.append(tokens)
        return out


class VnCoreNLPSegmenter:
    """Word segmentation + POS tagging with the bundled VnCoreNLP jar.

    Calls the jar's command-line mode once per batch, so the ~5 s JVM and
    model start-up cost is paid once, not per query.
    """

    name = "vncorenlp"
    _SEP = "zzsepzz"  # sentinel line so output blocks map back to inputs

    def __init__(self, home: Path = VNCORENLP_DIR, max_heap: str = "2g"):
        self.home = Path(home)
        self.jar = self.home / "VnCoreNLP-1.2.jar"
        self.max_heap = max_heap

    @staticmethod
    def available(home: Path = VNCORENLP_DIR) -> bool:
        return shutil.which("java") is not None and (Path(home) / "VnCoreNLP-1.2.jar").exists()

    def segment(self, texts: Sequence[str]) -> list[list[Token]]:
        if not texts:
            return []
        with tempfile.TemporaryDirectory() as tmp:
            fin, fout = Path(tmp) / "in.txt", Path(tmp) / "out.txt"
            # The sentinel goes on its own line between inputs. VnCoreNLP may
            # split one input into several sentences, so we split on the
            # sentinel, not on sentence boundaries.
            body = f"\n{self._SEP}\n".join(t.replace("\n", " ") or "." for t in texts)
            fin.write_text(body + "\n", encoding="utf-8")
            cmd = [
                "java", f"-Xmx{self.max_heap}", "-jar", str(self.jar),
                "-fin", str(fin), "-fout", str(fout), "-annotators", "wseg,pos",
            ]
            # The jar looks for models/ relative to the working directory.
            subprocess.run(cmd, cwd=self.home, check=True, capture_output=True,
                           env={**os.environ, "JAVA_TOOL_OPTIONS": ""})
            lines = fout.read_text(encoding="utf-8").splitlines()

        groups: list[list[Token]] = [[]]
        for line in lines:
            cols = line.split("\t")
            if len(cols) < 3:
                continue  # blank line between sentences
            word, pos = cols[1], cols[2]
            if word == self._SEP:
                groups.append([])
            else:
                groups[-1].append(Token(word, pos))
        if len(groups) != len(texts):
            raise RuntimeError(
                f"VnCoreNLP returned {len(groups)} groups for {len(texts)} inputs"
            )
        return groups


def default_segmenter(vocabulary: Iterable[str] | None = None) -> Segmenter:
    """VnCoreNLP when Java is installed, else the vocabulary fallback."""
    if VnCoreNLPSegmenter.available():
        return VnCoreNLPSegmenter()
    if vocabulary is None:
        raise RuntimeError("Java not found and no vocabulary given for the fallback segmenter")
    return VocabSegmenter(vocabulary)


def process_queries(texts: Sequence[str], segmenter: Segmenter) -> list[dict[str, int]]:
    """Full query pipeline: normalize, segment, filter, count."""
    normalized = [normalize(t) for t in texts]
    return [keywords(toks) for toks in segmenter.segment(normalized)]
