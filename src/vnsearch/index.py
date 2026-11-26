"""Inverted index over one field of the corpus."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from .corpus import Document


@dataclass
class InvertedIndex:
    """Maps each word to the documents that contain it.

    A query only touches the postings of its own keywords, so the work per
    query grows with the number of matching documents, not with corpus size.
    """

    field_name: str
    n_docs: int
    doc_len: list[int]  # total word count of the field, per document
    postings: dict[str, list[tuple[int, int]]] = field(default_factory=dict)

    @classmethod
    def build(cls, docs: Sequence[Document], field_name: str) -> "InvertedIndex":
        idx = cls(field_name, len(docs), [0] * len(docs))
        for doc in docs:
            bag = doc.fields[field_name]
            idx.doc_len[doc.doc_id] = sum(bag.values())
            for word, count in bag.items():
                idx.postings.setdefault(word, []).append((doc.doc_id, count))
        return idx

    def df(self, word: str) -> int:
        return len(self.postings.get(word, ()))

    def idf(self, word: str) -> float:
        """log10(N / df), as in the prototype. Computed from this field only."""
        df = self.df(word)
        return math.log10(self.n_docs / df) if df else 0.0

    @property
    def avg_doc_len(self) -> float:
        return sum(self.doc_len) / self.n_docs if self.n_docs else 0.0

    @property
    def vocabulary(self) -> set[str]:
        return set(self.postings)
