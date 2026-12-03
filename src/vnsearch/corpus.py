"""Load the committed corpus snapshot.

The snapshot holds 2,816 Vietnamese articles from MSD Manuals (professional
edition). Each article is stored as bags of words, already segmented with
VnCoreNLP: one bag for the body (data/mim.txt) and one for the headings
(data/mim_heading.txt). The raw article text is not in the repo.

File format, repeated per article:
    <url>
    <number of distinct words>
    <word>
    <count>
    ...
"""

from __future__ import annotations

import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .text import REPO_ROOT

DATA_DIR = REPO_ROOT / "data"
FIELDS = ("heading", "body")


@dataclass
class Document:
    doc_id: int
    url: str
    fields: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def title(self) -> str:
        """Article title recovered from the URL slug."""
        slug = urllib.parse.unquote(self.url.rstrip("/").rsplit("/", 1)[-1])
        return slug.replace("-", " ")


def read_bags(path: Path) -> Iterator[tuple[str, dict[str, int]]]:
    with open(path, encoding="utf-8") as f:
        lines = iter(f.read().splitlines())
    for url in lines:
        if not url:
            break
        n = int(next(lines))
        bag: dict[str, int] = {}
        for _ in range(n):
            word = next(lines)
            bag[word] = bag.get(word, 0) + int(next(lines))
        yield url, bag


def syllable_bag(bag: dict[str, int]) -> dict[str, int]:
    """Split segmented words back into syllables ("huyết_áp" -> "huyết", "áp").

    Used to build the no-segmentation baseline.
    """
    out: dict[str, int] = {}
    for word, count in bag.items():
        for syl in word.split("_"):
            if syl:
                out[syl] = out.get(syl, 0) + count
    return out


def to_syllable_corpus(docs: list[Document]) -> list[Document]:
    return [
        Document(d.doc_id, d.url, {f: syllable_bag(b) for f, b in d.fields.items()})
        for d in docs
    ]


def load_corpus(data_dir: Path = DATA_DIR) -> list[Document]:
    """Join body and heading bags by URL. Body order defines doc ids."""
    docs: list[Document] = []
    by_url: dict[str, Document] = {}
    for url, bag in read_bags(data_dir / "mim.txt"):
        doc = Document(len(docs), url, {"body": bag, "heading": {}})
        docs.append(doc)
        by_url[url] = doc
    for url, bag in read_bags(data_dir / "mim_heading.txt"):
        doc = by_url.get(url)
        # One URL appears twice in the heading file. Keep the first entry.
        if doc is not None and not doc.fields["heading"]:
            doc.fields["heading"] = bag
    return docs
