"""Local docs retrieval for the researcher (BM25 over markdown/text files).

Point ``CREW_DOCS_DIR`` at a folder of ``.md``/``.txt`` files. Files are split
into paragraph chunks, and the researcher gets the top passages for the task
with ``path#chunk`` citations, so its notes are grounded in your own docs.
Pure Python, no index to build ahead of time.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "be", "it",
    "this", "that", "with", "as", "by", "at", "from", "how", "what", "why", "explain",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass(frozen=True)
class Passage:
    source: str
    chunk: int
    text: str
    score: float = 0.0
    label: str | None = None  # overrides the default path#chunk citation (e.g. a URL)

    @property
    def cite(self) -> str:
        return self.label or f"{self.source}#{self.chunk}"


class DocsIndex:
    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75):
        self.passages = passages
        self.k1, self.b = k1, b
        self._tf = [Counter(tokenize(p.text)) for p in passages]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if passages else 0.0
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(passages)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    @classmethod
    def from_dir(cls, root: str | Path, max_chunk_chars: int = 1200) -> "DocsIndex":
        root = Path(root)
        passages = []
        for path in sorted(p for p in root.rglob("*") if p.suffix.lower() in {".md", ".txt"} and p.is_file()):
            rel = path.relative_to(root).as_posix()
            text = path.read_text(errors="replace")
            chunks = [c.strip() for c in re.split(r"\n\s*\n", text) if c.strip()]
            for i, chunk in enumerate(chunks):
                passages.append(Passage(rel, i, chunk[:max_chunk_chars]))
        return cls(passages)

    def search(self, query: str, k: int = 4) -> list[Passage]:
        q = set(tokenize(query))
        scored = []
        for p, tf, ln in zip(self.passages, self._tf, self._len):
            s = 0.0
            for t in q & tf.keys():
                f = tf[t]
                s += self._idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self._avg))
            if s > 0:
                scored.append(Passage(p.source, p.chunk, p.text, s))
        scored.sort(key=lambda p: (-p.score, p.source, p.chunk))
        return scored[:k]


def format_passages(passages: list[Passage]) -> str:
    return "\n\n".join(f"[{p.cite}]\n{p.text}" for p in passages)
