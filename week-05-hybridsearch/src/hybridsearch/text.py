"""Tokenisation shared by every retriever."""

from __future__ import annotations

import re

TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be but by for from has have i in is it its my of on or so that the this to was "
    "were will with after when what why how does do not no can any".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase words, keeping hyphenated codes such as ``xr-4821`` whole, minus stopwords."""
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]
