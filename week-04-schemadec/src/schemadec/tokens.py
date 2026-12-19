"""Token-level constrained decoding with a small BPE vocabulary.

Real LLMs emit multi-character tokens, and a token can span grammar
boundaries: `":"` closes a key, adds the colon and opens a string value in
one step. Character masks don't apply directly. With the automaton the
token mask is still simple: a token is allowed if stepping through all of
its characters leaves at least one live state. Masks are cached per state
set, as for characters.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from typing import Sequence

import numpy as np

from .automaton import Automaton
from .lm import ALPHABET, EOS, NGram


class BPE:
    """Byte-pair encoding over ``ALPHABET``: id 0..len(ALPHABET)-1 are single characters."""

    def __init__(self, merges: list[tuple[str, str]]):
        self.merges = merges
        self.rank = {pair: r for r, pair in enumerate(merges)}
        self.tokens = list(ALPHABET) + [a + b for a, b in merges]
        self.index = {t: i for i, t in enumerate(self.tokens)}
        self.eos = self.index[EOS]

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, text: str) -> list[int]:
        parts = [c for c in text if c in self.index]
        while len(parts) > 1:
            pairs = [(self.rank.get((parts[i], parts[i + 1]), None), i) for i in range(len(parts) - 1)]
            ranked = [(r, i) for r, i in pairs if r is not None]
            if not ranked:
                break
            r, _ = min(ranked)
            pair = self.merges[r]
            out, i = [], 0
            while i < len(parts):
                if i + 1 < len(parts) and (parts[i], parts[i + 1]) == pair:
                    out.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    out.append(parts[i])
                    i += 1
            parts = out
        return [self.index[p] for p in parts]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.tokens[i] for i in ids)


def train_bpe(texts: Sequence[str], merges: int = 200) -> BPE:
    """Learn ``merges`` merges from ``texts`` (documents never merge across the end-of-document mark)."""
    seqs = [[c for c in t if c in ALPHABET and c != EOS] for t in texts]
    learned: list[tuple[str, str]] = []
    for _ in range(merges):
        pairs = Counter((s[i], s[i + 1]) for s in seqs for i in range(len(s) - 1))
        if not pairs:
            break
        (a, b), n = pairs.most_common(1)[0]
        if n < 2:
            break
        learned.append((a, b))
        merged = a + b
        new = []
        for s in seqs:
            out, i = [], 0
            while i < len(s):
                if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                    out.append(merged)
                    i += 2
                else:
                    out.append(s[i])
                    i += 1
            new.append(out)
        seqs = new
    return BPE(learned)


class TokenNGram(NGram):
    def __init__(self, bpe: BPE, documents: Sequence[str], n: int = 4, k: float = 0.01):
        seqs = [[bpe.eos] + bpe.encode(d) + [bpe.eos] for d in documents]
        super().__init__(seqs, len(bpe), n, k)


class Trie:
    """Token strings as a character trie, so tokens sharing a prefix share automaton steps."""

    def __init__(self, tokens: Sequence[str], skip: set[int] = frozenset()):
        self.children: dict[str, Trie] = {}
        self.ids: list[int] = []
        for i, tok in enumerate(tokens):
            if i in skip or not tok:
                continue
            node = self
            for c in tok:
                node = node.children.setdefault(c, Trie(()))
            node.ids.append(i)


class TokenMasker:
    """Which tokens may come next, for an automaton state set (LRU-cached).

    With ``use_trie`` (the default) a cache miss walks the vocabulary trie
    depth-first and abandons a whole subtree as soon as its prefix dies, so
    the work is one automaton step per live trie node rather than one per
    character of every token. ``steps`` counts automaton steps taken.
    """

    def __init__(self, automaton: Automaton, bpe: BPE, cache_size: int = 4096, use_trie: bool = True):
        self.automaton, self.bpe = automaton, bpe
        self.cache_size = cache_size
        self._cache: OrderedDict = OrderedDict()
        self.hits = self.misses = 0
        self.steps = 0
        self.trie = Trie(bpe.tokens, skip={bpe.eos}) if use_trie else None
        self._table: dict[frozenset, np.ndarray] = {}
        self._next: dict[frozenset, dict[int, frozenset]] = {}

    def precompute(self, max_states: int = 100_000) -> int:
        """Build masks and token transitions for every reachable state set.

        Breadth-first from the start state, following every allowed token.
        The result is a table that ``mask`` and ``advance_id`` read before
        doing any automaton work, and that is never evicted, so decoding
        afterwards costs a dictionary lookup per token. Returns the number of
        state sets; raises if there are more than ``max_states`` (a schema
        with unbounded strings or numbers still has finitely many, but a
        large vocabulary over a big schema can be costly).
        """
        start = self.automaton.start()
        seen = {start}
        queue = deque([start])
        while queue:
            states = queue.popleft()
            m = self._table.get(states)
            if m is None:
                m = self._table[states] = self._compute(states)
            row = {}
            for t in np.flatnonzero(m).tolist():
                if t == self.bpe.eos:
                    continue
                nxt = row[t] = self.advance(states, self.bpe.tokens[t])
                if nxt not in seen:
                    if len(seen) >= max_states:
                        raise RuntimeError(f"more than {max_states} reachable state sets")
                    seen.add(nxt)
                    queue.append(nxt)
            self._next[states] = row
        return len(seen)

    @property
    def precomputed(self) -> int:
        return len(self._next)

    def advance_id(self, states: frozenset, token_id: int) -> frozenset:
        """``advance`` by token id, using the precomputed transition when there is one."""
        row = self._next.get(states)
        if row is not None and token_id in row:
            return row[token_id]
        return self.advance(states, self.bpe.tokens[token_id])

    def advance(self, states: frozenset, token: str) -> frozenset:
        for c in token:
            states = self.automaton.step(states, c)
            self.steps += 1
            if not states:
                break
        return states

    def _walk(self, node: Trie, states: frozenset, m: np.ndarray) -> None:
        for c, child in node.children.items():
            nxt = self.automaton.step(states, c)
            self.steps += 1
            if nxt:
                m[child.ids] = True
                self._walk(child, nxt, m)

    def _compute(self, states: frozenset) -> np.ndarray:
        m = np.zeros(len(self.bpe), dtype=bool)
        if self.trie is not None:
            self._walk(self.trie, states, m)
        else:
            for i, tok in enumerate(self.bpe.tokens):
                if i != self.bpe.eos and self.advance(states, tok):
                    m[i] = True
        m[self.bpe.eos] = self.automaton.complete(states)
        return m

    def mask(self, states: frozenset) -> np.ndarray:
        table = self._table.get(states)
        if table is not None:
            self.hits += 1
            return table
        if states in self._cache:
            self.hits += 1
            self._cache.move_to_end(states)
            return self._cache[states]
        self.misses += 1
        m = self._compute(states)
        if self.cache_size:
            self._cache[states] = m
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return m


def constrained_sample_tokens(lm: TokenNGram, masker: TokenMasker, rng: np.random.Generator,
                              max_tokens: int = 300) -> tuple[str, int]:
    """Masked sampling over tokens; returns (document, number of tokens generated)."""
    bpe = masker.bpe
    ids = [bpe.eos]
    states = masker.automaton.start()
    text = ""
    for step in range(max_tokens):
        m = masker.mask(states)
        p = np.where(m, lm.probs(ids), 0.0)
        p /= p.sum()
        t = int(rng.choice(len(p), p=p))
        if t == bpe.eos:
            return text, step
        tok = bpe.tokens[t]
        text += tok
        ids.append(t)
        states = masker.advance_id(states, t)
    raise RuntimeError(f"no complete document within {max_tokens} tokens")
