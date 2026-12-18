"""Schema-constrained generation for Hugging Face models.

``SchemaLogitsProcessor`` plugs into ``model.generate(logits_processor=...)``.
At every step it advances the schema automaton by the token just generated
(per batch row, incrementally) and sets the score of every token that would
break the schema to -inf. Token masks come from the same trie-walking
``TokenMasker`` as the n-gram demos, so they are cached per automaton state.

Needs the optional extra: ``pip install -e ".[hf]"``. Nothing here imports
torch until a processor is called.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .automaton import Automaton
from .tokens import TokenMasker


@dataclass
class Vocab:
    """Token id -> the text it adds, plus the end-of-sequence id."""

    tokens: list[str]
    eos: int

    def __len__(self) -> int:
        return len(self.tokens)


def vocab_from_tokenizer(tokenizer) -> Vocab:
    """Decode every id on its own to get the exact text each token contributes."""
    n = len(tokenizer)
    tokens = [tokenizer.decode([i]) for i in range(n)]
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("tokenizer has no eos_token_id; constrained generation needs one to stop")
    tokens[eos] = ""
    return Vocab(tokens, eos)


class SchemaLogitsProcessor:
    """Mask a causal LM's next-token scores to tokens that keep the output schema-valid.

    ``prompt_length`` is the number of prompt tokens in ``input_ids``; only
    tokens after it count as output. The end-of-sequence token is allowed
    only once the output is a complete document.
    """

    def __init__(self, automaton: Automaton, vocab: Vocab, prompt_length: int, cache_size: int = 4096):
        self.automaton = automaton
        self.vocab = vocab
        self.prompt_length = prompt_length
        self.masker = TokenMasker(automaton, vocab, cache_size=cache_size)
        self._rows: dict[int, tuple[int, frozenset]] = {}  # row -> (tokens consumed, states)

    def _states(self, row: int, ids: Sequence[int]) -> frozenset:
        seen, states = self._rows.get(row, (0, self.automaton.start()))
        generated = ids[self.prompt_length:]
        if seen > len(generated):  # a new generation reused this processor
            seen, states = 0, self.automaton.start()
        for t in generated[seen:]:
            if t != self.vocab.eos:
                states = self.masker.advance(states, self.vocab.tokens[t])
        self._rows[row] = (len(generated), states)
        return states

    def mask_for_ids(self, row: int, ids: Sequence[int]) -> np.ndarray:
        """Boolean mask over the vocabulary for one row of token ids (prompt included)."""
        return self.masker.mask(self._states(row, list(ids)))

    def __call__(self, input_ids, scores):
        import torch

        for row in range(input_ids.shape[0]):
            m = self.mask_for_ids(row, input_ids[row].tolist())
            if len(m) < scores.shape[1]:  # models often pad the vocabulary past the tokenizer
                m = np.concatenate([m, np.zeros(scores.shape[1] - len(m), dtype=bool)])
            allowed = torch.from_numpy(m[: scores.shape[1]]).to(scores.device)
            scores[row] = scores[row].masked_fill(~allowed, float("-inf"))
        return scores
