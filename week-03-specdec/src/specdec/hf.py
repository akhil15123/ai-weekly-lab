"""Neural models behind the same interface as the n-gram models.

Speculative decoding only needs ``probs(context)`` and, for the target, a
batched ``probs_batch(contexts)`` that counts as one forward pass.
``LogitsLM`` gives any next-token logits function that interface, and
``from_pretrained`` builds one from a Hugging Face causal LM, so a real pair
such as distilgpt2 (draft) -> gpt2 (target) drops into
``speculative_sample`` unchanged.

The Hugging Face part needs the optional extra: ``pip install -e ".[hf]"``.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .models import apply_temperature

LogitsFn = Callable[[Sequence[Sequence[int]]], np.ndarray]


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class LogitsLM:
    """Wrap ``logits_fn(contexts) -> [batch, vocab]`` next-token logits.

    Each call to ``logits_fn`` is one forward pass, so ``probs_batch`` scores
    all draft positions for the price of one call, as speculative decoding
    expects of a target model.
    """

    def __init__(self, logits_fn: LogitsFn, vocab_size: int, temperature: float = 1.0):
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        self.logits_fn = logits_fn
        self.vocab_size = vocab_size
        self.temperature = temperature
        self.calls = 0

    def _batch(self, contexts: Sequence[Sequence[int]]) -> list[np.ndarray]:
        self.calls += 1
        logits = np.asarray(self.logits_fn(contexts), dtype=np.float64)
        if logits.shape != (len(contexts), self.vocab_size):
            raise ValueError(f"logits_fn returned shape {logits.shape}, expected {(len(contexts), self.vocab_size)}")
        return [apply_temperature(p, self.temperature) for p in softmax(logits)]

    def probs(self, context: Sequence[int]) -> np.ndarray:
        return self._batch([context])[0]

    def probs_batch(self, contexts: Sequence[Sequence[int]]) -> list[np.ndarray]:
        return self._batch(contexts)


def hf_logits_fn(model, pad_id: int) -> LogitsFn:
    """Next-token logits from a Hugging Face causal LM, one forward pass per call.

    Contexts are left-padded so every row's last real token sits in the final
    position; positions are counted from each row's first real token.
    """
    import torch

    device = next(model.parameters()).device

    @torch.no_grad()
    def fn(contexts: Sequence[Sequence[int]]) -> np.ndarray:
        width = max(len(c) for c in contexts)
        ids = torch.full((len(contexts), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(contexts), width), dtype=torch.long)
        for i, c in enumerate(contexts):
            if c:
                ids[i, width - len(c):] = torch.tensor(list(c), dtype=torch.long)
                mask[i, width - len(c):] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        out = model(input_ids=ids.to(device), attention_mask=mask.to(device), position_ids=pos.to(device))
        return out.logits[:, -1, :].float().cpu().numpy()

    return fn


def from_pretrained(name: str, temperature: float = 1.0, device: str = "cpu"):
    """Load ``name`` from the Hugging Face hub; returns ``(LogitsLM, tokenizer)``.

    Contexts must be non-empty (start from an encoded prompt).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    # Use the model's output size: some checkpoints pad the vocab past len(tok).
    vocab = model.get_output_embeddings().weight.shape[0]
    return LogitsLM(hf_logits_fn(model, pad_id), vocab, temperature), tok
