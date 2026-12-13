"""Every technique in the package, run on the same setup.

``compare`` returns one row per technique with its acceptance rate, tokens
per target pass and measured speedup at two draft costs, so the trade-offs
of the different sections of the README can be read side by side.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .adaptive import AdaptiveGamma
from .corpus import CORPUS
from .cost import measured_cost
from .heads import MultiHeadDraft
from .models import CharVocab, NGramLM
from .speculative import SpecStats, speculative_sample
from .tree import tree_speculative_sample


@dataclass
class Row:
    name: str
    exact: bool
    acceptance: float
    tokens_per_pass: float
    speedup_cheap: float
    speedup_costly: float


def compare(n_tokens: int = 2000, target_n: int = 6, draft_n: int = 3, gamma: int = 4,
            cheap: float = 0.05, costly: float = 0.2, seed: int = 0, text: str = CORPUS) -> list[Row]:
    v = CharVocab(text)
    ids = v.encode(text)
    target = NGramLM(ids, len(v), n=target_n, k=0.001)
    draft = NGramLM(ids, len(v), n=draft_n, k=0.001)
    prefix = v.encode("the large model ") or ids[:1]

    def spec(fn, exact=True, **kw):
        st = SpecStats()
        fn(st, **kw)
        return st, exact

    runs = {
        "speculative": spec(lambda st: speculative_sample(target, draft, prefix, n_tokens, gamma,
                                                          np.random.default_rng(seed), st)),
        "adaptive γ": spec(lambda st: speculative_sample(target, draft, prefix, n_tokens, AdaptiveGamma(cost_ratio=cheap),
                                                         np.random.default_rng(seed), st)),
        "tree, 4 branches": spec(lambda st: tree_speculative_sample(target, draft, prefix, n_tokens, gamma, 4,
                                                                    np.random.default_rng(seed), st)),
        "multi-head draft": spec(lambda st: speculative_sample(target, MultiHeadDraft(ids, len(v), draft_n, gamma),
                                                               prefix, n_tokens, gamma, np.random.default_rng(seed), st)),
        "early stop 0.7": spec(lambda st: speculative_sample(target, draft, prefix, n_tokens, gamma,
                                                             np.random.default_rng(seed), st, stop_below=0.7)),
        "lenient 0.5": spec(lambda st: speculative_sample(target, draft, prefix, n_tokens, gamma,
                                                          np.random.default_rng(seed), st, lenience=0.5), exact=False),
    }
    # Plain sampling is the baseline: one target pass per token, no draft.
    rows = [Row("autoregressive", True, 0.0, 1.0, 1.0, 1.0)]
    for name, (st, exact) in runs.items():
        rows.append(Row(name, exact, st.acceptance_rate, st.tokens_per_target_pass,
                        measured_cost(st, cheap).speedup, measured_cost(st, costly).speedup))
    return rows


def to_markdown(rows: list[Row], cheap: float = 0.05, costly: float = 0.2) -> str:
    lines = [f"| technique | exact | α | tokens / target pass | speedup c={cheap} | speedup c={costly} |",
             "|-----------|:-----:|----:|----:|----:|----:|"]
    for r in rows:
        a = f"{r.acceptance:.2f}" if r.name != "autoregressive" else "-"
        lines.append(f"| {r.name} | {'yes' if r.exact else 'no'} | {a} | {r.tokens_per_pass:.2f} | "
                     f"{r.speedup_cheap:.2f}x | {r.speedup_costly:.2f}x |")
    return "\n".join(lines)
