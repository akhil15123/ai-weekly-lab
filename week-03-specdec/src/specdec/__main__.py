"""Command line: generate from a prompt and report what speculation saved.

    python -m specdec --prompt "the large model " --tokens 200 --draft 4 --gamma 4
    python -m specdec --draft heads --gamma adaptive --top-p 0.9
    python -m specdec --branches 4 --corpus my_text.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .adaptive import AdaptiveGamma
from .corpus import CORPUS
from .cost import measured_cost
from .heads import MultiHeadDraft
from .models import CharVocab, NGramLM
from .sampling import Truncated
from .speculative import SpecStats, speculative_sample
from .tree import tree_speculative_sample


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="specdec", description="Speculative decoding with n-gram models.")
    ap.add_argument("--prompt", default="the large model ")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--corpus", type=Path, help="text file to train both models on (default: built-in corpus)")
    ap.add_argument("--target", type=int, default=6, help="target n-gram order")
    ap.add_argument("--draft", default="3", help="draft n-gram order, or 'heads' for a multi-head draft")
    ap.add_argument("--heads-order", type=int, default=4, help="context order for --draft heads")
    ap.add_argument("--gamma", default="4", help="draft length, or 'adaptive'")
    ap.add_argument("--branches", type=int, default=1, help="tree speculation with this many branches")
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--cost", type=float, default=0.05, help="draft pass cost relative to a target pass")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    text = args.corpus.read_text() if args.corpus else CORPUS
    vocab = CharVocab(text)
    ids = vocab.encode(text)
    target = NGramLM(ids, len(vocab), n=args.target, k=0.001, temperature=args.temperature)
    if args.top_k or args.top_p:
        target = Truncated(target, top_k=args.top_k, top_p=args.top_p)

    adaptive = args.gamma == "adaptive"
    gamma = AdaptiveGamma(cost_ratio=args.cost) if adaptive else int(args.gamma)
    if args.draft == "heads":
        if adaptive:
            sys.exit("--draft heads needs a fixed --gamma (one head per drafted token)")
        draft = MultiHeadDraft(ids, len(vocab), n=args.heads_order, heads=gamma)
    else:
        draft = NGramLM(ids, len(vocab), n=int(args.draft), k=0.001, temperature=args.temperature)

    prompt = vocab.encode(args.prompt)
    rng = np.random.default_rng(args.seed)
    st = SpecStats()
    if args.branches > 1:
        if adaptive:
            sys.exit("--branches needs a fixed --gamma")
        out = tree_speculative_sample(target, draft, prompt, args.tokens, gamma, args.branches, rng, st)
    else:
        out = speculative_sample(target, draft, prompt, args.tokens, gamma, rng, st)

    print(vocab.decode(prompt + out))
    print(
        f"\n{st.generated} tokens in {st.target_passes} target passes "
        f"({st.tokens_per_target_pass:.2f} per pass), acceptance {st.acceptance_rate:.2f}, "
        f"{st.draft_passes} draft passes, estimated speedup {measured_cost(st, args.cost).speedup:.2f}x "
        f"at draft cost {args.cost}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
