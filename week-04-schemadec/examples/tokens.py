"""Character-level vs token-level constrained decoding.

Run: python examples/tokens.py
"""

import json
import time

import numpy as np

from schemadec import Automaton, CharNGram, DecodeStats, constrained_sample, is_valid
from schemadec.data import PRODUCT_SCHEMA, corpus
from schemadec.tokens import TokenMasker, TokenNGram, constrained_sample_tokens, train_bpe

N = 200


def main():
    docs = corpus()
    print(f"{'vocabulary':<22} {'valid':>8} {'steps/doc':>10} {'ms/doc':>8} {'mask cache hits':>16}")

    lm = CharNGram(docs, n=6)
    a = Automaton(PRODUCT_SCHEMA)
    st = DecodeStats()
    t0 = time.perf_counter()
    out = [constrained_sample(lm, a, np.random.default_rng(i), stats=st) for i in range(N)]
    ms = 1000 * (time.perf_counter() - t0) / N
    valid = sum(is_valid(PRODUCT_SCHEMA, json.loads(t)) for t in out)
    print(f"{'characters (96)':<22} {valid:>4}/{N} {st.steps / N:>10.1f} {ms:>8.2f} {a.hit_rate:>16.0%}")

    for merges in (100, 300):
        bpe = train_bpe(docs[:500], merges)
        tlm = TokenNGram(bpe, docs, n=4)
        masker = TokenMasker(Automaton(PRODUCT_SCHEMA), bpe)
        t0 = time.perf_counter()
        res = [constrained_sample_tokens(tlm, masker, np.random.default_rng(i)) for i in range(N)]
        ms = 1000 * (time.perf_counter() - t0) / N
        valid = sum(is_valid(PRODUCT_SCHEMA, json.loads(t)) for t, _ in res)
        steps = np.mean([n + 1 for _, n in res])  # + the end-of-document step
        hit = masker.hits / (masker.hits + masker.misses)
        print(f"{f'BPE tokens ({len(bpe)})':<22} {valid:>4}/{N} {steps:>10.1f} {ms:>8.2f} {hit:>16.0%}")

    print("\ncost of one token mask on a cache miss (automaton steps), 30 documents, no cache:")
    print(f"{'vocabulary':<12} {'per token':>10} {'trie':>6} {'saving':>7}")
    for merges in (100, 300, 1000):
        bpe = train_bpe(docs[:500], merges)
        tlm = TokenNGram(bpe, docs, n=4)
        steps = {}
        for trie in (False, True):
            masker = TokenMasker(Automaton(PRODUCT_SCHEMA), bpe, cache_size=0, use_trie=trie)
            for i in range(30):
                constrained_sample_tokens(tlm, masker, np.random.default_rng(i))
            steps[trie] = masker.steps / masker.misses
        print(f"{len(bpe):<12} {steps[False]:>10.0f} {steps[True]:>6.0f} {steps[False] / steps[True]:>6.1f}x")

    print(f"\nprecomputing every reachable state, then decoding {N} documents:")
    print(f"{'vocabulary':<12} {'states':>7} {'build s':>8} {'lazy ms/doc':>12} {'table ms/doc':>13} {'steps after':>12}")
    for merges in (100, 300, 1000):
        bpe = train_bpe(docs[:500], merges)
        tlm = TokenNGram(bpe, docs, n=4)
        ms = {}
        for pre in (False, True):
            masker = TokenMasker(Automaton(PRODUCT_SCHEMA), bpe)
            t0 = time.perf_counter()
            states = masker.precompute() if pre else 0
            build = time.perf_counter() - t0
            before = masker.steps
            t0 = time.perf_counter()
            for i in range(N):
                constrained_sample_tokens(tlm, masker, np.random.default_rng(i))
            ms[pre] = 1000 * (time.perf_counter() - t0) / N
        print(f"{len(bpe):<12} {states:>7} {build:>8.2f} {ms[False]:>12.2f} {ms[True]:>13.2f} "
              f"{masker.steps - before:>12}")


if __name__ == "__main__":
    main()
