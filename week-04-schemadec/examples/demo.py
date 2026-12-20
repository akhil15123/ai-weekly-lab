"""Same LM, with and without the schema mask.

Run: python examples/demo.py
"""

import json
import time
from collections import Counter

import numpy as np

from schemadec import Automaton, CharNGram, DecodeStats, Grammar, constrained_sample, errors, sample
from schemadec.data import PRODUCT_SCHEMA, corpus

N = 200


def check(text):
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return ["does not parse"]
    return [e.split(": ", 1)[1] for e in errors(PRODUCT_SCHEMA, value)]


def main():
    lm = CharNGram(corpus(), n=6)
    g = Automaton(PRODUCT_SCHEMA)
    rng = np.random.default_rng(0)

    free = [sample(lm, rng) for _ in range(N)]
    problems = Counter(p for t in free for p in set(check(t)))
    print(f"unconstrained: {sum(not check(t) for t in free)}/{N} valid")
    for p, n in problems.most_common(6):
        print(f"  {n:>4}  {p}")

    st = DecodeStats()
    t0 = time.perf_counter()
    fixed = [constrained_sample(lm, g, rng, stats=st) for _ in range(N)]
    dt = time.perf_counter() - t0
    print(f"\nconstrained:   {sum(not check(t) for t in fixed)}/{N} valid, "
          f"{1000 * dt / st.steps:.2f} ms per character")
    print(f"  {st.forced / st.steps:.0%} of characters were forced by the schema")
    print(f"  on the rest, the schema kept {st.mean_kept_mass:.1%} of the LM's probability on average")
    print("\ncompact vs whitespace-tolerant schema (200 documents each):")
    for ws in (0, 1):
        st3 = DecodeStats()
        engine = Automaton(PRODUCT_SCHEMA, whitespace=ws)
        docs = [constrained_sample(lm, engine, np.random.default_rng(i), stats=st3) for i in range(N)]
        spaced = sum('": ' in d for d in docs)
        print(f"  whitespace={ws}: {sum(not check(t) for t in docs)}/{N} valid, LM mass kept {st3.mean_kept_mass:.1%}, "
              f"forced {st3.forced / st3.steps:.0%}, {spaced} written with spaces")
    print("\nspeed per character, by engine (100 documents each):")
    for name, engine in (("reference parser", Grammar(PRODUCT_SCHEMA)),
                         ("automaton, no cache", Automaton(PRODUCT_SCHEMA, cache_size=0)),
                         ("automaton + mask cache", Automaton(PRODUCT_SCHEMA))):
        st2 = DecodeStats()
        t0 = time.perf_counter()
        for i in range(100):
            constrained_sample(lm, engine, np.random.default_rng(i), stats=st2)
        extra = f", cache hit rate {engine.hit_rate:.0%}" if isinstance(engine, Automaton) and engine.cache_size else ""
        print(f"  {name:<24} {1000 * (time.perf_counter() - t0) / st2.steps:.3f} ms{extra}")
    print("\njump-forward: forced characters skip the LM (200 documents each):")
    for ws in (0, 1):
        engine = Automaton(PRODUCT_SCHEMA, whitespace=ws)
        row = {}
        for jf in (False, True):
            st4 = DecodeStats()
            t0 = time.perf_counter()
            for i in range(N):
                constrained_sample(lm, engine, np.random.default_rng(i), stats=st4, jump_forward=jf)
            row[jf] = (st4.lm_calls / N, 1000 * (time.perf_counter() - t0) / N)
        print(f"  whitespace={ws}: LM calls/doc {row[False][0]:.1f} -> {row[True][0]:.1f} "
              f"({1 - row[True][0] / row[False][0]:.0%} fewer), ms/doc {row[False][1]:.2f} -> {row[True][1]:.2f}")
    print("\nexamples:")
    for t in fixed[:3]:
        print(" ", t)


if __name__ == "__main__":
    main()
