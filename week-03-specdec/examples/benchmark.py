"""Gamma sweep: acceptance rate and target passes saved, draft vs target n-gram sizes.

Run: python examples/benchmark.py
"""

import numpy as np

from specdec import CharVocab, NGramLM, SpecStats, speculative_sample
from specdec.corpus import CORPUS
from specdec.heads import MultiHeadDraft
from specdec.models import SelfDraft
from specdec.tree import tree_speculative_sample
from specdec.adaptive import AdaptiveGamma
from specdec.batched import BatchStats, batched_speculative_sample
from specdec.analysis import acceptance_by_class, bar_chart
from specdec.cost import measured_cost, optimal_gamma
from specdec.speculative import expected_tokens_per_pass, lenient_output_dist

N_TOKENS = 2000


def main():
    v = CharVocab(CORPUS)
    ids = v.encode(CORPUS)
    target = NGramLM(ids, len(v), n=6, k=0.001)
    prefix = v.encode("the large model ")
    print(f"target: 6-gram, vocab {len(v)}, generating {N_TOKENS} tokens\n")
    print(f"{'draft':>7} {'gamma':>5} {'accept':>7} {'tok/pass':>9} {'predicted':>9} {'target passes':>14}")
    for dn in (1, 2, 3, 4):
        draft = NGramLM(ids, len(v), n=dn, k=0.001)
        for gamma in (1, 2, 4, 8):
            st = SpecStats()
            speculative_sample(target, draft, prefix, N_TOKENS, gamma, np.random.default_rng(0), st)
            pred = expected_tokens_per_pass(st.acceptance_rate, gamma)
            print(f"{dn:>5}-g {gamma:>5} {st.acceptance_rate:>7.3f} {st.tokens_per_target_pass:>9.2f} "
                  f"{pred:>9.2f} {st.target_passes:>8} / {N_TOKENS}")
    print("\nbest gamma by draft cost (c = draft/target cost per pass):")
    print(f"{'draft':>7} {'alpha':>6} " + " ".join(f"{'c=' + str(c):>12}" for c in (0.01, 0.05, 0.2)))
    for dn in (2, 3, 4):
        draft = NGramLM(ids, len(v), n=dn, k=0.001)
        st = SpecStats()
        speculative_sample(target, draft, prefix, N_TOKENS, 4, np.random.default_rng(0), st)
        a = st.acceptance_rate
        cells = []
        for c in (0.01, 0.05, 0.2):
            g, s = optimal_gamma(a, c)
            cells.append(f"g={g:<2} {s:4.2f}x" if s > 1 else "  don't  ")
        print(f"{dn:>5}-g {a:>6.3f} " + " ".join(f"{x:>12}" for x in cells))
    print("\nfixed vs adaptive gamma (c=0.05, measured speedup = wall-clock vs autoregressive):")
    print(f"{'draft':>7} " + " ".join(f"{'g=' + str(g):>7}" for g in (2, 4, 8)) + f" {'adaptive':>9} {'mean g':>7}")
    for dn in (2, 3, 4):
        draft = NGramLM(ids, len(v), n=dn, k=0.001)
        cells = []
        for g in (2, 4, 8):
            st = SpecStats()
            speculative_sample(target, draft, prefix, N_TOKENS, g, np.random.default_rng(0), st)
            cells.append(f"{measured_cost(st, 0.05).speedup:>6.2f}x")
        st, ctrl = SpecStats(), AdaptiveGamma(cost_ratio=0.05)
        speculative_sample(target, draft, prefix, N_TOKENS, ctrl, np.random.default_rng(0), st)
        print(f"{dn:>5}-g " + " ".join(cells) + f" {measured_cost(st, 0.05).speedup:>8.2f}x {np.mean(ctrl.history):>7.1f}")
    print("\nacceptance by character class (gamma=4):")
    for dn in (2, 3, 4):
        st = SpecStats()
        speculative_sample(target, NGramLM(ids, len(v), n=dn, k=0.001), prefix, N_TOKENS, 4, np.random.default_rng(0), st)
        print(f"{dn}-gram draft, overall {st.acceptance_rate:.2f}")
        print(bar_chart(acceptance_by_class(st.checked, v.chars), 30))
    print("\nself-speculation: draft = the target's own counts with a shorter context (gamma=4):")
    print(f"{'order':>6} {'accept':>7} {'tok/pass':>9} {'table rows':>11}")
    for order in (2, 3, 4, 5):
        st, sd = SpecStats(), SelfDraft(target, order)
        speculative_sample(target, sd, prefix, N_TOKENS, 4, np.random.default_rng(0), st)
        print(f"{order:>6} {st.acceptance_rate:>7.3f} {st.tokens_per_target_pass:>9.2f} {len(sd.counts):>11}")
    print("\ntree speculation (gamma=4): tokens per target pass / measured speedup at c=0.05")
    print(f"{'draft':>7} " + " ".join(f"{'b=' + str(b):>14}" for b in (1, 2, 4, 8)))
    for dn in (2, 3, 4):
        draft = NGramLM(ids, len(v), n=dn, k=0.001)
        cells = []
        for b in (1, 2, 4, 8):
            st = SpecStats()
            tree_speculative_sample(target, draft, prefix, N_TOKENS, 4, b, np.random.default_rng(0), st)
            cells.append(f"{st.tokens_per_target_pass:.2f} / {measured_cost(st, 0.05).speedup:.2f}x")
        print(f"{dn:>5}-g " + " ".join(f"{c:>14}" for c in cells))
    print("\nlenient acceptance, 3-gram draft: mean alpha / per-token TV error over corpus contexts")
    print(f"{'target':>14} " + " ".join(f"{'l=' + str(l):>13}" for l in (1.0, 0.7, 0.5, 0.3, 0.1)))
    ctxs = [ids[max(0, i - 6):i] for i in range(10, len(ids), 7)]
    for k in (0.001, 0.1):
        t, d = NGramLM(ids, len(v), n=6, k=k), NGramLM(ids, len(v), n=3, k=k)
        cells = []
        for lam in (1.0, 0.7, 0.5, 0.3, 0.1):
            a, err = [], []
            for c in ctxs:
                p, q = t._raw(c), d._raw(c)
                a.append(np.minimum(q, p / lam).sum())
                err.append(0.5 * np.abs(lenient_output_dist(p, q, lam) - p).sum())
            cells.append(f"{np.mean(a):.2f} / {np.mean(err):.3f}")
        print(f"{'k=' + str(k):>14} " + " ".join(f"{c:>13}" for c in cells))
    print("\nbatched decoding, 250 tokens per prompt, gamma=4:")
    print(f"{'draft':>7} {'batch':>6} {'rounds':>7} {'tok/pass':>9} {'slot use':>9}")
    prompts = [v.encode(t) for t in ("the large model ", "a draft ", "speculative ", "tokens ",
                                     "the target ", "guesses ", "language ", "so the ")]
    for dn in (3, 4):
        draft = NGramLM(ids, len(v), n=dn, k=0.001)
        for b in (1, 4, 8):
            st = BatchStats()
            batched_speculative_sample(target, draft, prompts[:b], 250, 4, np.random.default_rng(0), st)
            print(f"{dn:>5}-g {b:>6} {st.rounds:>7} {st.tokens_per_target_pass:>9.2f} {st.slot_utilisation:>9.2f}")
    print("\nsequential draft vs multi-head draft (gamma=4): tokens/pass, speedup at c=0.05 and c=0.3")
    for dn in (3, 4):
        for name, draft in (("sequential", NGramLM(ids, len(v), n=dn, k=0.001)),
                            ("heads", MultiHeadDraft(ids, len(v), n=dn, heads=4))):
            st = SpecStats()
            speculative_sample(target, draft, prefix, N_TOKENS, 4, np.random.default_rng(0), st)
            print(f"{dn:>5}-g {name:>10} {st.tokens_per_target_pass:>5.2f} "
                  f"{measured_cost(st, 0.05).speedup:>6.2f}x {measured_cost(st, 0.3).speedup:>6.2f}x")
    print("\nearly stop when the draft's top probability < threshold: speedup at c=0.05 / c=0.2")
    print(f"{'draft':>7} {'gamma':>5} " + " ".join(f"{'t=' + str(t):>13}" for t in (0, 0.5, 0.7, 0.9)))
    for dn in (3, 4):
        draft = NGramLM(ids, len(v), n=dn, k=0.001)
        for g in (4, 8):
            cells = []
            for th in (0, 0.5, 0.7, 0.9):
                st = SpecStats()
                speculative_sample(target, draft, prefix, N_TOKENS, g, np.random.default_rng(0), st, stop_below=th)
                cells.append(f"{measured_cost(st, 0.05).speedup:.2f}/{measured_cost(st, 0.2).speedup:.2f}x")
            print(f"{dn:>5}-g {g:>5} " + " ".join(f"{c:>13}" for c in cells))
    sample = speculative_sample(target, NGramLM(ids, len(v), n=3, k=0.001), prefix, 200, 4, np.random.default_rng(1))
    print("\nsample:", v.decode(prefix + sample))


if __name__ == "__main__":
    main()
