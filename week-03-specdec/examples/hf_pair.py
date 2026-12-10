"""distilgpt2 drafts, gpt2 verifies. Needs: pip install -e ".[hf]"

Run: python examples/hf_pair.py ["your prompt"]
"""

import sys
import time

import numpy as np

from specdec import SpecStats, autoregressive_sample, speculative_sample
from specdec.hf import from_pretrained

N_TOKENS = 64


def main():
    prompt_text = sys.argv[1] if len(sys.argv) > 1 else "The key idea behind speculative decoding is"
    target, tok = from_pretrained("gpt2")
    draft, _ = from_pretrained("distilgpt2")
    prompt = tok.encode(prompt_text)

    t0 = time.perf_counter()
    base = autoregressive_sample(target, prompt, N_TOKENS, np.random.default_rng(0))
    t_base = time.perf_counter() - t0

    for gamma in (2, 4, 6):
        st = SpecStats()
        t0 = time.perf_counter()
        out = speculative_sample(target, draft, prompt, N_TOKENS, gamma, np.random.default_rng(0), st)
        dt = time.perf_counter() - t0
        print(f"gamma={gamma}: alpha={st.acceptance_rate:.2f}, {st.tokens_per_target_pass:.2f} tokens/target pass, "
              f"{dt:.1f}s vs {t_base:.1f}s autoregressive ({t_base / dt:.2f}x)")
    print("\nbaseline:   ", tok.decode(base))
    print("speculative:", tok.decode(out))


if __name__ == "__main__":
    main()
