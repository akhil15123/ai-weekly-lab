import itertools

import numpy as np
import pytest

from specdec import SpecStats, speculative_sample
from specdec.hf import LogitsLM, softmax

V = 4


def table_logits(seed, sharp):
    """Deterministic 'neural net': logits depend on the last two tokens."""
    rng = np.random.default_rng(seed)
    table = rng.normal(0, sharp, size=(V + 1, V + 1, V))

    def fn(contexts):
        rows = []
        for c in contexts:
            a = c[-2] if len(c) >= 2 else V
            b = c[-1] if len(c) >= 1 else V
            rows.append(table[a, b])
        return np.stack(rows)

    return fn


def test_softmax_rows_sum_to_one():
    p = softmax(np.array([[1.0, 2.0, 3.0], [1000.0, 0.0, -1000.0]]))
    assert np.allclose(p.sum(axis=1), 1) and np.isfinite(p).all()


def test_batch_is_one_call_and_matches_single():
    lm = LogitsLM(table_logits(0, 2.0), V)
    ctxs = [[0], [0, 1], [2, 3, 1]]
    batch = lm.probs_batch(ctxs)
    assert lm.calls == 1
    for c, p in zip(ctxs, batch):
        assert np.allclose(lm.probs(c), p)


def test_wrong_shape_raises():
    lm = LogitsLM(lambda cs: np.zeros((len(cs), V + 1)), V)
    with pytest.raises(ValueError):
        lm.probs([0])


def test_temperature_zero_is_argmax():
    lm = LogitsLM(table_logits(1, 1.0), V, temperature=0)
    p = lm.probs([1, 2])
    assert p.max() == 1.0 and p.sum() == 1.0


def test_speculative_decoding_is_exact_with_logits_models():
    target = LogitsLM(table_logits(2, 2.0), V)
    draft = LogitsLM(table_logits(3, 0.5), V)
    prefix = [0, 1]
    truth = {}
    for seq in itertools.product(range(V), repeat=3):
        p, ctx = 1.0, list(prefix)
        for t in seq:
            p *= target.probs(ctx)[t]
            ctx.append(t)
        truth[seq] = p
    rng = np.random.default_rng(4)
    n, counts = 30_000, {}
    st = SpecStats()
    for _ in range(n):
        s = tuple(speculative_sample(target, draft, prefix, 3, 2, rng, st))
        counts[s] = counts.get(s, 0) + 1
    tv = 0.5 * sum(abs(counts.get(s, 0) / n - p) for s, p in truth.items())
    assert tv < 0.03
    assert st.acceptance_rate < 1  # the draft really is different


def test_from_pretrained_loads_a_local_checkpoint(tmp_path):
    model = tiny_gpt2(3)
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    from specdec.hf import from_pretrained

    words = ["<eos>"] + [chr(ord("a") + i) for i in range(26)] + ["the", "model", "draft", "target"]
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<eos>"))
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>").save_pretrained(tmp_path)
    model.save_pretrained(tmp_path)

    target, tok = from_pretrained(str(tmp_path))
    assert target.vocab_size == 32
    prompt = tok.encode("the draft model")
    st = SpecStats()
    out = speculative_sample(target, target, prompt, 10, 4, np.random.default_rng(0), st)
    assert len(out) == 10 and st.rejected == 0


def tiny_gpt2(seed):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(seed)
    cfg = transformers.GPT2Config(vocab_size=32, n_positions=64, n_embd=16, n_layer=2, n_head=2)
    return transformers.GPT2LMHeadModel(cfg).eval()


def test_hf_left_padding_matches_unpadded_rows():
    from specdec.hf import hf_logits_fn

    fn = hf_logits_fn(tiny_gpt2(0), pad_id=0)
    ctxs = [[5], [3, 9, 1, 7, 2], [4, 4, 8]]
    batch = fn(ctxs)
    for c, row in zip(ctxs, batch):
        assert np.allclose(fn([c])[0], row, atol=1e-4)


def test_speculative_decoding_with_random_gpt2_pair():
    from specdec.hf import hf_logits_fn

    target = LogitsLM(hf_logits_fn(tiny_gpt2(1), pad_id=0), 32)
    draft = LogitsLM(hf_logits_fn(tiny_gpt2(2), pad_id=0), 32)
    st = SpecStats()
    out = speculative_sample(target, draft, [1, 2, 3], 20, 4, np.random.default_rng(0), st)
    assert len(out) == 20 and all(0 <= t < 32 for t in out)
    assert target.calls == st.target_passes
