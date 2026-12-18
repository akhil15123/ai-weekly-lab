import json

import numpy as np
import pytest

from schemadec import Automaton, is_valid
from schemadec.hf import SchemaLogitsProcessor, Vocab

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"},
                                           "n": {"type": "integer", "minimum": 0, "maximum": 99}},
          "required": ["ok", "n"]}
WORDS = ["<eos>"] + [chr(c) for c in range(32, 127)] + ['{"', '":', '","', '"}', "true", "false", "null"]


def vocab():
    tokens = list(WORDS)
    tokens[0] = ""
    return Vocab(tokens, eos=0)


def ids(*pieces):
    return [WORDS.index(p) for p in pieces]


def test_masks_follow_the_generated_tokens_without_torch():
    v = vocab()
    proc = SchemaLogitsProcessor(Automaton(SCHEMA), v, prompt_length=1)
    m = proc.mask_for_ids(0, [0])                       # nothing generated yet
    assert m[WORDS.index('{"')] and m[WORDS.index("{")] and not m[WORDS.index("[")] and not m[0]
    m = proc.mask_for_ids(0, [0] + ids('{"', "o", "k", '":'))
    assert m[WORDS.index("true")] and m[WORDS.index("f")] and not m[WORDS.index("1")]
    m = proc.mask_for_ids(0, [0] + ids('{"', "o", "k", '":', "true", ",", '"', "n", '":', "4", "2", "}"))
    assert m[0] and m.sum() == 1                        # complete: only end-of-sequence


def test_rows_are_tracked_separately_and_reset():
    proc = SchemaLogitsProcessor(Automaton(SCHEMA), vocab(), prompt_length=1)
    a = proc.mask_for_ids(0, [0] + ids('{"', "o", "k", '":'))
    b = proc.mask_for_ids(1, [0] + ids("{"))
    assert not (a == b).all()
    # a shorter sequence on row 0 means a new generation: start over
    assert (proc.mask_for_ids(0, [0]) == proc.mask_for_ids(2, [0])).all()


def test_vocab_padding_rows_are_masked():
    torch = pytest.importorskip("torch")
    proc = SchemaLogitsProcessor(Automaton(SCHEMA), vocab(), prompt_length=1)
    scores = torch.zeros((1, len(WORDS) + 5))
    out = proc(torch.tensor([[0]]), scores)
    assert torch.isinf(out[0, len(WORDS):]).all()
    assert torch.isfinite(out[0, WORDS.index("{")])


def test_generate_with_a_random_gpt2_always_validates():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from schemadec.hf import vocab_from_tokenizer

    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<eos>"))
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>", pad_token="<eos>")
    v = vocab_from_tokenizer(tok)
    assert v.tokens[WORDS.index('{"')] == '{"' and v.tokens[0] == ""
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=len(WORDS), n_positions=128, n_embd=32, n_layer=2, n_head=2,
                                  bos_token_id=0, eos_token_id=0)
    model = transformers.GPT2LMHeadModel(cfg).eval()
    for seed in range(5):
        torch.manual_seed(seed)
        proc = SchemaLogitsProcessor(Automaton(SCHEMA), v, prompt_length=1)
        out = model.generate(torch.tensor([[0]]), max_new_tokens=60, do_sample=True, pad_token_id=0,
                             eos_token_id=0, logits_processor=transformers.LogitsProcessorList([proc]))
        text = "".join(v.tokens[t] for t in out[0, 1:].tolist())
        assert is_valid(SCHEMA, json.loads(text)), text
