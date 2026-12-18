"""Schema-constrained generation with a Hugging Face model.

Run:  pip install -e ".[hf]"
      python examples/hf_generate.py              # tiny random GPT-2, fully offline
      python examples/hf_generate.py gpt2         # any causal LM from the Hub

The offline default builds a word-level tokenizer and an untrained GPT-2, so
unconstrained output is noise. The logits processor still makes every sample
a valid document, which is the point: validity comes from the mask, not the model.
"""

import json
import sys

import torch
import transformers
from tokenizers import Tokenizer, models

from schemadec import Automaton, is_valid
from schemadec.hf import SchemaLogitsProcessor, vocab_from_tokenizer

SCHEMA = {"type": "object",
          "properties": {"name": {"type": "string", "maxLength": 12},
                         "in_stock": {"type": "boolean"},
                         "qty": {"type": "integer", "minimum": 0, "maximum": 500}},
          "required": ["name", "in_stock", "qty"]}
N = 20


def offline_model():
    words = ["<eos>"] + [chr(c) for c in range(32, 127)] + ['{"', '":', '","', '"}', ',"', "true", "false"]
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<eos>"))
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>", pad_token="<eos>")
    cfg = transformers.GPT2Config(vocab_size=len(words), n_positions=256, n_embd=64, n_layer=2, n_head=2,
                                  bos_token_id=0, eos_token_id=0)
    torch.manual_seed(0)
    return tok, transformers.GPT2LMHeadModel(cfg).eval(), torch.tensor([[0]])


def hub_model(name):
    tok = transformers.AutoTokenizer.from_pretrained(name)
    model = transformers.AutoModelForCausalLM.from_pretrained(name).eval()
    prompt = "A product record as JSON: "
    return tok, model, tok(prompt, return_tensors="pt").input_ids


def run(tok, model, prompt, constrained):
    vocab = vocab_from_tokenizer(tok)
    valid = 0
    for seed in range(N):
        torch.manual_seed(seed)
        kw = {}
        if constrained:
            proc = SchemaLogitsProcessor(Automaton(SCHEMA), vocab, prompt_length=prompt.shape[1])
            kw["logits_processor"] = transformers.LogitsProcessorList([proc])
        out = model.generate(prompt, max_new_tokens=80, do_sample=True, pad_token_id=vocab.eos,
                             eos_token_id=vocab.eos, **kw)
        text = "".join(vocab.tokens[t] for t in out[0, prompt.shape[1]:].tolist())
        try:
            valid += is_valid(SCHEMA, json.loads(text))
        except ValueError:
            pass
        if constrained and seed < 3:
            print("  ", text)
    return valid


def main():
    tok, model, prompt = hub_model(sys.argv[1]) if len(sys.argv) > 1 else offline_model()
    free = run(tok, model, prompt, constrained=False)
    print("constrained samples:")
    held = run(tok, model, prompt, constrained=True)
    print(f"valid documents: unconstrained {free}/{N}, constrained {held}/{N}")


if __name__ == "__main__":
    main()
