"""Make a tokenizer cover every character a training corpus uses.

`CharTokenizer.encode` maps an unknown character to id 0, and in the tokenizer that
`port_onnx_weights.py` builds from Supertone's unicode_indexer.json, id 0 is a real
character. So fine-tuning the ported model on a language whose script the released
vocab lacks would silently rewrite those letters as that character. For Urdu, that
includes ڈ ڑ ں ژ ۃ, the Urdu full stop ۔ and the Urdu digits ۰-۹, even after the
NFKD normalization `normalize_text` applies.

This appends the missing characters after the existing ids (`extend_with_texts`),
so every known character keeps its pretrained embedding row and the new rows start
from fresh initialization (`ckpt_utils.load_state_dict_grow_vocab`). Use the result
as --tokenizer for stage 2, stage 3, synthesis and evaluation alike.

    python -m training.extend_tokenizer --base runs/ported/tokenizer.json \\
        --filelist data/urdutts/train.txt --filelist data/urdutts/eval.txt \\
        --out runs/ported/tokenizer_ur.json

Without --base it builds a fresh corpus tokenizer (what training from scratch uses).
"""
from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

from training.datasets import load_filelist
from training.text import CharTokenizer, normalize_text


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=None, help="existing tokenizer.json to extend (keeps all its ids)")
    p.add_argument("--filelist", action="append", required=True, help="repeatable")
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    texts, langs = [], []
    for fl in args.filelist:
        entries = load_filelist(fl)
        texts += [e[1] for e in entries]
        langs += [e[2] for e in entries]

    counts = Counter()
    for text, lang in zip(texts, langs):
        counts.update(normalize_text(text, lang))

    if args.base:
        base = CharTokenizer.from_dict(json.loads(Path(args.base).read_text()))
        missing = {c: n for c, n in counts.items() if c not in base.char2id}
        tok = base.extend_with_texts(texts, langs)
        print(f"base vocab: {len(base.char2id)} chars; corpus uses {len(counts)} distinct chars, {len(missing)} missing")
        for c, n in sorted(missing.items(), key=lambda kv: -kv[1]):
            print(f"  + U+{ord(c):04X} {unicodedata.name(c, '?'):<45} x{n}  -> id {tok.char2id[c]}")
    else:
        tok = CharTokenizer.build_from_texts(texts, langs)
        print(f"built corpus tokenizer: {len(tok.char2id)} chars")

    unknown = sum(1 for c in counts if c not in tok.char2id)
    assert unknown == 0, "tokenizer still misses characters"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(tok.to_dict(), ensure_ascii=False))
    print(f"wrote {args.out} (vocab_size {tok.vocab_size})")


if __name__ == "__main__":
    main()
