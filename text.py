"""Character-level tokenizer matching the released model's UnicodeProcessor
(supertonic/py/helper.py): raw text is normalized, wrapped in a <lang>...</lang>
tag, and each character is mapped to its Unicode code point. Training only needs
a bijection from characters to small integer ids, so we build the code-point
indexer lazily from the training corpus instead of shipping the 65536-entry table.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

AVAILABLE_LANGS = [
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr",
    "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk",
    "sl", "sv", "tr", "uk", "vi", "na", "ur",
]

# sentence-final punctuation; a text not ending in one gets "." appended. Includes the
# Urdu/Arabic full stop, question mark and comma so Urdu text isn't given a stray Latin
# "." after its own "۔".
_PUNCT_END = re.compile(r"[.!?;:,'\"')\]}…。」』】〉》›»۔؟،؛]$")


def normalize_text(text: str, lang: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not _PUNCT_END.search(text):
        text += "."
    return f"<{lang}>{text}</{lang}>"


# Where a phrase may end: line breaks, Urdu/Arabic punctuation anywhere, other punctuation
# only before a space or the end of the text (so "3.5" stays whole).
_PHRASE_BREAK = re.compile(r"\n+|[۔؟،؛…]+|[.!?;:,]+(?=\s|$)")


def split_phrases(text: str, target_chars: int = 50) -> list[str]:
    """Splits long text into phrases of roughly `target_chars`, to synthesize one at a time.

    Breaks at line breaks and punctuation first. Phrases under 0.4x the target join a
    neighbour; phrases over 1.4x are cut between words into pieces of similar length. The
    punctuation at a break is dropped: it marks where to pause, and the UrduTTS transcripts
    the model was fine-tuned on have almost none.
    """
    min_chars, max_chars = 0.4 * target_chars, 1.4 * target_chars
    merged: list[str] = []
    for piece in _PHRASE_BREAK.split(text):
        piece = " ".join(piece.split())
        if not any(c.isalnum() for c in piece):
            continue
        if merged and min(len(merged[-1]), len(piece)) < min_chars and len(merged[-1]) + 1 + len(piece) <= max_chars:
            merged[-1] += " " + piece
        else:
            merged.append(piece)

    phrases: list[str] = []
    for piece in merged:
        spaces = [i for i, c in enumerate(piece) if c == " "]
        if len(piece) <= max_chars or not spaces:
            phrases.append(piece)
            continue
        n = max(2, round(len(piece) / target_chars))
        cuts = sorted({min(spaces, key=lambda s: abs(s - k * len(piece) / n)) for k in range(1, n)})
        phrases += [piece[a:b].strip() for a, b in zip([0, *cuts], [*cuts, len(piece)])]
    return phrases


@dataclass
class CharTokenizer:
    """Maps characters (by Unicode code point) to contiguous ids. `PAD` is always id 0."""

    char2id: dict = field(default_factory=dict)

    PAD_ID: int = 0

    @classmethod
    def build_from_texts(cls, texts: list[str], langs: list[str]) -> "CharTokenizer":
        chars = set()
        for text, lang in zip(texts, langs):
            chars.update(normalize_text(text, lang))
        char2id = {c: i + 1 for i, c in enumerate(sorted(chars))}
        return cls(char2id=char2id)

    def extend_with_texts(self, texts: list[str], langs: list[str]) -> "CharTokenizer":
        """Returns a new tokenizer that keeps every existing char->id mapping unchanged
        (so a pretrained embedding table stays row-aligned) and appends ids for any
        character in `texts` that isn't already covered -- e.g. a new language's script
        missing from the ported model's unicode_indexer.json."""
        chars = set()
        for text, lang in zip(texts, langs):
            chars.update(normalize_text(text, lang))
        new_chars = sorted(chars - self.char2id.keys())
        next_id = max(self.char2id.values(), default=0) + 1
        char2id = dict(self.char2id)
        for c in new_chars:
            char2id[c] = next_id
            next_id += 1
        return CharTokenizer(char2id=char2id)

    def encode(self, text: str, lang: str) -> list[int]:
        text = normalize_text(text, lang)
        return [self.char2id.get(c, self.PAD_ID) for c in text]

    @property
    def vocab_size(self) -> int:
        return len(self.char2id) + 1

    def to_dict(self) -> dict:
        return self.char2id

    @classmethod
    def from_dict(cls, d: dict) -> "CharTokenizer":
        return cls(char2id=d)
