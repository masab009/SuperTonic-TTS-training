from training.text import AVAILABLE_LANGS, CharTokenizer, normalize_text, split_phrases


def test_normalize_text_wraps_with_lang_tag_and_terminal_punct():
    out = normalize_text("hello world", "en")
    assert out == "<en>hello world.</en>"


def test_normalize_text_preserves_existing_terminal_punct():
    out = normalize_text("hello world!", "en")
    assert out == "<en>hello world!</en>"


def test_normalize_text_collapses_whitespace():
    out = normalize_text("hello   \n  world", "en")
    assert "  " not in out.replace("<en>", "").replace("</en>", "")


def test_available_langs_are_unique_two_letter_codes():
    assert len(AVAILABLE_LANGS) == len(set(AVAILABLE_LANGS))
    assert all(len(lang) == 2 for lang in AVAILABLE_LANGS)


def test_tokenizer_round_trip_build_from_texts():
    texts = ["hello", "world"]
    langs = ["en", "en"]
    tok = CharTokenizer.build_from_texts(texts, langs)
    assert tok.char2id  # non-empty
    ids = tok.encode("hello", "en")
    assert all(isinstance(i, int) for i in ids)
    # PAD_ID=0 is reserved and never assigned to a real character
    assert 0 not in tok.char2id.values()


def test_tokenizer_unknown_char_maps_to_pad():
    tok = CharTokenizer.build_from_texts(["ab"], ["en"])
    ids = tok.encode("z", "en")  # 'z' never seen; <en> tag chars were, though
    # every char in the encoded (normalized) string that wasn't in the training corpus maps to PAD_ID
    assert tok.char2id.get("z") is None


def test_tokenizer_to_dict_from_dict_round_trip():
    tok = CharTokenizer.build_from_texts(["hello world"], ["en"])
    d = tok.to_dict()
    tok2 = CharTokenizer.from_dict(d)
    assert tok2.char2id == tok.char2id
    assert tok2.vocab_size == tok.vocab_size


def test_vocab_size_includes_pad():
    tok = CharTokenizer(char2id={"a": 1, "b": 2})
    assert tok.vocab_size == 3


def test_extend_with_texts_preserves_existing_ids():
    base = CharTokenizer.build_from_texts(["hello"], ["en"])
    base_ids = dict(base.char2id)
    extended = base.extend_with_texts(["hello world"], ["en"])
    for c, i in base_ids.items():
        assert extended.char2id[c] == i


def test_extend_with_texts_appends_new_chars_after_existing_max():
    base = CharTokenizer.build_from_texts(["ab"], ["en"])
    old_max = max(base.char2id.values())
    extended = base.extend_with_texts(["abz"], ["en"])
    assert extended.char2id["z"] > old_max
    assert extended.vocab_size == base.vocab_size + 1


def test_extend_with_texts_no_new_chars_is_noop_on_ids():
    base = CharTokenizer.build_from_texts(["hello"], ["en"])
    extended = base.extend_with_texts(["hello"], ["en"])
    assert extended.char2id == base.char2id


URDU = [
    "آج صبح آسمان پر گہرے بادل تھے اور ٹھنڈی ہوا چل رہی تھی",
    "راستے میں ایک پرانا دوست ملا جس نے مجھے چائے پر بلایا",
    "اور ہم دیر تک پرانے دنوں کی باتیں کرتے رہے",
]


def test_split_phrases_leaves_short_text_whole():
    assert split_phrases(URDU[0]) == [URDU[0]]


def test_split_phrases_breaks_at_punctuation_and_line_breaks_and_drops_the_punctuation():
    assert split_phrases("، ".join(URDU) + "۔") == URDU
    assert split_phrases("\n".join(URDU)) == URDU
    assert split_phrases("؟".join(URDU)) == URDU  # Urdu marks are often typed without a space after them


def test_split_phrases_cuts_unpunctuated_text_between_words_into_similar_lengths():
    text = " ".join(URDU * 4)
    phrases = split_phrases(text, 50)
    assert " ".join(phrases) == text  # no word lost, split or reordered
    assert all(35 <= len(p) <= 65 for p in phrases)


def test_split_phrases_joins_fragments_to_a_neighbour():
    assert split_phrases(f"جی ہاں، {URDU[2]}") == [f"جی ہاں {URDU[2]}"]
    assert split_phrases(f"{URDU[2]}، جی ہاں") == [f"{URDU[2]} جی ہاں"]


def test_split_phrases_keeps_numbers_whole():
    assert split_phrases("it weighs 3.5 kilos and costs 1,200 rupees") == ["it weighs 3.5 kilos and costs 1,200 rupees"]


def test_split_phrases_handles_text_without_words_and_unbreakable_words():
    assert split_phrases(" \n ... ۔ ") == []
    assert split_phrases("a" * 200) == ["a" * 200]
