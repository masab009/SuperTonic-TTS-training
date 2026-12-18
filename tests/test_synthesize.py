import numpy as np
import pytest

from training.synthesize import join_phrases, phrase_seconds


def test_join_phrases_puts_silence_only_between_phrases():
    a, b, c = (np.full(n, v, dtype=np.float32) for n, v in ((4, 1.0), (3, 2.0), (2, 3.0)))
    assert join_phrases([a, b, c], 2).tolist() == [1, 1, 1, 1, 0, 0, 2, 2, 2, 0, 0, 3, 3]
    assert join_phrases([a], 2).tolist() == a.tolist()
    assert join_phrases([a, b], 0).tolist() == [1, 1, 1, 1, 2, 2, 2]


def test_phrase_seconds_adds_up_to_the_requested_total_including_pauses():
    seconds = phrase_seconds(["a" * 10, "a" * 30], 8.5, 0.5)
    assert seconds == [2.0, 6.0]
    assert phrase_seconds(["abc"], 4.5, 0.25) == [4.5]


def test_phrase_seconds_rejects_a_total_shorter_than_the_pauses():
    with pytest.raises(ValueError, match="no time for speech"):
        phrase_seconds(["a", "b", "c"], 0.5, 0.25)
