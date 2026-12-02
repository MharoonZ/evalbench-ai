"""Held-out tests for turn 2 (follow-up) of the top-words task (never shown to the candidate)."""

from textkit.stats import top_words

TEXT = "the cat and the dog and the bird"


def test_stopwords_are_excluded():
    assert top_words(TEXT, 2, stopwords=["the", "and"]) == [("bird", 1), ("cat", 1)]


def test_stopwords_are_case_insensitive():
    assert top_words(TEXT, 1, stopwords={"THE"}) == [("and", 2)]


def test_stopwords_accepts_any_iterable():
    assert top_words("a b b", 5, stopwords=(w for w in ["a"])) == [("b", 2)]


def test_stopwords_default_keeps_behaviour():
    assert top_words(TEXT, 1) == [("the", 3)]


def test_all_words_stopped():
    assert top_words("a a", 3, stopwords=["a"]) == []
