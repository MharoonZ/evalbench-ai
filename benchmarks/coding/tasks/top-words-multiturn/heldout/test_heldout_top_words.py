"""Held-out tests for turn 1 of the top-words task (never shown to the candidate)."""

import pytest

from textkit.stats import top_words

TEXT = "the cat and the dog and the bird"


def test_most_frequent_first():
    assert top_words(TEXT, 2) == [("the", 3), ("and", 2)]


def test_default_n_is_three_and_ties_are_alphabetical():
    assert top_words(TEXT) == [("the", 3), ("and", 2), ("bird", 1)]


def test_ties_are_broken_alphabetically():
    assert top_words("pear apple fig", 3) == [("apple", 1), ("fig", 1), ("pear", 1)]


def test_n_larger_than_vocabulary():
    assert top_words("b a", 10) == [("a", 1), ("b", 1)]


def test_case_insensitive_counting():
    assert top_words("Tea tea TEA milk", 1) == [("tea", 3)]


def test_empty_text():
    assert top_words("", 5) == []


@pytest.mark.parametrize("n", [0, -1])
def test_n_must_be_positive(n):
    with pytest.raises(ValueError):
        top_words(TEXT, n)
