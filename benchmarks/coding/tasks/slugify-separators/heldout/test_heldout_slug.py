"""Held-out tests for the slugify-separators task (never shown to the candidate)."""

import pytest

from textkit.slug import slugify


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello,  World", "hello-world"),
        ("a -- b", "a-b"),
        ("rock & roll", "rock-roll"),
        ("tabs\tand\nnewlines", "tabs-and-newlines"),
    ],
)
def test_runs_of_separators_collapse(text, expected):
    assert slugify(text) == expected


def test_no_trailing_separator():
    assert slugify("Hello World!") == "hello-world"


def test_no_leading_separator():
    assert slugify("  ¡Hola!") == "hola"


def test_only_punctuation_gives_empty_slug():
    assert slugify("?!...") == ""


def test_empty_string():
    assert slugify("") == ""


def test_truncation_does_not_leave_a_dangling_separator():
    assert slugify("alpha beta gamma", max_length=6) == "alpha"


def test_truncation_keeps_whole_prefix():
    assert slugify("alpha beta gamma", max_length=8) == "alpha-be"


def test_is_idempotent():
    once = slugify("Mixed -- CASE, with punctuation!")
    assert slugify(once) == once
