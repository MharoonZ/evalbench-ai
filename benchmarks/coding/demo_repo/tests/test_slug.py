from textkit.slug import slugify


def test_lowercases_and_joins_words():
    assert slugify("Hello World") == "hello-world"


def test_keeps_digits():
    assert slugify("Version 2 released") == "version-2-released"


def test_single_word_is_unchanged():
    assert slugify("textkit") == "textkit"


def test_max_length_truncates():
    assert slugify("alpha beta gamma", max_length=10) == "alpha-beta"


def test_collapses_repeated_separators():
    # reported bug: punctuation followed by a space used to give "hello--world"
    assert slugify("Hello, World") == "hello-world"
