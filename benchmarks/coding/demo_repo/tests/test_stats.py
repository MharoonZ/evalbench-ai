from textkit.stats import word_counts, words


def test_words_are_lowercased():
    assert words("The cat. THE dog!") == ["the", "cat", "the", "dog"]


def test_word_counts():
    assert word_counts("a b a") == {"a": 2, "b": 1}


def test_empty_text():
    assert word_counts("") == {}
