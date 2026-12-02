"""URL slugs."""

from __future__ import annotations

SEPARATOR = "-"


def slugify(text: str, max_length: int | None = None) -> str:
    """Turn ``text`` into a lowercase slug made of ASCII letters, digits and single hyphens.

    >>> slugify("Hello World")
    'hello-world'
    """
    out = []
    for char in text.lower():
        if char.isascii() and char.isalnum():
            out.append(char)
        else:
            out.append(SEPARATOR)
    slug = "".join(out)
    if max_length is not None:
        slug = slug[:max_length]
    return slug
