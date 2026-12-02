"""Held-out tests for the duration-compound task (never shown to the candidate)."""

import pytest

from textkit.duration import parse_duration


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("1h30m", 5400),
        ("1h30m15s", 5415),
        ("2m30s", 150),
        ("1d", 86400),
        ("1d2h", 93600),
        ("1h 30m", 5400),
        (" 1H 5S ", 3605),
    ],
)
def test_compound_durations(text, seconds):
    assert parse_duration(text) == seconds


def test_single_units_still_work():
    assert parse_duration("90s") == 90
    assert parse_duration("2h") == 7200


def test_bare_number_is_still_seconds():
    assert parse_duration("10") == 10


@pytest.mark.parametrize("text", ["", "h", "abc", "5x", "1.5h", "1h30", "h1", "-5m"])
def test_invalid_input_raises(text):
    with pytest.raises(ValueError):
        parse_duration(text)


def test_repeated_unit_is_rejected():
    with pytest.raises(ValueError):
        parse_duration("1h1h")


def test_units_must_go_from_largest_to_smallest():
    with pytest.raises(ValueError):
        parse_duration("30m1h")
