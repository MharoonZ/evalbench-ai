import pytest

from textkit.duration import format_duration, parse_duration


def test_seconds():
    assert parse_duration("90s") == 90


def test_minutes():
    assert parse_duration("5m") == 300


def test_hours():
    assert parse_duration("2h") == 7200


def test_bare_number_is_seconds():
    assert parse_duration("45") == 45


def test_surrounding_whitespace_and_case():
    assert parse_duration(" 3M ") == 180


def test_rejects_unknown_unit():
    with pytest.raises(ValueError):
        parse_duration("5x")


def test_format_round_trip_for_single_units():
    assert format_duration(parse_duration("2h")) == "2h"


def test_compound_duration():
    # requested feature: several units in one string
    assert parse_duration("1h30m") == 5400
