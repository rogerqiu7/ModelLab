from study_materials.phase3.metrics import (
    exact_match,
    normalized_exact_match,
    numeric_match,
    json_match
)


def test_exact_match():

    assert exact_match("Paris", "Paris") == 1
    assert exact_match("Paris", "London") == 0

    # Exact match must preserve capitalization.
    assert exact_match("cold", "COLD") == 0


def test_normalized_match():

    # Factual evaluation should tolerate simple formatting.
    assert normalized_exact_match("PARIS.", "Paris") == 1

    # Wrong answers must still fail.
    assert normalized_exact_match("London", "Paris") == 0


def test_numeric_match():

    assert numeric_match("$6", "6") == 1
    assert numeric_match("6.00", "6") == 1

    # Decimal points must not be removed.
    assert numeric_match("1.5", "15") == 0

    # Preserve the distinction between positive and negative.
    assert numeric_match("-5", "5") == 0

    # Reject ambiguous answers.
    assert numeric_match("It could be 5 or 6", "6") == 0


def test_json_match():

    assert json_match(
        '{"status": "ok"}',
        '{"status":"ok"}'
    ) == 1

    assert json_match(
        '{"a": 1, "b": 2}',
        '{"b": 2, "a": 1}'
    ) == 1

    assert json_match(
        '{"status":"failed"}',
        '{"status":"ok"}'
    ) == 0

    assert json_match(
        "not valid JSON",
        '{"status":"ok"}'
    ) == 0