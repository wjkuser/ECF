from ecf.metrics.answers import extract_answer, is_correct, parse_gold_answers


def test_answer_prefix_and_special_token_cleanup() -> None:
    assert extract_answer("Answer: 42<|im_end|>") == "42"


def test_numeric_and_text_scoring_matches_released_protocol() -> None:
    assert is_correct("20,000", ["20000"])
    assert is_correct("New York", ["York"])
    assert is_correct("yes", ["yes"])
    assert not is_correct("yes or no", ["yes"])


def test_gold_parser_does_not_treat_commas_as_tuple_syntax() -> None:
    assert parse_gold_answers("20,000") == ["20,000"]
