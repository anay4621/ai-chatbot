from quiz_generator import extract_json, is_valid

GOOD = {
    "question": "What is 2+2?",
    "options": ["3", "4", "5", "6"],
    "answer": 1,
    "explanation": "2+2 equals 4.",
}


def test_extract_json_ignores_chatter_and_markdown():
    reply = 'Sure! Here you go:\n```json\n[{"a": 1}]\n```\nHope it helps.'
    assert extract_json(reply) == [{"a": 1}]


def test_extract_json_returns_none_for_broken_json():
    assert extract_json("[{'a': 1,]") is None


def test_extract_json_returns_none_when_no_list():
    assert extract_json("I cannot do that.") is None


def test_valid_question_passes():
    assert is_valid(GOOD)


def test_wrong_number_of_options_fails():
    assert not is_valid({**GOOD, "options": ["a", "b", "c"]})


def test_answer_out_of_range_fails():
    assert not is_valid({**GOOD, "answer": 4})


def test_missing_question_fails():
    bad = {k: v for k, v in GOOD.items() if k != "question"}
    assert not is_valid(bad)