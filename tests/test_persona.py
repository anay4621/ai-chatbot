import pytest
from persona import check_identity, CREATOR


@pytest.mark.parametrize(
    "question",
    [
        "Who is your creator?",
        "who made you",
        "Who built you?",
        "Who developed you?",
        "who's your maker",
    ],
)
def test_creator_questions_get_the_creator_name(question):
    assert CREATOR in check_identity(question)


@pytest.mark.parametrize(
    "question",
    ["What is Ohm's law?", "Explain transformers", "Who won the world cup?"],
)
def test_other_questions_go_to_the_model(question):
    assert check_identity(question) is None