import json

import pytest

from paperclip_crew import TemplateLLM
from paperclip_crew.roles import parse_verdict
from paperclip_crew.rubric import CRITERIA, parse_review
from paperclip_crew.simulate import run_crew

GOOD = {"accuracy": 5, "coverage": 4, "clarity": 4, "grounding": 4}


def test_parses_fenced_json_with_surrounding_text():
    text = "Here is my review:\n```json\n" + json.dumps({"scores": GOOD, "feedback": {"clarity": "ok"}}) + "\n```\nThanks"
    r = parse_review(text)
    assert r.scores == GOOD and r.feedback == {"clarity": "ok"}
    assert r.verdict(4) == "approve"


def test_verdict_is_computed_not_trusted():
    # Model claims approval in prose, but one criterion is below the pass mark.
    text = "VERDICT: APPROVE\n" + json.dumps({"scores": dict(GOOD, grounding=2)})
    assert parse_verdict(text) == "revise"
    assert parse_review(text).failing(4) == ["grounding"]


@pytest.mark.parametrize(
    "scores",
    [
        {k: 4 for k in list(CRITERIA)[:-1]},          # missing a criterion
        dict(GOOD, clarity=6),                          # out of range
        dict(GOOD, accuracy="high"),                    # wrong type
        dict(GOOD, coverage=True),                      # bool is not a score
    ],
)
def test_invalid_rubrics_are_rejected(scores):
    assert parse_review(json.dumps({"scores": scores})) is None


def test_falls_back_to_verdict_line_without_json():
    assert parse_verdict("VERDICT: APPROVE\nlooks good") == "approve"
    assert parse_verdict("not json { broken") == "unclear"


def test_pass_score_is_configurable():
    r = parse_review(json.dumps({"scores": GOOD}))
    assert r.verdict(4) == "approve"
    assert r.verdict(5) == "revise"


def test_review_comment_shows_table_and_feedback_reaches_writer():
    issue, comments, _, _ = run_crew("Explain vector search", TemplateLLM(reject_first=True))
    assert issue["status"] == "done"
    first_review = comments[2]["body"]
    assert "VERDICT: REVISE" in first_review
    assert "| coverage | 3/5 ✗ | Needs a concrete example" in first_review
    assert "VERDICT: APPROVE" in comments[4]["body"]
