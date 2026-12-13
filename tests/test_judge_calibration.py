"""The calibration utility does not invent or accept missing human labels."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from calibrate_judge import expected_rows, inspect_labels


def test_two_reviewer_agreement_and_false_positives():
    result = [{"scenario": "normal", "trial": 1, "judge_checks": [
        {"criterion": "correct", "verdict": "pass"},
        {"criterion": "grounded", "verdict": "fail"},
    ]}]
    expected = expected_rows(result)
    rows = [dict(expected[0], reviewer_a="fail", reviewer_b="fail"),
            dict(expected[1], reviewer_a="fail", reviewer_b="pass")]
    stats = inspect_labels(rows, expected)
    assert stats["total_criteria"] == 2
    assert stats["reviewed_by_two"] == 2
    assert stats["human_agreements"] == 1
    assert stats["judge_false_passes"] == 1
    assert len(stats["human_disagreements"]) == 1
    assert len(stats["judge_disagreements"]) == 1
    key, human, judge = stats["judge_disagreements"][0]
    assert key[:2] == ("normal", "1")
    assert (human, judge) == ("fail", "pass")
