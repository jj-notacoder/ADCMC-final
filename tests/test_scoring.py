"""Verdict-rule fixtures from the brief, boundaries, and scoring arithmetic."""

from fractions import Fraction  # exact values

import pytest  # parametrised tests

from pda import scoring as S  # module under test

CASES = [  # total, lowest domain, automatic fail, % weight scored 4, facility flag, verdict (technical brief table)
    (82, 65, False, 25, False, "Pass"),
    (82, 55, False, 25, False, "Conditional"),
    (85, 70, False, 15, False, "Conditional"),
    (85, 70, False, 25, True, "Conditional"),
    (70, 45, False, 10, False, "Conditional"),
    (70, 35, False, 10, False, "Refused"),
    (90, 70, True, 30, False, "Refused"),
    (60, 50, False, 10, False, "Refused"),
]


@pytest.mark.parametrize("total,low,fail,w4,flag,expected", CASES)
def test_verdict_fixtures(rubric, total, low, fail, w4, flag, expected):
    """The eight brief fixtures, read through the rubric's own verdict rules."""
    assert S.propose_verdict(total, low, fail, w4, flag, rubric.verdict_rules) == expected  # exact verdict


@pytest.mark.parametrize("total,low,w4,expected", [
    (80, 60, 20, "Pass"),  # every Pass threshold met exactly (>=)
    (Fraction(7999, 100), 60, 20, "Conditional"),  # 79.99 is below 80
    (80, Fraction(5999, 100), 20, "Conditional"),  # one domain just under 60
    (80, 60, Fraction(1999, 100), "Conditional"),  # weight at 4 just under 20 %
    (65, 40, 0, "Conditional"),  # Conditional thresholds met exactly
    (Fraction(6499, 100), 40, 0, "Refused"),  # total just under 65
    (70, Fraction(3999, 100), 0, "Refused"),  # ONE domain under 40 already refuses
])
def test_boundaries(rubric, total, low, w4, expected):
    """Inclusive thresholds on exact values."""
    assert S.propose_verdict(total, low, False, w4, False, rubric.verdict_rules) == expected  # boundary policy


def test_facility_flag_never_upgrades(rubric):
    """A facility flag caps Pass at Conditional but cannot lift a Refused plan."""
    assert S.propose_verdict(60, 50, False, 30, True, rubric.verdict_rules) == "Refused"  # stays refused
    assert S.propose_verdict(90, 70, True, 30, True, rubric.verdict_rules) == "Refused"  # fail + flag stays refused


def test_domain_scores_with_fractional_medians(rubric):
    """A 2.5 median enters the domain mean unrounded."""
    scores = {c: 3 for c in rubric.criterion_ids}  # all 3
    scores["8.1"] = 2.5  # one fractional median in domain 8 (4 criteria)
    ds = S.domain_scores(rubric, scores)  # compute
    assert ds["8"] == Fraction(100) * Fraction(23, 8) / 4  # mean (3+3+3+2.5)/4 = 2.875 -> 71.875
    assert S.present(ds["8"]) == 71.88  # display rounding only (half up)


def test_incomplete_scores_raise(rubric):
    """A missing criterion score is never averaged as zero."""
    scores = {c: 3 for c in rubric.criterion_ids}  # all 3
    scores["5.2"] = None  # incomplete
    with pytest.raises(S.IncompleteScores):  # must refuse
        S.domain_scores(rubric, scores)  # compute


def test_weight_scored_4(rubric):
    """Only final scores of exactly 4 count; 3.5 does not."""
    scores = {c: 3 for c in rubric.criterion_ids}  # baseline
    scores["5.1"] = 4  # domain 5: 14/4 = 3.5 weight
    scores["1.1"] = 4  # domain 1: 8/5 = 1.6 weight
    scores["2.1"] = 3.5  # not a 4
    assert S.weight_scored_4_pct(rubric, scores) == Fraction(51, 10)  # 3.5 + 1.6 = 5.1 %


def test_near_threshold_flags_inclusive(rubric):
    """'Within 3 points' is inclusive on both sides."""
    ds = {d["id"]: Fraction(75) for d in rubric.domains}  # all domains safe
    ds["3"] = Fraction(57)  # exactly 3 below 60
    flags = S.near_threshold_flags(rubric, Fraction(68), ds, 3)  # total exactly 3 above 65
    assert "total_near_65.0" in flags and "domain_3_near_60.0" in flags  # both flagged
    assert not S.near_threshold_flags(rubric, Fraction(6801, 100), {"1": Fraction(75)}, 3)  # 68.01 is outside the band


def test_conditions_order_and_refused(rubric):
    """Facility flags first, then 8.4, then the rest; Refused plans get none."""
    scores = {c: 3 for c in rubric.criterion_ids}  # baseline
    scores.update({"1.3": 2, "8.4": 2, "9.3": 2.5})  # three criteria below 3
    flag = {"section_ref": "3.2", "asset_id": "AST-0001", "claim": {"field": "sub_asset:SA-INTAKE.units", "value": 2}, "record_value": 1}  # facility flag
    conds = S.build_conditions(rubric, scores, [flag], "Conditional")  # build
    assert [c["criterion"] for c in conds] == [None, "8.4", "1.3", "9.3"]  # reference order; 2.5 counts as below 3
    assert all(c["owner"] is None and c["due"] is None for c in conds)  # left for the reviewer
    assert S.build_conditions(rubric, scores, [flag], "Refused") == []  # Refused: no conditions
