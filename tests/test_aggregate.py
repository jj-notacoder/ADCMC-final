"""Aggregation: medians, unanimity, incomplete judgments, caps."""

from pda.aggregate import aggregate_criterion, exact_median  # module under test


def J(name, score, ctx=True):
    """A judgment record (score None = invalid)."""
    return {"judge": name, "family": name, "valid": score is not None, "score": score, "quote": f"q{name}" if score is not None else None, "section_ref": "3.1" if score is not None else None, "reason": "r", "context_flag": ctx, "rejection": None if score is not None else "quote_rejected:not_found", "attempts": []}  # minimal record


def test_two_judge_median_is_fractional(rubric):
    """Scores 2 and 3 give 2.5: score null in the integer field, score_exact 2.5, flagged."""
    r = aggregate_criterion(rubric.criterion("3.3"), [J("a", 2), J("b", 3)])  # aggregate
    assert r["score"] is None and r["score_exact"] == 2.5 and "fractional_median" in r["flags"]  # C1
    assert exact_median([1, 4, 4]) == 4 and exact_median([2, 3]) == 2.5  # odd and even


def test_disagreement_flag(rubric):
    """Judges 1 and 4 -> disagreement flag; median 2.5."""
    r = aggregate_criterion(rubric.criterion("4.2"), [J("a", 1), J("b", 4)])  # aggregate
    assert "judge_disagreement" in r["flags"] and r["score_exact"] == 2.5  # flagged


def test_unanimous_model_fail(rubric):
    """3.3 (max 0): every judge scores 0 -> automatic fail by panel unanimity."""
    r = aggregate_criterion(rubric.criterion("3.3"), [J("a", 0), J("b", 0), J("c", 0)])  # aggregate
    assert r["automatic_fail"]["decided_by"] == "panel_unanimous"  # fail


def test_non_unanimous_or_invalid_is_not_a_fail(rubric):
    """One judge above the max, or one invalid judge, blocks a model-proposed fail."""
    r = aggregate_criterion(rubric.criterion("3.2"), [J("a", 1), J("b", 1), J("c", 3)])  # median 1 but not unanimous
    assert r["automatic_fail"] is None and "auto_fail_not_unanimous" in r["flags"] and r["score"] == 1  # flagged, not failed
    r = aggregate_criterion(rubric.criterion("3.2"), [J("a", 0), J("b", 0), J("c", None)])  # invalid judge
    assert r["automatic_fail"] is None and r["score"] == 0  # invalid is not agreement


def test_found_failure_needs_unanimity(rubric):
    """9.2 scored 2 still fails when EVERY judge finds the failure in the text (D07 pattern)."""
    a, b = J("a", 2), J("b", 2)  # mid scores
    a["auto_fail_found"] = b["auto_fail_found"] = True  # both find mutual aid without agreement
    r = aggregate_criterion(rubric.criterion("9.2"), [a, b])  # aggregate
    assert r["automatic_fail"]["source"] == "found" and r["score"] == 2  # fail, score unchanged
    b["auto_fail_found"] = False  # one judge disagrees
    r = aggregate_criterion(rubric.criterion("9.2"), [a, b])  # aggregate
    assert r["automatic_fail"] is None and "auto_fail_not_unanimous" in r["flags"]  # flagged only


def test_context_restricted_fail(rubric):
    """7.1 fails only when every judge also reports the hazard as forecastable."""
    assert aggregate_criterion(rubric.criterion("7.1"), [J("a", 1), J("b", 0)])["automatic_fail"] is not None  # both forecastable
    assert aggregate_criterion(rubric.criterion("7.1"), [J("a", 1), J("b", 0, ctx=False)])["automatic_fail"] is None  # one says not forecastable


def test_incomplete_is_not_zero(rubric):
    """No valid judgment -> score None and status incomplete."""
    r = aggregate_criterion(rubric.criterion("6.2"), [J("a", None), J("b", None)])  # all invalid
    assert r["score"] is None and r["score_exact"] is None and r["score_status"] == "incomplete"  # never zero


def test_cap_and_found_fail(rubric):
    """A code cap lowers the median; a found fail stands whatever the score."""
    r = aggregate_criterion(rubric.criterion("5.1"), [J("a", 4), J("b", 4)], cap=(3, "missing ID"), found_fails=[{"criterion": "5.1", "reason": "RES-0489 missing"}])  # D04 pattern
    assert r["score"] == 3 and r["automatic_fail"]["source"] == "found" and any(f.startswith("capped_by_check") for f in r["flags"])  # cap + fail


def test_deterministic_and_absent(rubric):
    """Code scores need no judges; absence gives 0 and fires a score-based fail."""
    r = aggregate_criterion(rubric.criterion("10.4"), [], deterministic={"score": 0, "reason": "one language", "evidence": {}})  # 10.4 has no fail
    assert r["score"] == 0 and r["judge_scores"] == [] and r["automatic_fail"] is None  # deterministic
    r = aggregate_criterion(rubric.criterion("10.5"), [], absent=[{"type": "term_substring", "hits": []}])  # absent
    assert r["score"] == 0 and r["score_status"] == "absent" and r["quote"] is None  # no fabricated quote
    r = aggregate_criterion(rubric.criterion("6.2"), [], absent=[])  # absent comms plan (max 1)
    assert r["automatic_fail"]["decided_by"] == "code"  # deterministic fail
