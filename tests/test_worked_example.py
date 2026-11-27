"""Worked example from the REFERENCE criterion scores (arithmetic + rules + facility check).

Reference scores are a fixture; they never enter the model scoring path.
"""

from pda.checks import run_checks  # live facility check
from pda.pipeline import score_from_criteria  # arithmetic and verdict

from .conftest import T_EVAL, units_of  # helpers


def test_worked_example(ds, rubric, reference):
    """71.15, domain 8 = 50, flag on Section 3.2, Conditional, conditions in order."""
    scores = {c["id"]: c["score"] for c in reference["criteria"]}  # reference marks
    v = reference["plan_version"]  # 0.9-review
    plan = ds.plans[("PLN-WTR-001", v)]["en"]["plan"]  # English plan
    facts = run_checks(plan, units_of(ds, "PLN-WTR-001", v), units_of(ds, "PLN-WTR-001", v, "ar"), ds.links_for("PLN-WTR-001", v), ds, T_EVAL)  # code checks
    res = score_from_criteria(rubric, scores, facts["found_fails"], facts["facility_flags"])  # totals + verdict
    exp = reference["expected_outputs"]  # expected values from the pack
    assert res["total"] == 71.15 == exp["total"]  # total
    assert res["domain_scores"]["8"] == 50.0  # domain 8
    assert res["domain_scores"] == exp["domain_scores"]  # every domain
    assert res["weight_scored_4_pct"] == exp["weight_scored_4_pct"]  # 18.97
    assert facts["facility_flags"] == exp["facility_flags"]  # the false intake claim, from code
    assert facts["found_fails"] == [] and res["verdict"] == "Conditional" == exp["verdict_proposed"]  # verdict
    assert [c["criterion"] for c in res["conditions"]] == [c["criterion"] for c in exp["conditions"]]  # condition order
    assert res["conditions"][0]["text"] == exp["conditions"][0]["text"]  # intake claim first, same wording
