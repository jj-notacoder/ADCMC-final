"""Planted-defect catalogue through the full pipeline.

CODE-decided defects (D03, D04, D09, D10): scripted judges return the Pass
baseline marks, i.e. they MISS the defect; the expected result must still
appear, proving code alone catches it.

JUDGE-decided defects (D01, D02, D05-D08): scripted judges return the
indicative changed marks unanimously; this verifies aggregation, unanimity
and the verdict path.  Whether real models detect these defects is measured
by `pda dev-eval`, not here.
"""

import copy  # config copy
import json  # expectations

import pytest  # parametrisation

from pda.pipeline import assess_plan  # pipeline

from .conftest import PACK  # pack path

EXP = json.loads((PACK / "defects" / "expected_results.json").read_text(encoding="utf-8"))  # binding expectations
CODE_DECIDED = {"D03", "D04", "D09", "D10"}  # caught by deterministic checks


@pytest.mark.parametrize("d", EXP["defects"], ids=[d["id"] for d in EXP["defects"]])
def test_defect_expected_result(d, ds, cfg_base, scripted_judge):
    """Each defect gives its binding expected result."""
    cfg, base = cfg_base  # config
    cfg = copy.deepcopy(cfg)  # do not mutate the fixture
    cfg["retrieval"]["mode"] = "full"  # every section visible to the scripted judges
    marks = dict(EXP["baseline"]["scores"])  # Pass-plan marks
    if d["id"] not in CODE_DECIDED:  # judges detect the defect
        marks.update(d["indicative_scores_changed"])  # indicative marks
    table = {c: (s, None, None) for c, s in marks.items()}  # quote: first sentence shown (valid)
    found = set(d["indicative_automatic_fails"]) if d["id"] not in CODE_DECIDED else set()  # judge-decided fails reported as found
    judges = [scripted_judge(n, f"fam-{n}", table, found=found) for n in "abc"]  # three families, unanimous
    card, _ = assess_plan(ds, cfg, base, d["plan_id"], d["plan_version"], judges)  # run
    crit = {c["id"]: c for c in card["criteria"]}  # by ID
    fails = {a["criterion"] for a in card["automatic_fails"]}  # confirmed fails
    if d["expected_result_type"] == "automatic_fail":  # e.g. "3.2 automatic fail"
        assert d["criterion"] in fails and card["verdict_proposed"] == "Refused"  # fail -> Refused
    elif d["expected_result_type"] == "max_score":  # e.g. "4.3 scores 1 or less"
        assert crit[d["criterion"]]["score_exact"] <= d["max_score"]  # ceiling respected
    else:  # facility flag; verdict capped at Conditional
        assert card["facility_flags"] == d["indicative_facility_flags"] and card["verdict_proposed"] == "Conditional"  # flag + cap
