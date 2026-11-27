"""Split manifest integrity, holdout guard, and metric arithmetic."""

import json  # manifest

import pytest  # test framework

from pda.evaluation import GoldStore, clopper_pearson, evaluate, qwk  # module under test

from .conftest import PACK, ROOT  # paths

SPLIT = ROOT / "splits" / "gold_split.json"  # frozen manifest
GOLD = PACK / "gold" / "gold_scores.json"  # labels


def test_split_is_disjoint_complete_and_grouped():
    """Halves are disjoint, cover all 12 plans, and every language file sits with its plan."""
    m = json.loads(SPLIT.read_text(encoding="utf-8"))  # manifest
    dev, lock = set(m["development"]), set(m["locked"])  # halves
    assert not dev & lock and len(dev) == len(lock) == 6  # disjoint halves of 6
    files = {f for f in m["plan_file_sha256"]}  # every plan file
    for f in files:  # each file belongs to exactly one half via its plan ID
        pid = f.split("/")[-1].split(".")[0]  # PLN-XXX-000
        assert (pid in dev) != (pid in lock)  # exactly one half


def test_locked_labels_guarded():
    """Locked labels cannot be read without the explicit flag."""
    g = GoldStore(str(GOLD), str(SPLIT))  # default guard
    with pytest.raises(PermissionError):  # holdout protected
        g.label(g.split["locked"][0])  # attempt
    with pytest.raises(PermissionError):  # IDs protected too
        g.ids("locked")  # attempt
    assert g.label(g.ids("development")[0])["plan_id"]  # dev labels allowed


def test_qwk_values():
    """Perfect agreement = 1; half-steps are their own category; constant slices are undefined."""
    assert qwk([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])[0] == pytest.approx(1.0)  # perfect
    assert qwk([2, 2, 2], [2, 2, 2]) == (None, 3)  # undefined, n reported
    k_half = qwk([2, 3, 4, 1], [2.5, 3, 4, 1])[0]  # one half-step miss
    k_full = qwk([2, 3, 4, 1], [3, 3, 4, 1])[0]  # one full-step miss
    assert k_full < k_half < 1  # half-step costs less than a full step, not rounded


def test_clopper_pearson():
    """Known values: 0/5 -> (0, 0.5218); 1/5 -> (0.0051, 0.7164)."""
    lo, hi = clopper_pearson(0, 5)  # zero false passes in five plans
    assert lo == 0 and hi == pytest.approx(0.5218, abs=1e-3)  # weak evidence
    lo, hi = clopper_pearson(1, 5)  # one false pass
    assert lo == pytest.approx(0.00505, abs=1e-4) and hi == pytest.approx(0.7164, abs=1e-3)  # wide interval


def test_false_pass_counting(rubric):
    """Refused->Conditional, Conditional->Pass are false passes; downgrades are over-strict."""
    hs = {c: 3 for c in rubric.criterion_ids}  # dummy scores
    rows = [  # four plans
        {"plan_id": "a", "human_scores": hs, "system_scores": hs, "human_verdict": "Refused", "system_verdict": "Conditional", "human_total": 60, "system_total": 70, "human_auto_fails": [], "system_auto_fails": []},  # false pass
        {"plan_id": "b", "human_scores": hs, "system_scores": hs, "human_verdict": "Conditional", "system_verdict": "Pass", "human_total": 75, "system_total": 82, "human_auto_fails": [], "system_auto_fails": []},  # false pass
        {"plan_id": "c", "human_scores": hs, "system_scores": hs, "human_verdict": "Pass", "system_verdict": "Conditional", "human_total": 85, "system_total": 78, "human_auto_fails": [], "system_auto_fails": []},  # over-strict
        {"plan_id": "d", "human_scores": hs, "system_scores": hs, "human_verdict": "Refused", "system_verdict": "Refused", "human_total": 50, "system_total": 50, "human_auto_fails": ["2.1"], "system_auto_fails": ["2.1"]},  # agree
    ]
    m = evaluate(rows, rubric)  # metrics
    assert m["false_pass"]["count"] == 2 and m["false_pass"]["rate"] == 0.5 and m["over_strict"]["count"] == 1  # counts
    assert m["confusion"]["Refused"]["Conditional"] == 1 and m["auto_fail"]["recall"] == 1.0  # matrix + AF recall
