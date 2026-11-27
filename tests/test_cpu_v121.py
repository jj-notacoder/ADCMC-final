"""cpu-1.2.1 patch: clause-aware scenario exclusions (2.1), with positive controls.

Developer-authored wording; no plan is special-cased."""

import hashlib
import json
from pathlib import Path

import pytest

from pda.cpu_experiments import PROFILES
from pda.cpu_model import finalize, plan_rows
from pda.evidence import _hazard_coverage, extract, scenario_consistency
from pda.features import AnchorSpace

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("text,covered,excluded", [
    # exclusions stated after the hazard (the bug)
    ("Flooding is not addressed by this plan.", set(), {"flood"}),
    ("Flooding falls outside this plan's scope.", set(), {"flood"}),
    ("Flooding and dust storms are not covered.", set(), {"flood", "dust"}),  # coordinated hazards share the predicate
    ("Flooding is not covered by this plan, however dust storms are.", {"dust"}, {"flood"}),  # contrast ends the clause
    # exclusions stated before the hazard (kept from cpu-1.2)
    ("This plan addresses flooding, but not chemical releases.", {"flood"}, {"chemical"}),
    ("This plan does not address dust storms.", set(), {"dust"}),
    ("This plan excludes flooding.", set(), {"flood"}),
    # positive controls: coverage preserved
    ("This plan addresses flooding, but not industrial fires.", {"flood"}, set()),
    ("Flooding does not prevent activation of this plan.", {"flood"}, set()),
    ("The plan addresses not only flooding but also chemical releases.", {"flood", "chemical"}, set()),
    ("Industrial fires are excluded; flooding is covered.", {"flood"}, set()),
    ("Chemical releases are excluded; flooding is covered.", {"flood"}, {"chemical"}),
    ("Dust storms do not usually last more than 12 hours.", {"dust"}, set()),
    ("Dust storms are covered and flooding is not addressed.", {"dust"}, {"flood"}),
    ("Flooding brings dust storms that are not covered.", {"flood"}, {"dust"}),  # a verb between hazards is not coordination
])
def test_exclusions_follow_the_clause_and_the_coverage_predicate(text, covered, excluded):
    counts, _ = _hazard_coverage(text)
    assert set(counts) == covered and not (set(counts) & excluded)


def test_unresolved_negation_near_coverage_wording_is_flagged_not_asserted():
    counts, unsure = _hazard_coverage("Flooding is not the primary focus of this plan's scope.")
    assert counts == {"flood": 1} and unsure is True  # counted as covered; the reviewer is told
    assert _hazard_coverage("Flooding does not prevent activation of this plan.")[1] is False  # a negation not about coverage
    assert _hazard_coverage("Flooding is covered.")[1] is False


def _plan(scope, title="Dust Storm Plan", purpose="This plan answers risk register entry RSK-DST-001, a severe dust storm."):
    return {"plan_id": "PLN-TST-950", "version": "t", "title_en": title, "title_ar": "خطة", "language": "en", "risk_id": "RSK-DST-001", "approval_status": "draft", "owner": "Owner", "expiry": "2027-12-31", "drafted_by_model": None, "annexes": [],
            "sections": [{"section_ref": "1.1", "heading": "Purpose", "text": purpose}, {"section_ref": "1.2", "heading": "Scope and scenario", "text": scope}]}


def test_post_hazard_exclusion_restores_the_different_scenario_signal():
    p = _plan("Dust storms fall outside this plan's scope. Hazard: flash flooding. Rain floods underpasses. Wadi flooding closes roads.", purpose="This plan answers risk register entry RSK-DST-001.")
    assert scenario_consistency(p, extract(p), scoped=True)["share_registered"] == 0.0  # cpu-1.2 counted the excluded 'dust' (share 0.14)


def test_secondary_hazard_handling_is_preserved():
    p = _plan("Hazard: a dust storm. Dust closes roads. A power outage may follow if dust trips the lines. Flooding is not covered by this plan.")
    r = scenario_consistency(p, extract(p), scoped=True)
    assert r["scenario_counts"] == {"dust": 3, "power": 2} and abs(r["share_registered"] - 0.6) < 1e-9  # the secondary hazard still counts; the excluded one does not


def test_uncertainty_becomes_a_review_flag_and_never_a_score(ds, cfg_base):
    cfg, base = cfg_base
    p = _plan("Hazard: a dust storm. Dust closes roads. Sand storms last 12 hours. Flooding is not the primary focus of this plan's scope.")
    pr = plan_rows(ds, cfg, base, p["plan_id"], p["version"], "heading_a3", AnchorSpace(ds.rubric), record=(p, None, []))
    assert pr["facts"]["cpu"]["scenario"]["negation_uncertain"] is True and any(f.startswith("scenario_negation_uncertain") for f in pr["facts"]["review_flags"])
    q = _plan("Hazard: a dust storm. Dust closes roads. Sand storms last 12 hours. Flooding is a separate plan.")
    qr = plan_rows(ds, cfg, base, q["plan_id"], q["version"], "heading_a3", AnchorSpace(ds.rubric), record=(q, None, []))
    assert next(r for r in pr["rows"] if r["cid"] == "2.1")["features"]["chk_scenario_share"] == next(r for r in qr["rows"] if r["cid"] == "2.1")["features"]["chk_scenario_share"] == 1.0
    preds = {r["cid"]: 2 for r in pr["rows"]}
    assert finalize(pr, preds, ds.rubric, cfg)["automatic_fails"] == []  # no fail from an uncertain reading


