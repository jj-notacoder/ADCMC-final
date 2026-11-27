"""CPU engine v3 (cpu-0.3) contracts: typed governance evidence, structured
agreement coverage, explicit timing constraints, removal of the af_floor,
the CPU panel and archive preservation.  Paired positive/negative cases on
synthetic records; behaviour only (measured quality: EXPERIMENTS.md E30+)."""

import copy
import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from pda.evidence import extract
from pda.structured import agreement_coverage, governance_evidence, timing_constraints

ROOT = Path(__file__).resolve().parent.parent
D = date(2026, 9, 10)


def plan(sections, annexes=()):
    """Minimal plan record: [(ref, heading, text)] sections and annexes."""
    return {"plan_id": "PLN-TST-999", "version": "t", "language": "en",
            "sections": [{"section_ref": r, "heading": h, "text": t} for r, h, t in sections],
            "annexes": [{"annex_ref": r, "heading": h, "text": t} for r, h, t in annexes]}


def gov(sections, annexes=()):
    return governance_evidence(extract(plan(sections, annexes)))


# ---------------------------------------------------------------- governance

def test_heading_only_proves_nothing():
    g = gov([("8.2", "Distribution and version control", "")])
    assert g["exists"] == {"distribution": False, "version": False}
    assert {i["type"] for i in g["distribution"] + g["version"]} == {"heading"}


def test_heading_with_unrelated_logistics_text():
    g = gov([("8.2", "Distribution list", "Civil Defence starts the distribution of bottled water at H+6.")])
    assert g["exists"]["distribution"] is False


def test_generic_promise_is_not_content():
    g = gov([("8.2", "Distribution", "A distribution list will be prepared and copies will be sent to all entities.")])
    assert g["exists"]["distribution"] is False and any(i["type"] == "promise" for i in g["distribution"])


def test_genuine_content_without_a_heading():
    g = gov([("6.3", "Records", "The plan is sent to the Police, Civil Defence and the Municipality. Version 1.2 (20 January 2025) is current.")])
    assert g["exists"] == {"distribution": True, "version": True}
    assert all(i["start"] is not None and i["text"] for i in g["distribution"] + g["version"] if i["type"] == "content")  # spans kept


def test_real_annex_reference():
    g = gov([("8.2", "Document control", "Distribution by position is in Annex D.")], [("D", "Distribution list", "Director of Traffic; Duty Manager; Liaison Officer; Emergency Operations Centre Manager.")])
    assert g["exists"]["distribution"] is True and any(i["type"] == "xref" and i["target"] == "D" for i in g["distribution"])


def test_unavailable_annex_reference():
    g = gov([("8.2", "Document control", "Distribution by position is in Annex D.")])
    assert g["exists"]["distribution"] is False and any(i["type"] == "xref_unresolved" for i in g["distribution"])


def test_removed_body_with_surviving_heading(ds):
    from pda.mutations import m_governance_removed
    for key in [("PLN-AIR-014", "1.4"), ("PLN-HEAT-002", "1.2")]:
        g = governance_evidence(extract(m_governance_removed(ds.plans[key]["en"]["plan"])))
        assert g["exists"] == {"distribution": False, "version": False}, key


def test_distribution_of_water_is_not_a_distribution_list():
    g = gov([("6.2", "Logistics", "Bottled water distribution to 12 cooling centres is handled by Civil Defence; distribution of food parcels follows.")])
    assert g["exists"]["distribution"] is False


def test_count_rule_quotes_the_counted_span(env3):
    prec = env3.rows("PLN-HEAT-002", "1.2", "heading")
    row = next(r for r in prec["rows"] if r["cid"] == "10.3")
    assert row["evidence"]["evidence_type"] in ("content", "xref")
    units = {u["ref"]: u["text"] for u in prec["units"]}
    assert row["evidence"]["quote"] in units[row["evidence"]["ref"]]


# ---------------------------------------------------------------- agreements

def cov(text, annexes=()):
    return agreement_coverage(extract(plan([("6.2", "Resources and agreements", text)], annexes)), D)["reliances"]


def test_unrelated_agreement_with_same_entity_does_not_cover():
    r = cov("Bottled water from Al Sahil Health Authority under agreement SUP-HLT-2025-01. Neighbouring health authorities will send surge nursing staff as mutual aid when asked.")
    rel = [x for x in r if "nursing" in x["service_terms"]]
    assert rel and rel[0]["status"] == "unaddressed" and "different service" in rel[0]["why"]


def test_partial_service_coverage_is_unresolved():
    r = cov("Nursing staff from neighbouring health authorities are provided under mutual-aid agreement MAA-HLT-2024-01. Neighbouring health authorities will send ambulances and nursing staff as mutual aid.")
    rel = [x for x in r if "ambulance" in x["service_terms"]]
    assert rel and rel[0]["status"] == "unresolved"


def test_explicit_exclusion():
    r = cov("Nursing staff from neighbouring health authorities under mutual-aid agreement MAA-HLT-2024-01, excluding ambulance crews. Neighbouring health authorities will send ambulance crews as mutual aid.")
    rel = [x for x in r if "ambulance" in x["service_terms"]]
    assert rel and rel[0]["status"] == "unaddressed" and "excludes" in rel[0]["why"]


def test_proposed_unsigned_agreement_is_not_in_force():
    r = cov("Neighbouring health authorities will send nursing staff as mutual aid under a proposed agreement that is not yet signed.")
    assert r and r[0]["status"] == "unaddressed"


def test_covered_request_elsewhere_keeps_actor():
    r = cov("The Emergency Operations Centre Duty Officer requests nursing staff from neighbouring health authorities as mutual aid. Nursing staff from neighbouring health authorities are provided under mutual-aid agreement MAA-HLT-2024-01.")
    req = [x for x in r if x["actor"]]
    assert req and req[0]["status"] == "covered" and "officer" not in req[0]["provider_terms"]


def test_ambiguous_request_is_unresolved_not_failed():
    r = cov("The Duty Officer requests mutual aid. Nursing staff from neighbouring health authorities are provided under mutual-aid agreement MAA-HLT-2024-01.")
    req = [x for x in r if x["actor"]]
    assert req and req[0]["status"] == "unresolved"


def test_agreement_in_missing_annex_is_unresolved():
    r = cov("Neighbouring health authorities will send nursing staff as mutual aid under the agreements in Annex E.")
    assert r and r[0]["status"] == "unresolved" and "Annex E" in r[0]["why"]


def test_expired_only_agreement_is_unresolved():
    r = cov("Nursing staff from neighbouring health authorities are provided under mutual-aid agreement MAA-HLT-2020-01, valid until 31 December 2024. Neighbouring health authorities will send nursing staff as mutual aid.")
    rel = [x for x in r if not x["clause"].startswith("Nursing staff from")]
    assert rel and rel[0]["status"] == "unresolved" and "expired" in rel[0]["why"]


def test_negated_reliance_is_not_reliance():
    assert cov("No mutual aid from neighbouring authorities is expected for this hazard.") == []


def test_d07_still_fails(ds):
    r = agreement_coverage(extract(ds.plans[("PLN-HEAT-002", "1.2-D07")]["en"]["plan"]), D)["reliances"]
    assert [x["status"] for x in r if "nursing" in x["service_terms"]] == ["unaddressed"]


# -------------------------------------------------------------------- timing

def tc(text):
    pe = extract(plan([("3.4", "Phase 2: Onset", text)]))
    return timing_constraints(pe, ["3.4"])


def test_start_after_own_deadline_is_a_contradiction():
    assert [x["kind"] for x in tc("From H+12 the team opens the hall, which must be open by H+6.")] == ["start_after_deadline"]


def test_reordered_sentences_and_deadlines_are_not_contradictions():
    assert tc("By H+12 the hall is open. From H+6 the team prepares the hall.") == []
    assert tc("At H+0 the manager opens the centre and staffs it by H+6.") == []
    assert tc("At H+2 team A starts. At H+2 team B starts.") == []


def test_action_before_the_event_it_follows():
    assert [x["kind"] for x in tc("At H+2 the team returns after the evacuation that ends at H+6.")] == ["before_the_event_it_follows"]


# ----------------------------------------------------- floor removal, panel

@pytest.fixture(scope="module")
def env3(ds, cfg_base, tmp_path_factory):
    from pda.cpu_experiments import Env
    from pda.evaluation import GoldStore
    cfg, base = cfg_base
    cfg = copy.deepcopy(cfg)
    cfg["cpu"]["feature_cache_dir"] = str(tmp_path_factory.mktemp("fc_v3"))
    gold = GoldStore(str(base / cfg["dataset"]["root"] / "gold" / "gold_scores.json"), str(ROOT / "splits" / "gold_split.json"))
    return Env(ds, cfg, base, gold, tmp_path_factory.mktemp("root_v3"))


def test_estimate_alone_keeps_its_fail_without_a_floor(env3, cfg_base):
    from pda.cpu_model import finalize
    cfg, _ = cfg_base
    prec = env3.rows("PLN-HEAT-002", "1.2", "heading")
    preds = {c: 3 for c in env3.ds.rubric.criterion_ids} | {"3.5": 0}
    fin = finalize(prec, preds, env3.ds.rubric, cfg, "apply", ("key", "coverage", "count", "sequence", "af_floor"))
    assert fin["criteria"]["3.5"]["score"] == 0 and "3.5" in [a["criterion"] for a in fin["automatic_fails"]]  # 'af_floor' no longer exists


def test_panel_median_unanimity_and_truthful_judges(env3, cfg_base):
    from fractions import Fraction
    from pda.cpu_experiments import BY_NAME, assessment
    from pda.cpu_model import PanelModel, finalize, fit_full
    cfg, _ = cfg_base
    with pytest.raises(ValueError):
        PanelModel([{"name": "a", "model": "ordinal"}, {"name": "b", "model": "ordinal", "C": 1.0}])  # one lineage twice is not a panel
    prec = env3.rows("PLN-HEAT-002", "1.2", "heading")
    preds = {c: {"median": Fraction(3), "members": [3, 3, 3], "names": ["lin", "tree", "rule"]} for c in env3.ds.rubric.criterion_ids}
    preds["3.5"] = {"median": Fraction(1), "members": [0, 1, 2], "names": ["lin", "tree", "rule"]}  # median at the fail maximum, not unanimous
    preds["4.4"] = {"median": Fraction(5, 2), "members": [2, 3], "names": ["lin", "tree"]}  # even panel -> x.5
    fin = finalize(prec, preds, env3.ds.rubric, cfg, "apply", ())
    assert "3.5" not in [a["criterion"] for a in fin["automatic_fails"]]
    assert "auto_fail_not_unanimous" in fin["criteria"]["3.5"]["flags"] and "judge_disagreement" in fin["criteria"]["3.5"]["flags"]
    assert fin["criteria"]["3.5"]["score"] == 1  # the mark is not raised to escape the fail
    assert fin["criteria"]["4.4"]["score"] is None and fin["criteria"]["4.4"]["score_exact"] == 2.5
    conf = BY_NAME["v3-panel-ltr"]
    m = fit_full(env3.dev_rows("heading"), env3.labels, conf)
    card = assessment(env3, prec, m, conf, {"artifact_sha256": "sha256:" + "0" * 64})
    assert [j["family"] for j in card["judges"]] == ["cpu:linear-ordinal-logistic (scikit-learn)", "cpu:tree-ensemble-extra-trees (scikit-learn)", "cpu:deterministic-facet-rules"]
    assert all(len(c["judge_scores"]) == 3 for c in card["criteria"] if c["score_status"] == "cpu_panel_median")
    assert card["scorecard_schema_check"]["valid"] is True and card["official_scorecard"] is False
    assert "organiser confirmation" in card["competition_panel_compliance"]


