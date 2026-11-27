"""cpu-0.7 evidence-eligibility contracts (REPAIR_CHECKLIST.md R04/R05/R07).

Paired cases on a real development plan record edited in memory: ineligible
material must not move the mark-relevant features, genuine evidence must still
count, and the legacy 'heading' representation must be unchanged."""

import copy
import re

import pytest

from pda.cpu_model import finalize, plan_rows
from pda.evidence import detect, sentence_kind
from pda.features import AnchorSpace

PID, VER = "PLN-FLD-011", "2.0"


@pytest.fixture(scope="module")
def ctx(ds, cfg_base):
    cfg, base = cfg_base
    plan = ds.plans[(PID, VER)]["en"]["plan"]
    return ds, cfg, base, plan, ds.links_for(PID, VER), AnchorSpace(ds.rubric)


def row(ctx, plan, cid, mode="heading_elig"):
    ds, cfg, base, _, links, anchors = ctx
    return next(r for r in plan_rows(ds, cfg, base, PID, VER, mode, anchors, record=(plan, None, links))["rows"] if r["cid"] == cid)


def training(plan, body, heading=None, drop_elsewhere=True):
    p = copy.deepcopy(plan)
    for u in p["sections"] + p["annexes"]:
        if re.search(r"training|exercise", u["heading"], re.I):
            u["text"] = body
            if heading:
                u["heading"] = heading
        elif drop_elsewhere:
            u["text"] = " ".join(x for x in re.split(r"(?<=[.])\s+", u["text"]) if not re.search(r"\btraining\b|\bexercis\w*|\bdrills?\b|\btabletop\b", x, re.I))
    return p


def append(plan, heading_rx, sentence):
    p = copy.deepcopy(plan)
    u = next(u for u in p["sections"] + p["annexes"] if re.search(heading_rx, u["heading"], re.I))
    u["text"] = (u["text"] + " " + sentence).strip()
    return p


# ---------------------------------------------------------------- sentence kinds

@pytest.mark.parametrize("text,heading,kind", [
    ("Terms such as roster, audit and dependency analysis are explained in the municipal glossary.", "Scope", "term_or_definition"),
    ("A dependency analysis is a study of how the failure of one service affects others.", "Scope", "term_or_definition"),
    ("In this plan, Level 2 means rainfall above 50 mm in 3 hours at the city gauge.", "Activation", "substantive"),
    ("Resources are listed in Annex B.", "Resources", "substantive"),
    ("Purpose; Training and exercises.", "Contents", "contents"),
])
def test_sentence_kind(text, heading, kind):
    m, f, *_ = detect(text)
    assert sentence_kind(text, m, f, heading) == kind


# ------------------------------------------------------------- R04 headings

def test_bare_heading_is_mention_only_and_capped(ctx):
    r = row(ctx, training(ctx[3], ""), "10.5")
    assert r["eligibility"]["mention_only"] and r["rule_level"] <= 1
    ds, cfg = ctx[0], ctx[1]
    prec = {"rows": [r], "facts": {"found_fails": [], "caps": {}, "facility_flags": [], "cpu": {"forecastable": None, "outside_help": False}}}
    fin = finalize({**plan_rows(ds, cfg, ctx[2], PID, VER, "heading_elig", ctx[5], record=(training(ctx[3], ""), None, ctx[4]))}, {x["cid"]: 3 for x in plan_rows(ds, cfg, ctx[2], PID, VER, "heading_elig", ctx[5], record=(training(ctx[3], ""), None, ctx[4]))["rows"]}, ds.rubric, cfg, "apply", ("eligibility",))
    assert fin["criteria"]["10.5"]["score_exact"] <= 1 and "anchor 1" in fin["caps"]["10.5"][1]


def test_unrelated_body_under_a_training_heading_is_mention_only_for_10_5(ctx):
    # cpu-0.9: 10.5 carries a criterion-aware qualification (config 'qualify'): an activity together with a
    # cadence, participants or a held exercise.  An unrelated body does not qualify -> anchor 1.
    # Criteria without a qualification rule (1.5 assumptions, 8.2 stand-down) are NOT capped for missing
    # keywords (tests/test_cpu_v8.py), which keeps the EPI-016 / SEI-017 repair.
    r = row(ctx, training(ctx[3], "The car park beside the main building is resurfaced every spring."), "10.5")
    assert r["eligibility"]["mention_only"] and r["eligibility"]["unqualified"]


def test_generic_promise_is_not_capped_to_mention(ctx):
    assert not row(ctx, training(ctx[3], "Staff will receive training as needed."), "10.5")["eligibility"]["mention_only"]


def test_content_under_another_heading_is_preserved(ctx):
    p = copy.deepcopy(ctx[3])
    for u in p["sections"]:
        if re.search(r"training|exercise", u["heading"], re.I):
            u["heading"] = "Preparedness programme"
    assert not row(ctx, p, "10.5")["eligibility"]["mention_only"]


def test_schedule_in_any_existing_annex_resolves_and_missing_annex_does_not(ctx):
    p = copy.deepcopy(ctx[3])
    unit = next(u for u in p["sections"] if re.search(r"training|exercise", u["heading"], re.I))
    p["annexes"].append({"annex_ref": "F", "heading": "Programme", "text": unit["text"]})
    unit["text"] = "The training and exercise programme is set out in Annex F."
    r = row(ctx, _strip_training_elsewhere(p), "10.5")
    assert "F" in r["region"]["xref_units"] and not r["eligibility"]["mention_only"]
    missing = training(ctx[3], "The exercise programme is set out in Annex G.")
    assert row(ctx, missing, "10.5")["eligibility"]["mention_only"]


def _strip_training_elsewhere(p):
    for u in p["sections"]:
        if not re.search(r"training|exercise", u["heading"], re.I):
            u["text"] = " ".join(x for x in re.split(r"(?<=[.])\s+", u["text"]) if not re.search(r"\btraining\b|\bexercis\w*|\bdrills?\b|\btabletop\b", x, re.I))
    return p


def test_heading_that_states_facts_is_not_a_bare_heading(ctx):
    r = row(ctx, training(ctx[3], "", heading="Training and exercises: annual tabletop exercise each March for all duty managers"), "10.5")
    assert r["eligibility"]["substantive_heading"] and not r["eligibility"]["mention_only"]


# ------------------------------------------------------------- R05 glossary

def _mark_relevant(r):
    return {k: v for k, v in r["features"].items() if k.startswith(("fac_core", "fac_plus", "anc_", "rule_level", "rel_")) and k not in ("fac_core_plan",)}


@pytest.mark.parametrize("sentence", [
    "Terms such as deputy, roster, audit, retention, shortfall, dependency analysis and on-call are explained in the municipal glossary.",
    "A dependency analysis is a study of how the failure of one service affects others.",
])
def test_vocabulary_leaves_the_mark_relevant_features_unchanged(ctx, sentence):
    assert _mark_relevant(row(ctx, append(ctx[3], r"^scope", sentence), "2.4")) == _mark_relevant(row(ctx, ctx[3], "2.4"))


def test_negated_or_hypothetical_anchor4_claim_does_not_supply_the_element(ctx):
    base = row(ctx, ctx[3], "2.4")["features"]["fac_plus_region"]
    for s in ("No dependency analysis has been carried out for these hazards.", "If a dependency analysis is commissioned in future, it may be cited here."):
        assert row(ctx, append(ctx[3], r"^scope", s), "2.4")["features"]["fac_plus_region"] == base


def test_genuine_source_still_supplies_the_anchor4_element(ctx):
    base = row(ctx, ctx[3], "2.4")["features"]["fac_plus_region"]
    after = row(ctx, append(ctx[3], r"^scope", "These knock-on hazards are drawn from the city dependency analysis DA-2026-02."), "2.4")["features"]["fac_plus_region"]
    assert after > base


def test_number_abbreviation_is_not_negation_but_real_negation_is(ctx):
    from pda.features import eligible_view
    from pda.evidence import extract
    pe = extract({"plan_id": "PLN-TST-996", "version": "t", "language": "en", "annexes": [], "sections": [{"section_ref": "1", "heading": "Lead entity", "text": "The Municipality leads under Regulation No. 3 of 2018. No exercise has been held."}]})
    v = eligible_view(pe, {"core": ["lead"], "plus": ["legal"]})
    assert [s.negated for s in v.sentences] == [False, True]


# --------------------------------------------------------- R07 compatibility

def test_legacy_rows_carry_no_cpu07_fields(ctx):
    r = row(ctx, ctx[3], "10.5", mode="heading")
    assert "fac_mention_only" not in r["features"] and "eligibility" not in r


# ------------------------------------------------------------- R10 labels

def _importer():
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parent.parent / "research" / "v7_label_import.py"
    spec = importlib.util.spec_from_file_location("v7_label_import", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _queue():
    import json
    from pathlib import Path
    return json.loads((Path(__file__).resolve().parent.parent / "annotation" / "v7_queue" / "queue.json").read_text(encoding="utf-8"))



def test_verb_exercise_conditional_trigger_and_hypothetical(ctx):
    from pda.evidence import extract
    from pda.features import eligible_view
    pe = extract({"plan_id": "PLN-TST-995", "version": "t", "language": "en", "annexes": [], "sections": [{"section_ref": "1", "heading": "Notes", "text": "The Harbour Master exercises the lead at all levels. If flights stay suspended for more than 24 hours, airlines move passengers to hotels. If a dependency analysis is commissioned in future, it may be cited here. A tabletop exercise is held each March."}]})
    v = eligible_view(pe, {"core": ["training", "schedule", "position"], "plus": ["findings"]})
    assert "training" not in v.sentences[0].facets and v.sentences[1].kind == "substantive"
    assert v.sentences[2].kind == "hypothetical" and "training" in v.sentences[3].facets


def test_whole_plan_search_gates_the_cap_but_never_replaces_the_region(ctx):
    legacy = row(ctx, training(ctx[3], "", drop_elsewhere=False), "10.5", mode="heading")
    repaired = row(ctx, training(ctx[3], "", drop_elsewhere=False), "10.5")
    assert repaired["region"]["units"] == legacy["region"]["units"] and not repaired["eligibility"]["mention_only"]


def test_mention_only_ceiling_never_creates_an_automatic_fail(ctx):
    ds, cfg, base, plan, links, anchors = ctx
    prec = plan_rows(ds, cfg, base, PID, VER, "heading_elig", anchors, record=(plan, None, links))
    for r in prec["rows"]:
        if r["cid"] in ("1.5", "10.5"):
            r["features"]["fac_mention_only"] = 1.0  # simulate the flag on a fail criterion (1.5) and a non-fail one (10.5)
    fin = finalize(prec, {r["cid"]: 3 for r in prec["rows"]}, ds.rubric, cfg, "apply", ("eligibility",))
    assert fin["criteria"]["1.5"]["score_exact"] == 3 and "1.5" not in {a["criterion"] for a in fin["automatic_fails"]}
    assert any(f.startswith("mention_only_suspected_not_applied") for f in fin["criteria"]["1.5"]["flags"])
    assert fin["criteria"]["10.5"]["score_exact"] == 1  # no fail possible there: the anchor-1 ceiling applies


