"""cpu-0.8 targeted contracts (MODEL_RELEASE_CHECKLIST.md G03-G05, G07).

Each case names the layer it tests: EXTRACTION (sentence facts), ELIGIBILITY
(what may count as evidence), BOUND (anchor-supported mark ceiling) or FAIL
(automatic-failure assertion).  Wording is developer-authored; no exposed-plan
text is copied.  Exact model marks are never asserted where the rubric only
justifies a range."""

import copy
import json
import re
from pathlib import Path

import pytest

from pda.cpu_model import finalize, plan_rows
from pda.evidence import extract
from pda.features import AnchorSpace, eligible_view, generic_elements

ROOT = Path(__file__).resolve().parent.parent
SPEC = json.loads((ROOT / "config" / "criterion_facets.json").read_text(encoding="utf-8"))
GEN = generic_elements(SPEC)
PID, VER = "PLN-FLD-011", "2.0"


def view(text, cid, heading="Notes"):
    pe = extract({"plan_id": "PLN-TST-990", "version": "t", "language": "en", "annexes": [], "sections": [{"section_ref": "1", "heading": heading, "text": text}]})
    return pe, eligible_view(pe, SPEC[cid], GEN)


# ------------------------------------------------------------------ EXTRACTION / ELIGIBILITY

def test_one_sentence_keeps_several_distinct_facts():
    pe, v = view("When storage falls below 12 hours, the Water Utility duty manager will declare Level 2.", "3.3")
    assert {"level", "declare", "position", "trigger_quant"} <= v.sentences[0].facets  # condition, threshold, position, action, level all kept
    assert v.sentences[0].facets == pe.sentences[0].facets  # nothing removed


def test_a_generic_phrase_cannot_be_provision_and_source_at_once():
    _, v = view("A dependency analysis applies to this plan.", "2.4")
    assert "knockon" not in v.sentences[0].facets  # the phrase is not also a knock-on hazard


def test_future_commitment_counts_vague_aspiration_does_not():
    _, v = view("The duty manager will activate Level 2 when the river reaches 3 m. We may consider developing a procedure.", "3.2")
    assert v.sentences[0].kind == "substantive" and "trigger_quant" in v.sentences[0].facets
    assert v.sentences[1].kind == "hypothetical"


def test_conditional_instruction_counts_hypothetical_illustration_does_not():
    _, v = view("If the river rises above 3 m, the Flood Incident Commander must close the crossings. If a dependency analysis is commissioned in future, it may be cited here.", "2.4")
    assert v.sentences[0].kind == "substantive" and v.sentences[1].kind == "hypothetical"


def test_negative_form_stand_down_rule_keeps_its_criteria():
    _, v = view("Do not stand down until river levels fall below 2 m for 24 hours, as decided by the Flood Incident Commander.", "8.2", heading="Recovery and stand-down")
    assert {"standdown", "trigger_quant", "position"} <= v.sentences[0].facets


def test_prohibition_keeps_its_source_but_a_denial_does_not():
    _, v = view("No spending above AED 2 million is allowed without approval under Regulation No. 4 of 2022, Article 9.", "9.1")
    _, d = view("No legal instrument governs procurement under this plan, and no regulation applies.", "9.1")
    pe, _ = view("No spending above AED 2 million is allowed without approval under Regulation No. 4 of 2022, Article 9.", "9.1")
    if "legal" in pe.sentences[0].facets:  # the facet recognised the source
        assert "legal" in v.sentences[0].facets  # a prohibition does not deny the cited regulation
    assert "legal" not in d.sentences[0].facets  # a denied source supplies nothing


def test_number_abbreviation_is_not_negation():
    _, v = view("The Municipality leads under Regulation No. 3 of 2018.", "4.1")
    assert v.sentences[0].negated is False


# ------------------------------------------------------------------ BOUND / FAIL on a real plan record

@pytest.fixture(scope="module")
def ctx(ds, cfg_base):
    cfg, base = cfg_base
    return ds, cfg, base, ds.plans[(PID, VER)]["en"]["plan"], ds.links_for(PID, VER), AnchorSpace(ds.rubric)


def rows_of(ctx, plan):
    ds, cfg, base, _, links, anchors = ctx
    return plan_rows(ds, cfg, base, PID, VER, "heading_elig", anchors, record=(plan, None, links))


def edit(plan, heading_rx, body, drop_rx=None):
    p = copy.deepcopy(plan)
    hit = False
    for u in p["sections"] + p["annexes"]:
        if re.search(heading_rx, u["heading"], re.I):
            u["text"], hit = body, True
        elif drop_rx:
            u["text"] = " ".join(x for x in re.split(r"(?<=[.])\s+", u["text"]) if not re.search(drop_rx, x, re.I))
    assert hit
    return p


def crit_row(prec, cid):
    return next(r for r in prec["rows"] if r["cid"] == cid)


def test_stated_assumptions_without_keywords_are_not_capped(ctx):
    prec = rows_of(ctx, edit(ctx[3], r"assumption", "Cases begin to appear two weeks after heavy rain. Laboratory capacity is sufficient for the expected samples."))
    assert not crit_row(prec, "1.5")["eligibility"]["mention_only"]  # ELIGIBILITY: stated assumptions are eligible even without the word 'assume'


def test_empty_assumptions_heading_is_capped_but_the_cap_never_asserts_the_fail(ctx):
    ds, cfg = ctx[0], ctx[1]
    prec = rows_of(ctx, edit(ctx[3], r"assumption", "", drop_rx=r"assum|expected|presum|planning basis"))
    assert crit_row(prec, "1.5")["eligibility"]["mention_only"]  # BOUND: nothing beyond the heading
    fin = finalize(prec, {r["cid"]: 3 for r in prec["rows"]}, ds.rubric, cfg, "apply", ("eligibility",))
    assert fin["criteria"]["1.5"]["score_exact"] == 3 and "1.5" not in {a["criterion"] for a in fin["automatic_fails"]}  # FAIL: the estimator (the only judge) did not propose it
    fin = finalize(prec, {r["cid"]: (1 if r["cid"] == "1.5" else 3) for r in prec["rows"]}, ds.rubric, cfg, "apply", ("eligibility",))
    assert "1.5" in {a["criterion"] for a in fin["automatic_fails"]}  # FAIL: when the judge itself scores in the fail band, the fail is asserted


def test_described_stand_down_without_keywords_is_not_capped(ctx):
    prec = rows_of(ctx, edit(ctx[3], r"recovery|stand-down", "The response ends when the situation returns to normal and the Emergency Management Office decides operations are no longer needed."))
    assert not crit_row(prec, "8.2")["eligibility"]["mention_only"]  # ELIGIBILITY


def test_mark_and_fail_stay_consistent_on_every_finalised_row(ctx):
    ds, cfg = ctx[0], ctx[1]
    crit = {c["id"]: c for c in ds.rubric.criteria}
    prec = rows_of(ctx, ctx[3])
    for marks in ({r["cid"]: 1 for r in prec["rows"]}, {r["cid"]: 3 for r in prec["rows"]}):
        fin = finalize(prec, marks, ds.rubric, cfg, "apply", ("key", "coverage", "count", "sequence", "eligibility"))
        fails = {a["criterion"] for a in fin["automatic_fails"]}
        for cid, rec in fin["criteria"].items():
            mx, when = crit[cid].get("auto_fail_max_score"), crit[cid].get("auto_fail_applies_when")
            if mx is not None and rec["score_exact"] <= mx and not when:  # unconditional fail band
                assert cid in fails or rec["status"] != "deterministic" and any("auto_fail" in f for f in rec["flags"]), cid  # fail asserted, or explicitly held for the reviewer


def test_cold_warm_and_uncached_rows_agree_in_eligibility_mode(ds, cfg_base, tmp_path):
    cfg, base = cfg_base
    anchors = AnchorSpace(ds.rubric)
    cold = plan_rows(ds, cfg, base, "PLN-WTR-001", "0.9-review", "heading_elig", anchors, tmp_path)
    warm = plan_rows(ds, cfg, base, "PLN-WTR-001", "0.9-review", "heading_elig", anchors, tmp_path)
    none = plan_rows(ds, cfg, base, "PLN-WTR-001", "0.9-review", "heading_elig", anchors, None)
    assert cold == warm == none and len(list(tmp_path.glob("*.json"))) == 1


