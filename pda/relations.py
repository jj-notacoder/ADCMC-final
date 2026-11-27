"""Relational, anchor-linked evidence for criteria whose anchors ask for
linked facts rather than keywords (engine cpu-0.4).  Deterministic; every
fact keeps the source span it came from.

relational_features(pe, cid, region_idx) -> (features, facts)
    rel_level_cov     3.2 / 3.3 / 3.4: share of the activation levels named in
                      the region whose own sentence carries the criterion's
                      element (trigger, declaring position, channel +
                      recipient).  Anchors: "every level" vs "some levels".
    rel_esc_*         3.5: linked national-escalation facts in one sentence:
                      a stated condition, a measurable threshold, the position
                      that escalates, the national recipient.
    rel_timing_cov    7.4: share of phase-section sentences carrying a timing
                      ("sequenced with timings throughout" vs "only some").
    rel_sf_*          5.3: a shortfall stated with a quantity, a time window,
                      a place.
    rel_knock_owner   2.4: share of knock-on clauses naming an owner position.
    rel_link_rhythm   6.5: liaison/national link, reporting rhythm and a
                      position in one sentence.
anchor_bounds(cid, facts) -> (floor, ceiling, why)
    Symmetric anchor consistency for 3.2 and 3.5 only, where the anchors
    define levels by explicit elements:
      3.5  no national escalation mentioned        -> ceiling 0
           mentioned, no stated condition           -> ceiling 1
           a stated (assertive) condition           -> floor 2
      3.2  a level linked to a stated trigger (quantified or qualitative,
           assertive)                               -> floor 2
    A floor is the anchor level the cited evidence defines, applied to any
    estimate (not only to avoid a fail); it is never 'the lowest non-failing
    mark' (DECISIONS C35).  Hedged or negated sentences never support a floor.
"""

import re  # level numbers, condition words

from .text import normalize  # matching normalisation

RELATIONS_VERSION = "rel-1"  # bump when any rule here changes

_LEVEL_N = re.compile(r"\blevel\s?(\d)\b")  # 'Level 2'
_COND = re.compile(r"\b(?:when|if|once|whenever|where)\b|\bexceed\w*|\bmore than\b|\breach\w*|\bat least\b")  # a stated condition
_ESC = re.compile(r"\bnational\b[^.]{0,80}\b(?:escalat\w*|notif\w*|inform\w*|request\w*|alert\w*|contact\w*)|\bescalat\w*[^.]{0,80}\bnational\b|\bnotif\w*[^.]{0,40}\bnational\b")  # escalation to national level
_NAT_RECIPIENT = re.compile(r"\bnational (?:emergency|crisis|disaster)?\s*(?:authority|management|operations|centre|center|duty desk|contact point|agency)\b|\bnational duty desk\b")  # the national party notified
_PLACE = re.compile(r"\bdistricts?\b|\bsites?\b|\bhospitals?\b|\bcentres?\b|\bcenters?\b|\bzones?\b|\bunderpass\w*|\bterminal\w*|\bberths?\b|\bschools?\b|\bshelters?\b|\bat [A-Z]")  # a place qualifier
_REL_TIME = re.compile(r"\b[HDT]\s?[+-]\s?\d+\b")  # relative times H+6, D-3, T-72 (only for 7.4 coverage; shared facets unchanged)
_OWNER_VERB = re.compile(r"\bhandled by\b|\bmanaged by\b|\bwho (?:runs|applies|manages|activates|opens|orders)\b|\bthrough\b|\bresponsible\b")  # owner/action link in a knock-on clause


def _sents(pe, idx):
    """Region sentences (assertive flag kept)."""
    return [pe.sentences[i] for i in idx]  # sentence objects


def _span(s) -> dict:
    """Source span of a sentence."""
    return {"ref": s.ref, "start": s.start, "end": s.end, "text": s.text}  # quotable


def relational_features(pe, cid: str, idx: list) -> tuple:
    """(features, facts) for one plan x criterion; zeros where not applicable."""
    f = {"rel_level_cov": 0.0, "rel_esc_condition": 0.0, "rel_esc_measurable": 0.0, "rel_esc_authority": 0.0, "rel_esc_recipient": 0.0, "rel_esc_mention": 0.0, "rel_timing_cov": 0.0, "rel_sf_quant": 0.0, "rel_sf_time": 0.0, "rel_sf_place": 0.0, "rel_knock_owner": 0.0, "rel_link_rhythm": 0.0}  # every criterion gets the same columns
    facts = {}  # supporting spans
    sents = _sents(pe, idx)  # region
    if cid in ("3.2", "3.3", "3.4"):  # per-level coverage
        need = {"3.2": lambda s: "trigger_quant" in s.facets or "qualitative_trigger" in s.facets, "3.3": lambda s: "declarer_position" in s.facets, "3.4": lambda s: "channel" in s.facets and "recipients" in s.facets}[cid]  # the element each level needs
        levels, ok = set(), set()  # named levels, levels with their element
        for s in sents:  # each region sentence
            ns = set(_LEVEL_N.findall(s.match))  # levels named here
            levels |= ns  # all named levels
            if ns and need(s) and not (s.hedged or s.negated):  # element stated for these levels
                ok |= ns  # covered
                facts.setdefault("level_support", []).append(_span(s))  # evidence
        f["rel_level_cov"] = len(ok) / len(levels) if levels else 0.0  # share of levels covered
        facts["levels"], facts["levels_covered"] = sorted(levels), sorted(ok)  # provenance
    if cid == "3.5":  # linked national-escalation facts, searched in the whole plan
        for s in pe.sentences:  # every sentence
            if not _ESC.search(s.match):  # not about national escalation
                continue  # skip
            f["rel_esc_mention"] = 1.0  # escalation is mentioned
            facts.setdefault("esc_mention", []).append(_span(s))  # evidence
            if s.hedged or s.negated:  # hedged/negated text cannot support a level
                continue  # skip
            cond = bool(_COND.search(s.match))  # a stated condition
            meas = cond and "trigger_quant" in s.facets  # measurable threshold
            auth = "position" in s.facets  # the escalating position
            rec = bool(_NAT_RECIPIENT.search(s.match))  # the national party notified
            for k, v in (("rel_esc_condition", cond), ("rel_esc_measurable", meas), ("rel_esc_authority", cond and auth), ("rel_esc_recipient", cond and rec)):  # linked facts
                if v:  # present in this sentence
                    f[k] = 1.0  # set
                    facts.setdefault(k, []).append(_span(s))  # evidence
    if cid == "7.4":  # timing coverage over phase sections
        ph = [s for s in pe.sentences if "phase" in s.heading.lower()]  # phase sentences
        f["rel_timing_cov"] = sum("timing" in s.facets or "lead_time" in s.facets or bool(_REL_TIME.search(s.text)) for s in ph) / len(ph) if ph else 0.0  # share with timings (incl. 'T-72 hours' style tokens)
    if cid == "5.3":  # shortfall qualified by quantity, time and place
        for s in sents:  # region sentences
            if "shortfall" in s.facets and not s.negated:  # a stated shortfall
                q = "quantity" in s.facets or bool(re.search(r"\bshortfall of \d", s.match))  # with a figure
                t = "phase" in s.facets or "timing" in s.facets or "lead_time" in s.facets  # with a time window
                p = bool(_PLACE.search(s.text))  # with a place
                f["rel_sf_quant"] = max(f["rel_sf_quant"], float(q))  # any
                f["rel_sf_time"] = max(f["rel_sf_time"], float(q and t))  # figure + time window
                f["rel_sf_place"] = max(f["rel_sf_place"], float(q and t and p))  # figure + time + place
                if q:  # evidence
                    facts.setdefault("shortfall", []).append(_span(s))  # span
    if cid == "2.4":  # knock-on clauses with owners
        clauses = [c for s in sents if "knockon" in s.facets for c in re.split(r";|\(\w\)", s.match) if c.strip()]  # clauses of knock-on sentences
        items = [c for c in clauses[1:] if len(c.split()) > 3] or clauses  # enumerated items (the intro is skipped when items exist)
        own = [c for c in items if re.search(r"\b(?:officer|manager|commander|coordinator|director|controller|supervisor|master|chief|head of)\b", c) and _OWNER_VERB.search(c)]  # items with an owner and an action link
        f["rel_knock_owner"] = len(own) / len(items) if items else 0.0  # share
    if cid == "6.5":  # liaison + rhythm + position in one sentence
        f["rel_link_rhythm"] = float(any(("liaison" in s.facets or "national" in s.facets) and "report_rhythm" in s.facets and "position" in s.facets and not s.hedged for s in sents))  # linked facts
    return f, facts  # features and spans


def anchor_bounds(cid: str, f: dict, facts: dict) -> tuple:
    """(floor, ceiling, reason, span) from explicit anchor elements (see module docstring)."""
    if cid == "3.5":  # national escalation
        if not f["rel_esc_mention"]:  # never mentioned
            return 0, 0, "no national escalation is mentioned anywhere in the plan (3.5 anchor 0)", None  # ceiling 0
        if not f["rel_esc_condition"]:  # mentioned only
            return 0, 1, "national escalation is mentioned without any stated condition (3.5 anchor 1)", facts["esc_mention"][0]  # ceiling 1
        return 2, 4, "a national-escalation condition is stated (3.5 anchor 2 evidence)", facts["rel_esc_condition"][0]  # floor 2
    if cid == "3.2" and f["rel_level_cov"] > 0:  # some level has a stated trigger
        return 2, 4, "an activation level is tied to a stated trigger (3.2 anchor 2 evidence)", facts["level_support"][0]  # floor 2
    return 0, 4, "", None  # no bound
