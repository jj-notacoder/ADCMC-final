"""Targeted counterfactual TRAINING rows (EXPERIMENTS.md E50, challenger C1).

Each training template removes, plan-wide, the sentences that carry one
rubric element of one criterion and appends a single generic mention in
new wording ("the topic is mentioned, the requirement is not satisfied").
Only the edited criterion's row of the variant is used, and its label is a
restricted interval taken from the rubric anchors (e.g. "0 or 1"); no exact
mark is invented and no other criterion is labelled.

Rules (declared in E50 before running):
* parents are labelled development groups only; a variant belongs to its
  parent's group, so it is used only in folds that train on the parent;
* the row is kept only if the text changed, no residual sentence still
  carries the element (otherwise the bound would be ambiguous), the parent's
  expert mark lies above the bound, the target row's features changed, and
  the criterion is not code-decided;
* synthetic rows are training aids, never evaluation items or expert plans.

The templates are disjoint, in criteria and wording, from the evaluation
edit suite in pda/mutations.py (tested in tests/test_cpu_v5.py).
"""

import copy  # plan copies (loaded records are never changed)
import re  # sentence edits

from .cpu_model import plan_rows  # feature rows of an in-memory variant

CF_VERSION = "cf-1"  # bump when any template changes
_SPLIT = re.compile(r"(?<=[.])\s+")  # sentence boundary used by the edit suite too

TEMPLATES = [  # name, targets [(criterion, upper bound, residual pattern)], dropped sentences, substitutions, mention, unit receiving the mention
    {"name": "cf_delegation_mention", "targets": [("1.3", 1, r"\bdelegat")], "drop": r"\bdelegat", "subs": [], "mention": "Some powers may be passed on to other officers if needed.", "where": r"legal"},  # anchor 1: powers 'may be delegated' without which or to whom
    {"name": "cf_knockon_mention", "targets": [("2.4", 1, r"knock-on|cascad|secondary|compound|dependenc")], "drop": r"knock-on|cascad|secondary (?:collision|hazard|effect|impact)|compound (?:effect|hazard)|dependenc", "subs": [], "mention": "Other hazards could follow from the main event.", "where": r"scope"},  # anchor 1: knock-on effects mentioned in passing
    {"name": "cf_deputy_generic", "targets": [("4.4", 1, r"\(deputy|\bdeputies\b|\balternates?\b|on-call|\broster\b|in (?:his|her|their) absence")], "drop": r"\bdeputies\b|\balternates?\b|on-call|\broster\b|in (?:his|her|their) absence|\bdelegate\b", "subs": [(r"\s*\(deputy:[^)]*\)", ""), (r",? with a named deputy", "")], "mention": "Position holders may name someone to cover for them when absent.", "where": r"position|role"},  # anchor 1: deputies mentioned generically (role without the responsibility)
    {"name": "cf_shortfall_unquantified", "targets": [("5.3", 1, r"shortfall|short of|\bgaps?\b|\bneed(?:s|ed)?\b[^.]*\d"), ("5.4", 1, r"shortfall|short of|\bgaps?\b|\bhire[sd]?\b|charter|\bbuy|purchas|top(?:s|ped)? up|\bextra\b|\badditional\b")], "drop": r"shortfall|short of|\bgaps?\b|\bneed(?:s|ed)?\b[^.]*\d", "subs": [], "mention": "Some supplies may not cover the full need, and this will be dealt with as it arises.", "where": r"resource|logistic"},  # anchors 1: shortfall mentioned without figures / 'will be addressed' (resource gap without a usable commitment)
    {"name": "cf_vulnerable_mention", "targets": [("6.4", 1, r"vulnerab|reduced mobility|elderly|disab|care homes?|home-care|infants?|minors|children|Urdu|Hindi|Tagalog|\blanguages?\b|translat|\bin (?:Arabic|English)\b")], "drop": r"vulnerab|reduced mobility|elderly|disab|care homes?|home-care|infants?|minors|children|Urdu|Hindi|Tagalog|\blanguages?\b|translat|\bin (?:Arabic|English)\b", "subs": [], "mention": "People who may need extra help will be considered.", "where": r"vulnerable|warning|public"},  # anchor 1: vulnerable people mentioned in general
    {"name": "cf_facility_plans_unnamed", "targets": [("8.3", 1, r"(?:facility|continuity|site|contingency) plan|own (?:emergency )?plans?|\bTCP-|\bPLN-[A-Z]{2,4}-\d{3}")], "drop": r"own (?:emergency )?plans?|(?:facility|site|continuity) plans?", "subs": [(r";?\s*(?:[a-z]+ )?(?:continuity|facility|site|emergency|contingency) plan [A-Z]{2,5}-[A-Z0-9-]+", ""), (r"\(\s*\)", "")], "mention": "Each facility keeps its own arrangements for emergencies.", "where": r"facilit"},  # anchor 1: says facilities have their own plans
    {"name": "cf_finance_mention", "targets": [("9.1", 1, r"spend|procure|purchas|budget|\bfund|\bAED\b|tender|financ|\bcosts?\b")], "drop": r"spend|procure|purchas|budget|\bfund|\bAED\b|tender|financ|\bcosts?\b", "subs": [], "mention": "Money for the response will be made available.", "where": r"financ"},  # anchor 1: funding is mentioned
    {"name": "cf_records_mention", "targets": [("9.3", 1, r"\blogs?\b|records? (?:of|are|is)\b|\brecorded\b|retention|kept for \d|archiv")], "drop": r"\blogs?\b|\blogbook|\brecords? (?:of|are|is)\b|\brecorded\b|retention|\bkept for \d|\barchiv|\bregisters?\b", "subs": [], "mention": "Notes of the response will be kept.", "where": r"record"},  # anchor 1: record-keeping is mentioned
]
POS_VERSION = "pos-1"  # cpu-0.6 score-4 templates; bump when any changes
POSITIVE = [  # cpu-0.6: add the rubric's anchor-4 element ("As 3, with ...") to a parent the expert scored exactly 3 -> exact 4 entailed by the anchor
    {"name": "pos_delegation_instrument", "target": "1.3", "present": r"instrument of delegation|delegation instrument|\bDEL-", "add": "These delegations are recorded in the signed Instrument of Delegation DEL-2026-014.", "where": r"legal"},  # anchor 4: signed delegation instrument referenced by number
    {"name": "pos_dependency_source", "target": "2.4", "present": r"dependency (?:analysis|review)|past event|lessons", "add": "The knock-on hazards above are taken from the city dependency analysis DA-2025-03.", "where": r"scope"},  # anchor 4: dependency drawn from a cited dependency analysis
    {"name": "pos_second_alternate", "target": "4.4", "present": r"second alternate|on-call|roster", "add": "A second alternate for every key position is listed in on-call roster ROS-2026-07.", "where": r"position|role"},  # anchor 4: second alternate or on-call roster referenced
    {"name": "pos_facility_plan_currency", "target": "8.3", "present": r"expiry|checked as current", "add": "The version and expiry date of each facility plan named above were confirmed as current on 1 October 2026.", "where": r"facilit"},  # anchor 4: referenced plans' version and expiry checked as current
    {"name": "pos_financial_regulation", "target": "9.1", "present": r"regulation|financial delegation", "add": "These spending limits follow Financial Delegation Regulation FDR-2024-02.", "where": r"financ"},  # anchor 4: financial delegation or regulation cited by reference
    {"name": "pos_record_templates_audit", "target": "9.3", "present": r"template|audit", "add": "Record templates REC-T1 to REC-T4 are used, and record-keeping was audited after the 2025 exercise.", "where": r"record"},  # anchor 4: templates referenced and record-keeping audited after a past event
]
NOT_USED = {  # considered and excluded, with the reason (E50)
    "4.2": "support-entity tasks recur in phase sections, so removing the task list gives no unambiguous rubric bound",
    "9.2": "criterion of the reserved evaluation edits; its context-restricted automatic fail is code-decided",
}


def apply_template(t: dict, plan: dict):
    """Edited copy of a plan record, or None when the template does not apply."""
    p = copy.deepcopy(plan)  # never touch the loaded record
    host = None  # unit that receives the generic mention
    for u in p["sections"] + p["annexes"]:  # every unit
        text = u["text"]  # current text
        for pat, rep in t["subs"]:  # in-sentence substitutions
            text = re.sub(pat, rep, text)  # edit
        sents = [s for s in _SPLIT.split(text) if s.strip()]  # sentences
        kept = [s for s in sents if not re.search(t["drop"], s, re.I)]  # element-carrying sentences removed
        u["text"] = " ".join(kept) if len(kept) < len(sents) else text  # rewrite only units that lost a sentence
        if host is None and re.search(t["where"], u["heading"], re.I):  # first matching unit
            host = u  # mention goes here
    if p == plan:  # nothing removed: template not applicable
        return None  # skip
    host = host or p["sections"][0]  # fallback: first section
    host["text"] = (host["text"] + " " + t["mention"]).strip()  # the generic mention
    return p  # variant


def add_element(t: dict, plan: dict):
    """Copy with the anchor-4 sentence appended to the first unit whose heading
    matches; None when no such unit exists or the element is already present
    (then the expert already saw it and still gave 3: 4 is not entailed)."""
    units = plan["sections"] + plan["annexes"]  # every unit
    if any(re.search(t["present"], u["text"], re.I) for u in units):  # element already in the plan
        return None  # not entailed
    p = copy.deepcopy(plan)  # never touch the loaded record
    host = next((u for u in p["sections"] + p["annexes"] if re.search(t["where"], u["heading"], re.I)), None)  # target unit
    if host is None:  # no unit for this topic
        return None  # not applicable
    host["text"] = (host["text"] + " " + t["add"]).strip()  # the added element
    return p  # variant


def _anchor(env, cid: str, level: int) -> str:
    """English anchor text used to justify a bound (manifest)."""
    crit = next(c for c in env.ds.rubric.criteria if c["id"] == cid)  # rubric record
    a = crit["anchors"][str(level)]  # anchor entry
    return a["en"] if isinstance(a, dict) else str(a)  # English text


def residual(variant: dict, pattern: str, mention: str) -> list:
    """Sentences (other than the mention) that still carry the element: a non-empty list makes the bound ambiguous."""
    out = []  # residual sentences
    for u in variant["sections"] + variant["annexes"]:  # every unit
        for s in _SPLIT.split(u["text"]):  # sentences
            if s.strip() and s.strip() != mention and re.search(pattern, s, re.I):  # element still present
                out.append(s[:160])  # short excerpt for the log
    return out  # empty = unambiguous


def synthetic_rows(env, mode: str, weight: float, positives: bool = False) -> tuple:
    """({parent_group: [synthetic interval row]}, log) for every labelled development group.

    positives=True (cpu-0.6) also adds score-4 variants (POSITIVE); every log
    entry for a used row is a manifest record: parent, criterion, template,
    bound, anchor justification, changed text and review status."""
    out, log = {}, []  # rows by parent, decisions
    for pid in sorted(env.labels):  # development groups only (labels refuse locked IDs)
        lab = env.labels[pid]  # expert marks of the parent
        out[pid] = []  # descendants of this group
        langs = env.ds.plans.get((pid, lab["version"]), {})  # language records
        if "en" not in langs:  # templates are English
            log.append({"parent": pid, "status": "no_english_record"})  # recorded
            continue  # next parent
        plan, links = langs["en"]["plan"], env.ds.links_for(pid, lab["version"])  # parent record and links
        base = None  # parent single-language rows, built on first use
        for t in TEMPLATES:  # each training template
            var = apply_template(t, plan)  # edited copy
            if var is None:  # pattern absent
                log.append({"parent": pid, "template": t["name"], "status": "not_applicable"})  # recorded
                continue  # next template
            todo = []  # targets that pass the text-level rules
            for cid, hi, pat in t["targets"]:  # each target criterion
                left = residual(var, pat, t["mention"])  # residual evidence
                if lab["scores"][cid] <= hi:  # parent already at or below the bound: nothing credited is removed
                    log.append({"parent": pid, "template": t["name"], "criterion": cid, "status": "parent_not_above_bound", "parent_label": lab["scores"][cid]})  # recorded
                elif left:  # bound would be ambiguous
                    log.append({"parent": pid, "template": t["name"], "criterion": cid, "status": "residual_evidence", "residual": left[:3]})  # recorded
                else:  # usable
                    todo.append((cid, hi))  # keep
            if not todo:  # nothing to add
                continue  # next template
            if base is None:  # parent rows (same single-language setting as the variant)
                base = {r["cid"]: r for r in plan_rows(env.ds, env.cfg, env.base, pid, lab["version"], mode, env.anchors, record=(plan, None, links))["rows"]}  # by criterion
            vr = {r["cid"]: r for r in plan_rows(env.ds, env.cfg, env.base, pid, lab["version"], mode, env.anchors, record=(var, None, links))["rows"]}  # variant rows
            for cid, hi in todo:  # each usable target
                if vr[cid]["det"] is not None:  # code-decided criterion: not a model row
                    log.append({"parent": pid, "template": t["name"], "criterion": cid, "status": "code_decided"})  # recorded
                elif vr[cid]["features"] == base[cid]["features"]:  # the edit did not reach the features: the row would contradict the parent's label
                    log.append({"parent": pid, "template": t["name"], "criterion": cid, "status": "features_unchanged"})  # recorded
                else:  # synthetic interval row
                    out[pid].append({"row": vr[cid], "lo": 0, "hi": hi, "weight": weight, "template": t["name"], "parent": pid, "criterion": cid, "parent_label": lab["scores"][cid], "cf_version": CF_VERSION})  # training aid
                    log.append({"parent": pid, "template": t["name"], "criterion": cid, "status": "used", "parent_label": lab["scores"][cid], "bound": f"0..{hi}", "anchor": _anchor(env, cid, hi), "removed_pattern": t["drop"], "added": t["mention"], "review_status": "rule-derived, not human-reviewed", "raw_features_changed": sorted(k for k in vr[cid]["features"] if vr[cid]["features"][k] != base[cid]["features"].get(k))[:12]})  # manifest record
        for t in (POSITIVE if positives else []):  # cpu-0.6 score-4 variants
            cid = t["target"]  # criterion
            if lab["scores"][cid] != 3:  # the anchor says "As 3, with ...": only an expert 3 makes 4 entailed
                log.append({"parent": pid, "template": t["name"], "criterion": cid, "status": "parent_not_3", "parent_label": lab["scores"][cid]})  # recorded
                continue  # next
            var = add_element(t, plan)  # edited copy
            if var is None:  # element present or no host unit
                log.append({"parent": pid, "template": t["name"], "criterion": cid, "status": "element_present_or_no_unit"})  # recorded
                continue  # next
            if base is None:  # parent rows
                base = {r["cid"]: r for r in plan_rows(env.ds, env.cfg, env.base, pid, lab["version"], mode, env.anchors, record=(plan, None, links))["rows"]}  # by criterion
            v = {r["cid"]: r for r in plan_rows(env.ds, env.cfg, env.base, pid, lab["version"], mode, env.anchors, record=(var, None, links))["rows"]}[cid]  # variant row
            if v["det"] is not None or v["features"] == base[cid]["features"]:  # code-decided or no feature change
                log.append({"parent": pid, "template": t["name"], "criterion": cid, "status": "code_decided_or_features_unchanged"})  # recorded
                continue  # next
            out[pid].append({"row": v, "lo": 4, "hi": 4, "weight": weight, "template": t["name"], "parent": pid, "criterion": cid, "parent_label": 3, "cf_version": POS_VERSION})  # exact 4: every threshold determined
            log.append({"parent": pid, "template": t["name"], "criterion": cid, "status": "used", "parent_label": 3, "bound": "4..4", "anchor": _anchor(env, cid, 4), "added": t["add"], "review_status": "rule-derived, not human-reviewed"})  # manifest record
    return out, log  # rows and decisions
