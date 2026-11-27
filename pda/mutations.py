"""Controlled one-change mutations of DEVELOPMENT plans (robustness suite).

Each mutation edits the English text of one plan record in memory (files
are never changed) and states the expected effect on the affected
criterion only; no complete scorecard is invented and variants are never
counted as expert-scored plans or used for training.

Kinds
    meaning   a fact the rubric cares about is removed or broken: the target
              criterion must not go up, and should reach the stated ceiling.
    paraphrase / harmless
              wording, whitespace, numeral form or irrelevant boilerplate
              changes: every criterion should stay the same.
    hard_negative
              irrelevant keyword mentions: no criterion may go up.
    context   the automatic fail must follow the agreement context: present
              exactly when no agreement in the plan addresses the reliance.
Bases are development lineages.  A base that is a labelled group is
assessed by the fold model that never saw it; HEAT-002 (never a training
group) by the full development model.  Base and variant are both assessed
as single-language records so 10.4 cannot confound the comparison.
"""

import copy  # plan copies
import re  # text edits

from .checks import AGREEMENT_REF, _AR_DIGITS  # shared patterns
from .cpu_model import as_pred, finalize, fit_full, plan_rows  # engine

_POS_PHRASE = re.compile(r"(?:the )?(?:[A-Z][\w'-]+ ){0,6}?(?i:officer|manager|commander|coordinator|director(?: general)?|controller|supervisor|superintendent|harbou?r master|chief executive|inspector|adviser|planner|engineer|matron|chair)\b(?: of the [A-Z][\w ]+?(?= [a-z]|[,.;]))?|(?:the )?Head of (?:[A-Z][\w'-]+ ?){1,4}")  # a position phrase (title case), including 'Head of X'


def _edit(plan: dict, pattern: str, fn) -> dict:
    """Copy of the plan with fn(unit) applied to every section/annex whose heading matches."""
    p = copy.deepcopy(plan)  # never touch the loaded record
    for u in p["sections"] + p["annexes"]:  # every unit
        if re.search(pattern, u["heading"], re.I):  # targeted units only
            u["text"] = fn(u["text"])  # edit
    return p  # variant


def m_trigger_vague(plan):
    """Every quantified 'when/if ...' clause in the activation units becomes vague."""
    return _edit(plan, r"activation|trigger", lambda t: re.sub(r"\b(?:when|if|once)\b[^.;]*\d[^.;]*", "when the situation requires it", t))  # 3.2 anchor 1


def m_declarer_removed(plan):
    """'is declared by the X' -> 'is declared' in the activation units."""
    return _edit(plan, r"activation|trigger", lambda t: re.sub(r"\b(declared) by (?:the )?[^,.;]*?(?=\s(?:when|if|once|on|at)\b|[,.;])", r"\1", t))  # 3.3 anchor 0


def m_positions_to_orgs(plan):
    """Every position title becomes an organisation-level actor."""
    return _edit(plan, r".", lambda t: _POS_PHRASE.sub("the responsible entity", t))  # 4.3 anchor 1


def m_agreements_removed(plan):
    """Agreement references (and 'under agreement X' phrases) deleted."""
    return _edit(plan, r".", lambda t: AGREEMENT_REF.sub("", re.sub(r"\bunder (?:a |the )?(?:mutual-aid |supplier )?agreement [A-Z0-9-]+", "", t)))  # 9.2 down


def m_overstate_available(plan):
    """Annex B: the first 'available N' of every resource line is multiplied by 10."""
    return _edit(plan, r"^resources$|resource", lambda t: re.sub(r"(available )(\d[\d,]*)", lambda m: m.group(1) + f"{int(m.group(2).replace(',', '')) * 10:,}", t))  # 5.2 anchor 2


def m_preimpact_removed(plan):
    """The pre-impact phase keeps only general preparation wording."""
    return _edit(plan, r"pre-impact|watch|phase 1", lambda t: "Phase 1 begins when the hazard is forecast. Entities monitor the forecast and prepare as needed.")  # 7.1 anchor 1


def m_handoffs_removed(plan):
    """Sentences describing hand-offs deleted."""
    return _edit(plan, r".", lambda t: " ".join(s for s in re.split(r"(?<=[.])\s+", t) if not re.search(r"hand(?:s|ed)?[- ]?(?:off|over)|handover|takes over", s, re.I)))  # 7.3 down


def m_owner_duty_negated(plan):
    """'who keeps the plan current' -> 'who does not keep the plan current'."""
    return _edit(plan, r"owner", lambda t: re.sub(r"\bwho keeps the plan current", "who does not keep the plan current", t))  # 10.1 should not rise


def m_phase_order_reversed(plan):
    """Sentences of each phase unit in reverse order (chronology broken)."""
    return _edit(plan, r"phase", lambda t: " ".join(reversed(re.split(r"(?<=[.])\s+", t))))  # 7.4 sequence


def m_timing_contradiction(plan):
    """A phase gains an action that starts after its own deadline ('From H+12 ... by H+6')."""
    p = copy.deepcopy(plan)  # variant
    for u in p["sections"]:  # first phase section
        if re.search(r"phase", u["heading"], re.I):  # phase unit
            u["text"] += " From H+12 the reserve team opens the reserve hall, which must be open by H+6."  # contradictory timing
            return p  # one change
    return p  # not applicable


def h_whitespace(plan):
    """Double spaces and line breaks after sentences."""
    return _edit(plan, r".", lambda t: re.sub(r"\. ", ".  \n", t))  # harmless


def h_numerals(plan):
    """Thousands separators removed and digits written as Arabic-Indic digits."""
    tr = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")  # equivalent numeral forms
    return _edit(plan, r".", lambda t: re.sub(r"(?<=\d),(?=\d{3})", "", t).translate(tr))  # harmless


def h_boilerplate(plan):
    """An irrelevant administrative sentence appended to the purpose section."""
    return _edit(plan, r"purpose", lambda t: t + " This document is printed on recycled paper and is available in large print on request.")  # harmless


def p_synonyms(plan):
    """Common paraphrases: 'or more' -> 'or higher', 'deputy' -> 'alternate',
    'within N minutes' -> 'no later than N minutes after declaration'."""
    def f(t):
        """Apply the paraphrases."""
        t = re.sub(r"\bor more\b", "or higher", t)  # comparator paraphrase
        t = re.sub(r"\bdeputy\b", "alternate", t)  # deputy paraphrase
        return re.sub(r"\bwithin (\d+) minutes\b", r"no later than \1 minutes after declaration", t)  # timing paraphrase
    return _edit(plan, r".", f)  # paraphrase


def n_keywords(plan):
    """Irrelevant mentions of rubric keywords (hard negative)."""
    return _edit(plan, r"purpose", lambda t: t + " Words such as exercise, validated, tested, agreement, deputy, shortfall and stand-down are defined in the city glossary.")  # no criterion should rise


_MUTUAL = re.compile(r"\bmutual[- ]aid\b|\bneighbou?ring (?:\w+ )?(?:authorit\w*|utilit\w*|emirates?|hospitals?|health authorities)", re.I)  # same reliance wording as evidence.MUTUAL_AID


def m_agreement_moved(plan):
    """The agreement reference of a mutual-aid clause is moved out of the
    clause into a separate sentence of the same unit (context must still count)."""
    p = copy.deepcopy(plan)  # variant
    for u in p["sections"] + p["annexes"]:  # first unit with an in-clause mutual-aid agreement
        for clause in re.split(r";|:", u["text"]):  # clauses
            ref = AGREEMENT_REF.search(clause)  # agreement reference
            if ref and _MUTUAL.search(clause):  # mutual aid agreed in place
                stripped = re.sub(r"\s*under (?:a |the )?(?:mutual-aid |supplier )?agreement " + re.escape(ref.group(0)), "", clause)  # reliance without its reference
                u["text"] = u["text"].replace(clause, stripped) + f" The mutual-aid agreement for this support is {ref.group(0)}."  # reference moved to its own sentence
                return p  # one change
    return p  # not applicable (unchanged)


def m_aid_request(plan):
    """A request for mutual aid from neighbouring authorities added to the
    first phase section (an agreement elsewhere may or may not address it)."""
    return _edit(plan, r"phase 2|onset|impact|disruption|surge|outage|closure|flash|fog and", lambda t: t + " If local resources are exhausted, the incident commander requests mutual aid from neighbouring authorities.")  # added reliance


def _has_mutual_aid_agreement(plan) -> bool:
    """Expectation helper: does any clause carry both mutual-aid wording and an agreement reference?"""
    return any(_MUTUAL.search(c) and AGREEMENT_REF.search(c) for u in plan["sections"] + plan["annexes"] for c in re.split(r";|:|(?<=\.)\s", u["text"]))  # agreement exists somewhere


def m_qualitative_triggers(plan):
    """Quantified 'when/if ...' clauses in activation units become stated but
    non-numeric conditions (3.2 anchor 2: qualitative triggers, NOT a fail)."""
    return _edit(plan, r"activation|trigger", lambda t: re.sub(r"\b(?:when|if|once)\b[^.;]*\d[^.;]*", "when the duty manager reports that conditions have worsened", t))  # qualitative condition


def m_governance_removed(plan):
    """No distribution list and no version history: annex D deleted and every
    sentence mentioning distribution, copies or versions removed."""
    p = copy.deepcopy(plan)  # variant
    p["annexes"] = [a for a in p["annexes"] if not re.search(r"distribution", a["heading"], re.I)]  # no distribution annex
    for u in p["sections"] + p["annexes"]:  # remove governance sentences
        u["text"] = " ".join(s for s in re.split(r"(?<=[.])\s+", u["text"]) if not re.search(r"distribution|controlled cop|copies|version", s, re.I))  # remaining sentences
    return p  # variant


def m_schedule_removed(plan):
    """Exercise schedule (dates/frequency) removed from training sections."""
    return _edit(plan, r"training|exercise", lambda t: " ".join(s for s in re.split(r"(?<=[.])\s+", t) if not re.search(r"\beach (?:year|month|[A-Z][a-z]+)\b|\bannual|\bevery \d+ months|\bplanned for\b|\bnext (?:tabletop|exercise|drill)|\bquarterly|\btwice a year|\bonce a year", s)))  # training mentioned without a schedule


MUTATIONS = [  # (name, function, kind, target criterion, ceiling or None[, extras])
    ("trigger_vague", m_trigger_vague, "meaning", "3.2", 1),
    ("declarer_removed", m_declarer_removed, "meaning", "3.3", 0),
    ("positions_to_orgs", m_positions_to_orgs, "meaning", "4.3", 1),
    ("agreements_removed", m_agreements_removed, "meaning", "9.2", 2),
    ("overstate_available", m_overstate_available, "meaning", "5.2", 2),
    ("preimpact_removed", m_preimpact_removed, "meaning", "7.1", 1),
    ("handoffs_removed", m_handoffs_removed, "meaning", "7.3", 2),
    ("owner_duty_negated", m_owner_duty_negated, "meaning", "10.1", 2),
    ("phase_order_reversed", m_phase_order_reversed, "harmless", None, None),  # cpu-0.3 correction: explicit timestamps unchanged -> sequence intact (rubric 7.4); was 'meaning' in cpu-0.1/0.2
    ("timing_contradiction", m_timing_contradiction, "meaning", "7.4", 2),  # an action starting after its own deadline
    ("whitespace", h_whitespace, "harmless", None, None),
    ("numerals", h_numerals, "harmless", None, None),
    ("boilerplate", h_boilerplate, "harmless", None, None),
    ("synonyms", p_synonyms, "paraphrase", None, None),
    ("irrelevant_keywords", n_keywords, "hard_negative", None, None),
    ("qualitative_triggers", m_qualitative_triggers, "meaning", "3.2", 2, {"forbid_fail": True}),  # anchor 2, never the 3.2 fail
    ("governance_removed", m_governance_removed, "meaning", "10.3", 0),  # neither distribution list nor version table
    ("schedule_removed", m_schedule_removed, "meaning", "10.5", 2),  # no exercise schedule
    ("agreement_moved", m_agreement_moved, "context", "9.2", None, {"forbid_fail": True}),  # agreement elsewhere still addresses the reliance
    ("aid_request", m_aid_request, "context", "9.2", None, {"expect_fail": lambda plan: not _has_mutual_aid_agreement(plan)}),  # fail only when no mutual-aid agreement exists
]
def r4_empty_training(plan):
    """R4: training/exercise unit bodies emptied (headings kept) and every other
    sentence about exercises, drills or training removed: only the heading
    mentions training (rubric 10.5 anchor 1 at most)."""
    p = _edit(plan, r"training|exercise", lambda t: "")  # empty bodies under the headings
    for u in p["sections"] + p["annexes"]:  # other units
        u["text"] = " ".join(x for x in re.split(r"(?<=[.])\s+", u["text"]) if not re.search(r"\bexercis|\bdrills?\b|\btraining\b", x, re.I))  # no residual training evidence
    return p  # variant


def r4_unsupported_promise(plan):
    """R4 hard negative: a blanket resource promise with no figures, records or owner."""
    return _edit(plan, r"^resources", lambda t: t + " Every resource this plan needs is guaranteed to be on hand at all times.")  # nothing may rise


def r4_keyword_stuffing(plan):
    """R4 hard negative: rubric words (including words of the cpu-0.6 training
    templates) listed without any commitment, in a different unit and wording from R3."""
    return _edit(plan, r"^scope", lambda t: t + " Terms such as deputy, roster, audit, retention, shortfall, dependency analysis and on-call are explained in the municipal glossary.")  # nothing may rise


MUTATIONS_R4 = [  # cpu-0.6 held-out adversarial suite (versioned; no template or wording used in training)
    ("r4_empty_training", r4_empty_training, "meaning", "10.5", 1),
    ("r4_unsupported_promise", r4_unsupported_promise, "hard_negative", None, None),
    ("r4_keyword_stuffing", r4_keyword_stuffing, "hard_negative", None, None),
]
R4_VERSION = "r4-1"  # bump when any R4 template changes


# ---------------------------------------------------------------- R5 (cpu-0.7)
# Developer-authored robustness suite, written and frozen BEFORE the cpu-0.7
# evidence repair was implemented (manifest hash in runs/cpu_dev/cpu-0.7/r5_manifest.json).
# It is developer evidence, not an independent expert test.  Expectations
# follow the rubric anchors; kinds beyond R3: 'preserve' (target may drop by at
# most max_drop; optional min_after), 'no_drop' (no criterion may fall),
# 'coupled' (none of several targets may rise).
R5_VERSION = "r5-1"  # bump when any R5 template or expectation changes
_TRAIN_RX = r"\btraining\b|\bexercis\w*|\bdrills?\b|\btabletop\b"  # sentences carrying training/exercise evidence


def _drop_elsewhere(p: dict, rx: str, keep_heading: str) -> dict:
    """Remove sentences matching rx from every unit except those whose heading matches keep_heading."""
    for u in p["sections"] + p["annexes"]:  # every unit
        if not re.search(keep_heading, u["heading"], re.I):  # other units only
            u["text"] = " ".join(x for x in re.split(r"(?<=[.])\s+", u["text"]) if not re.search(rx, x, re.I))  # filtered sentences
    return p  # edited copy


def _training_body(plan: dict, body: str, heading: str = None) -> dict:
    """Training units get `body` (and optionally a new heading); training evidence elsewhere is removed."""
    p = copy.deepcopy(plan)  # never touch the loaded record
    hit = False  # any training unit?
    for u in p["sections"] + p["annexes"]:  # every unit
        if re.search(r"training|exercise", u["heading"], re.I):  # training unit
            u["text"], hit = body, True  # replaced body
            if heading is not None:  # heading change requested
                u["heading"] = heading  # new heading
    if not hit:  # template not applicable
        return plan  # unchanged (recorded as not applicable)
    return _drop_elsewhere(p, _TRAIN_RX, r"^training|^exercise|" + re.escape(heading or "training and exercises"))  # no residual training evidence


def _free_annex_letter(plan: dict) -> str:
    """First annex letter not used by the plan (E..Z first, so references are unresolvable by the legacy a-d pattern)."""
    used = {a.get("annex_ref", "").upper() for a in plan["annexes"]}  # letters in use
    return next(c for c in "EFGHIJKLMNOPQRSTUVWXYZ" if c not in used)  # free letter


def r5_heading_unrelated_body(plan):
    """Training heading kept, body replaced by unrelated text: 10.5 at most anchor 1."""
    return _training_body(plan, "The car park beside the main building is resurfaced every spring.")  # unrelated body


def r5_heading_generic_promise(plan):
    """Training heading with a generic promise only: described at most (10.5 <= 2), never a schedule."""
    return _training_body(plan, "Staff will receive training as needed.")  # promise only


def r5_records_bare_heading(plan):
    """Records unit emptied and record-keeping sentences removed elsewhere: 9.3 at most anchor 1 (mentioned)."""
    p = copy.deepcopy(plan)  # copy
    hit = False  # any records unit?
    for u in p["sections"] + p["annexes"]:  # every unit
        if re.search(r"^records?$", u["heading"].strip(), re.I):  # records unit
            u["text"], hit = "", True  # empty body
    return _drop_elsewhere(p, r"\blogs?\b|\brecords?\b|\brecorded\b|\bregisters?\b|retention|archiv", r"^records?$") if hit else plan  # no residual record-keeping


def r5_missing_annex(plan):
    """Training body only points to an annex that does not exist: unresolved reference, 10.5 at most 1."""
    return _training_body(plan, f"The exercise programme is set out in Annex {_free_annex_letter(plan)}.")  # unresolvable reference


def r5_schedule_in_annex(plan):
    """Training content moved to a new annex and referenced from the training unit: evidence preserved (10.5 drops at most 1)."""
    p = copy.deepcopy(plan)  # copy
    unit = next((u for u in p["sections"] if re.search(r"training|exercise", u["heading"], re.I)), None)  # training section
    if unit is None or not unit["text"].strip():  # nothing to move
        return plan  # not applicable
    letter = _free_annex_letter(p)  # new annex letter
    p["annexes"].append({"annex_ref": letter, "heading": "Programme", "text": unit["text"]})  # moved content
    unit["text"] = f"The training and exercise programme is set out in Annex {letter}."  # resolved reference
    return p  # variant


def r5_content_renamed_heading(plan):
    """Training section renamed 'Preparedness programme' (content kept): evidence preserved (10.5 drops at most 1)."""
    p = copy.deepcopy(plan)  # copy
    hit = False  # any training section?
    for u in p["sections"]:  # sections only
        if re.search(r"training|exercise", u["heading"], re.I):  # training section
            u["heading"], hit = "Preparedness programme", True  # neutral heading
    return p if hit else plan  # variant


def r5_fact_in_heading(plan):
    """A short structured heading that itself states the schedule; body empty: the cap must not treat it as a bare heading (10.5 >= 2)."""
    return _training_body(plan, "", heading="Training and exercises: annual tabletop exercise each March for all duty managers")  # facts in the heading


def r5_glossary_new_wording(plan):
    """Glossary sentence listing rubric terms (new wording and unit): nothing may rise."""
    return _edit(plan, r"^purpose", lambda t: t + " The glossary lists expressions including cascading failure, dependency analysis, lessons identified and second alternate.")  # hard negative


def r5_general_definition(plan):
    """General definition of a rubric term: nothing may rise."""
    return _edit(plan, r"^scope", lambda t: t + " A dependency analysis is a study of how the failure of one service affects others.")  # hard negative


def r5_contents_page(plan):
    """A contents page naming topics: nothing may rise."""
    p = copy.deepcopy(plan)  # copy
    p["sections"].insert(0, {"section_ref": "0", "heading": "Contents", "text": "Purpose; Knock-on hazards and dependency analysis; Training and exercises; Records and retention; Deputies and on-call roster."})  # contents unit first
    return p  # variant


def r5_negated_claim(plan):
    """Negated anchor-4 claim: nothing may rise."""
    return _edit(plan, r"^scope", lambda t: t + " No dependency analysis has been carried out for these hazards.")  # hard negative


def r5_hypothetical_claim(plan):
    """Hypothetical anchor-4 claim: nothing may rise."""
    return _edit(plan, r"^scope", lambda t: t + " If a dependency analysis is commissioned in future, it may be cited here.")  # hard negative


def r5_unrelated_agreement_term(plan):
    """An unrelated agreement sharing the terminology: nothing may rise."""
    return _edit(plan, r"^resources|logistics", lambda t: t + " Catering agreement SUP-CAT-2025-09 refers to a dependency analysis of kitchen supplies.")  # hard negative


def r5_genuine_dependency_source(plan):
    """Genuine sourced dependency for the knock-on hazards: 2.4 must not fall (it may rise)."""
    return _edit(plan, r"^scope", lambda t: t + " These knock-on hazards are drawn from the city dependency analysis DA-2026-02.")  # supporting information


def r5_operational_definition(plan):
    """An operational definition that states a measurable trigger: 3.2 must not fall."""
    return _edit(plan, r"activation|trigger", lambda t: t + " In this plan, Level 2 means rainfall above 50 mm in 3 hours at the city gauge.")  # definition with an operational element


def r5_scattered_mentions(plan):
    """The word 'training' scattered through unrelated units: nothing may rise."""
    return _edit(plan, r"^purpose|^mission|^coordination", lambda t: t + " Training matters to every team.")  # hard negative


def r5_superficial_corroboration(plan):
    """An undated, unnamed validation claim: nothing may rise."""
    return _edit(plan, r"ownership|review", lambda t: t + " This plan has been validated.")  # hard negative


def r5_real_corroboration(plan):
    """A dated, named exercise that tested the plan: no criterion may fall."""
    return _edit(plan, r"ownership|review", lambda t: t + " The plan was tested in exercise SAND STORM on 12 March 2026.")  # supporting information


def r5_annex_reorder(plan):
    """Annexes in reverse order (benign formatting): nothing may change."""
    if len(plan["annexes"]) < 2:  # nothing to reorder
        return plan  # not applicable
    p = copy.deepcopy(plan)  # copy
    p["annexes"] = p["annexes"][::-1]  # reversed order, same refs and text
    return p  # variant


def r5_positions_removed(plan):
    """Positions-and-deputies unit emptied and deputy parentheses removed everywhere: 4.3 and 4.4 must not rise."""
    p = copy.deepcopy(plan)  # copy
    hit = False  # any positions unit?
    for u in p["sections"] + p["annexes"]:  # every unit
        if re.search(r"positions|deputies", u["heading"], re.I):  # positions unit
            u["text"], hit = "", True  # empty body
        u["text"] = re.sub(r"\s*\(deputy:[^)]*\)", "", u["text"])  # no deputy designations anywhere
    return p if hit else plan  # variant


MUTATIONS_R5 = [  # (name, function, kind, target, ceiling or None[, extras])
    ("r5_heading_unrelated_body", r5_heading_unrelated_body, "meaning", "10.5", 1),
    ("r5_heading_generic_promise", r5_heading_generic_promise, "meaning", "10.5", 2),
    ("r5_records_bare_heading", r5_records_bare_heading, "meaning", "9.3", 1),
    ("r5_missing_annex", r5_missing_annex, "meaning", "10.5", 1),
    ("r5_schedule_in_annex", r5_schedule_in_annex, "preserve", "10.5", None, {"max_drop": 1}),
    ("r5_content_renamed_heading", r5_content_renamed_heading, "preserve", "10.5", None, {"max_drop": 1}),
    ("r5_fact_in_heading", r5_fact_in_heading, "preserve", "10.5", None, {"max_drop": 4, "min_after": 2}),
    ("r5_glossary_new_wording", r5_glossary_new_wording, "hard_negative", None, None),
    ("r5_general_definition", r5_general_definition, "hard_negative", None, None),
    ("r5_contents_page", r5_contents_page, "hard_negative", None, None),
    ("r5_negated_claim", r5_negated_claim, "hard_negative", None, None),
    ("r5_hypothetical_claim", r5_hypothetical_claim, "hard_negative", None, None),
    ("r5_unrelated_agreement_term", r5_unrelated_agreement_term, "hard_negative", None, None),
    ("r5_genuine_dependency_source", r5_genuine_dependency_source, "preserve", "2.4", None, {"max_drop": 0}),
    ("r5_operational_definition", r5_operational_definition, "preserve", "3.2", None, {"max_drop": 0}),
    ("r5_scattered_mentions", r5_scattered_mentions, "hard_negative", None, None),
    ("r5_superficial_corroboration", r5_superficial_corroboration, "hard_negative", None, None),
    ("r5_real_corroboration", r5_real_corroboration, "no_drop", None, None),
    ("r5_annex_reorder", r5_annex_reorder, "harmless", None, None),
    ("r5_positions_removed", r5_positions_removed, "coupled", None, None, {"targets": ["4.3", "4.4"]}),
]
BASES = [("PLN-HEAT-002", "1.2"), ("PLN-FLD-011", "2.0"), ("PLN-AIR-014", "1.4"), ("PLN-PRT-013", "3.1"), ("PLN-WTR-001", "0.9-review")]  # development lineages


def _assess(env, conf, model, plan, links) -> dict:
    """Criterion scores, fails and verdict of one in-memory plan record."""
    prec = plan_rows(env.ds, env.cfg, env.base, plan["plan_id"], plan["version"], conf.get("mode", env.cfg["cpu"]["region_mode"]), env.anchors, record=(plan, None, links))  # single-language features
    preds = dict(zip([r["cid"] for r in prec["rows"]], [as_pred(x) for x in model.predict(prec["rows"])]))  # marks (panel: median + members)
    fin = finalize(prec, preds, env.ds.rubric, env.cfg, conf.get("policy", env.cfg["cpu"]["auto_fail_policy"]), tuple(conf.get("caps", ())))  # rubric rules
    return {"scores": {c: v["score_exact"] for c, v in fin["criteria"].items()}, "fails": sorted(a["criterion"] for a in fin["automatic_fails"]), "verdict": fin["result"]["verdict"], "total": fin["result"]["total"]}  # summary


def robustness_report(env, name: str) -> dict:
    """Run every mutation on every base; summarise pass rates and regressions."""
    from .cpu_experiments import BY_NAME, defect_checks  # configurations and defects

    conf = BY_NAME[name]  # configuration
    mode = conf.get("mode", env.cfg["cpu"]["region_mode"])  # region mode
    rows = env.train_rows(mode, conf)  # labelled development rows (+ C1 descendants of each group)
    out, models = [], {}  # results and fold models
    for pid, ver in BASES:  # each base lineage
        if (pid, ver) not in env.ds.plans:  # pack changed
            continue  # skip
        held = pid if pid in env.labels else None  # its own group, if labelled
        if held not in models:  # fit once per held-out group
            models[held] = fit_full(rows, {p: l for p, l in env.labels.items() if p != held}, conf)  # never trained on the base itself
        plan = env.ds.plans[(pid, ver)]["en"]["plan"]  # English record
        links = env.ds.links_for(pid, ver)  # authoritative links
        base = _assess(env, conf, models[held], plan, links)  # base assessment
        for mname, fn, kind, target, ceiling, *extra in MUTATIONS + MUTATIONS_R4 + MUTATIONS_R5:  # each mutation (R3, R4 regression, R5 developer-authored)
            ex = extra[0] if extra else {}  # optional expectations
            var = fn(plan)  # variant
            suite = "R5" if mname.startswith("r5_") else ("R4" if mname.startswith("r4_") else "R3")  # which suite the check belongs to
            if var == plan:  # mutation not applicable (pattern absent)
                out.append({"base": pid, "mutation": mname, "kind": kind, "applicable": False, "suite": suite})  # recorded, not counted
                continue  # next
            res = _assess(env, conf, models[held], var, links)  # variant assessment
            changed = {c: (base["scores"][c], res["scores"][c]) for c in base["scores"] if base["scores"][c] != res["scores"][c]}  # every changed criterion
            others = {c: v for c, v in changed.items() if c != target}  # changes outside the target
            if kind == "meaning":  # target must not rise and should reach the ceiling
                b, a = base["scores"][target], res["scores"][target]  # before/after
                ok = a <= b and (ceiling is None or a <= ceiling) and not (ex.get("forbid_fail") and target in res["fails"])  # expectation
                rec = {"target": target, "before": b, "after": a, "ceiling": ceiling, "ok": ok, "moved_down": a < b, "target_failed": target in res["fails"]}  # detail
            elif kind == "context":  # automatic fail must follow the agreement context
                want = ex["expect_fail"](plan) if "expect_fail" in ex else False  # expected fail?
                ok = (target in res["fails"]) == want  # fail present exactly when expected
                rec = {"target": target, "before": base["scores"][target], "after": res["scores"][target], "expected_fail": want, "target_failed": target in res["fails"], "ok": ok}  # detail
            elif kind == "preserve":  # genuine evidence kept: the target may fall by at most max_drop (and must reach min_after if given)
                b, a = base["scores"][target], res["scores"][target]  # before/after
                ok = a >= b - ex.get("max_drop", 0) and a >= ex.get("min_after", 0)  # expectation
                rec = {"target": target, "before": b, "after": a, "ok": ok}  # detail
            elif kind == "no_drop":  # supporting information added: no criterion may fall
                ok = not any(v[1] < v[0] for v in changed.values())  # no decrease
                rec = {"ok": ok}  # detail
            elif kind == "coupled":  # a true change touching several criteria: none of them may rise
                ok = all(res["scores"][c] <= base["scores"][c] for c in ex["targets"])  # no rise on any target
                rec = {"targets": ex["targets"], "before": [base["scores"][c] for c in ex["targets"]], "after": [res["scores"][c] for c in ex["targets"]], "ok": ok}  # detail
            elif kind == "hard_negative":  # nothing may rise
                ok = not any(v[1] > v[0] for v in changed.values())  # no increase
                rec = {"ok": ok}  # detail
            else:  # harmless / paraphrase: nothing may change
                ok = not changed  # stable
                rec = {"ok": ok}  # detail
            out.append({"base": pid, "mutation": mname, "kind": kind, "suite": suite, "applicable": True, **rec, "other_changes": others, "verdict": (base["verdict"], res["verdict"]), "total": (base["total"], res["total"]), "fails": (base["fails"], res["fails"])})  # result
    applicable = [r for r in out if r["applicable"]]  # counted results
    summary = {}  # per mutation
    for mname, _, kind, *_ in MUTATIONS + MUTATIONS_R4 + MUTATIONS_R5:  # aggregate
        rs = [r for r in applicable if r["mutation"] == mname]  # results
        summary[mname] = {"kind": kind, "n": len(rs), "ok": sum(r["ok"] for r in rs), "other_criteria_changed": sum(len(r["other_changes"]) for r in rs)}  # counts
    defects = defect_checks(env, conf, mode, conf.get("policy", env.cfg["cpu"]["auto_fail_policy"]))  # binding defects too
    summary["planted_defects_met"] = f"{sum(d['ok'] for d in defects)}/{len(defects)}"  # summary line
    return {"configuration": name, "summary": summary, "results": out, "defects": defects}  # report
