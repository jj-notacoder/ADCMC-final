"""Human review step (TB step 6) and a static bilingual reviewer view.

apply_review(record, rubric, ...)
    A named reviewer overrides criterion scores (reason required), dismisses
    automatic fails (reason required) and may set the final verdict.  Totals,
    domain scores, automatic fails and the proposed verdict are recomputed by
    the existing exact-arithmetic rubric code; the system's original
    proposal is kept unchanged under `system_proposal`.  Nothing here sets
    `verdict_final` unless the reviewer passes it explicitly.
render_report(record, rubric)
    One self-contained HTML page (no scripts, no network) for the reviewer:
    verdict, totals, domains, fails, flags, conditions and every criterion
    with its verified quote.  Arabic text comes from the rubric itself
    (domain names, criterion texts, conditions, verdict rules); the fixed
    labels and sentence templates (UI_LABELS, _exec_ar, LIMITATIONS) await an
    Arabic-speaking reviewer (REPORT_TRANSLATION_STATUS). Every number in both
    languages comes from one structured fact set (report_facts). No text is
    generated.
Failure behaviour
    Invalid input (unknown criterion, score outside 0-4, empty reason or
    reviewer, unknown verdict) raises ReviewError; nothing is written.
"""

import copy  # records are never edited in place
import hashlib  # audit hashes
import html  # escaping for the report
import json  # canonical serialisation for hashes
import re  # date format check
from fractions import Fraction  # exact scores

from .pipeline import score_from_criteria  # existing totals / verdict / conditions

VERDICTS = ("Pass", "Conditional", "Refused")  # schema enum


class ReviewError(ValueError):
    """Invalid reviewer action (nothing is applied)."""


def record_sha(record: dict) -> str:
    """sha256 of a record's canonical JSON (audit trail)."""
    return "sha256:" + hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()  # stable hash


def apply_review(record: dict, rubric, reviewer: str, overrides=(), dismissals=(), verdict_final=None, at=None, margin=3, facility_condition_criteria=("8.4",), conditions=(), signoff: bool = False) -> dict:
    """Return a reviewed copy of a scorecard / CPU assessment.

    overrides:  [(criterion_id, new_score, reason)]
    dismissals: [(criterion_id, reason)] automatic fails the reviewer rejects
    conditions: [(criterion_id or "#N", owner, due "YYYY-MM-DD")] owner / due date of
                a condition, completed by the reviewer (kept across reviews
                and re-applied after recomputation)
    signoff:    the named reviewer signs off; requires verdict_final and
                records the reviewer, time and the hash of the signed record
    """
    if not isinstance(reviewer, str) or not reviewer.strip():  # a person must be named
        raise ReviewError("reviewer name is required")  # refuse
    if verdict_final is not None and verdict_final not in VERDICTS:  # schema enum
        raise ReviewError(f"verdict_final must be one of {VERDICTS}")  # refuse
    if signoff and verdict_final is None:  # a sign-off is a decision on the final verdict
        raise ReviewError("sign-off requires an explicit final verdict")  # refuse
    for cid, owner, due in conditions:  # condition assignments
        if not isinstance(owner, str) or not owner.strip():  # an owner must be named
            raise ReviewError(f"condition {cid}: owner is required")  # refuse
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(due or "")):  # ISO date
            raise ReviewError(f"condition {cid}: due date must be YYYY-MM-DD")  # refuse
    crit_by = {c["id"]: c for c in rubric.criteria}  # rubric criteria
    out = copy.deepcopy(record)  # never modify the input
    recs = {c["id"]: c for c in out["criteria"]}  # criterion records
    log = list(out.get("review", {}).get("overrides", []))  # earlier review actions are kept
    for cid, new, reason in overrides:  # score overrides
        if cid not in recs:  # unknown criterion
            raise ReviewError(f"unknown criterion {cid}")  # refuse
        if not isinstance(new, int) or isinstance(new, bool) or not 0 <= new <= 4:  # schema range
            raise ReviewError(f"score for {cid} must be an integer 0-4")  # refuse
        if not isinstance(reason, str) or not reason.strip():  # schema minLength 1
            raise ReviewError(f"a reason is required to override {cid}")  # refuse
        log.append({"criterion": cid, "from": recs[cid]["score"], "to": new, "reason": reason.strip(), "kind": "score_override", "reviewer": reviewer, "at": at})  # logged with reason
        recs[cid]["score"] = new  # applied
        recs[cid]["flags"] = list(recs[cid].get("flags", [])) + ["overridden_by_reviewer"]  # visible
    dismissed = set()  # criteria whose fails were dismissed
    for cid, reason in dismissals:  # automatic-fail dismissals
        if cid not in recs:  # unknown criterion
            raise ReviewError(f"unknown criterion {cid}")  # refuse
        if not isinstance(reason, str) or not reason.strip():  # reason required
            raise ReviewError(f"a reason is required to dismiss the automatic fail on {cid}")  # refuse
        dismissed.add(cid)  # remember
        log.append({"criterion": cid, "reason": reason.strip(), "kind": "dismiss_automatic_fail", "reviewer": reviewer, "at": at})  # logged with reason
    before = {"total": record.get("total"), "verdict_proposed": record.get("verdict_proposed"), "automatic_fails": record.get("automatic_fails", []), "domain_scores": record.get("domain_scores")}  # system proposal
    fails = []  # automatic fails after review
    overridden = {o[0] for o in overrides}  # criteria with a new score
    for a in record.get("automatic_fails", []):  # existing fails
        cid = a["criterion"] if isinstance(a, dict) else a  # schema allows strings
        if cid in dismissed:  # rejected by the reviewer
            continue  # dropped (logged above)
        src = a.get("source") if isinstance(a, dict) else None  # 'found' or 'score' (CPU records add 'decided_by')
        mx = crit_by[cid].get("auto_fail_max_score")  # rubric threshold
        if cid in overridden and src != "found" and mx is not None and recs[cid]["score"] > mx:  # a score-based fail no longer holds
            continue  # rubric rule no longer met
        fails.append(a)  # keep
    have = {a["criterion"] if isinstance(a, dict) else a for a in fails}  # criteria failing now
    for cid in overridden:  # a reviewer score at or below a fail threshold triggers the rubric fail
        mx, when = crit_by[cid].get("auto_fail_max_score"), crit_by[cid].get("auto_fail_applies_when")  # rule
        if mx is not None and recs[cid]["score"] <= mx and cid not in have and cid not in dismissed:  # new score-based fail
            if when is None or (out.get("cpu_context") or {}).get(when) is True:  # context known true (or none required)
                fails.append({"criterion": cid, "reason": crit_by[cid].get("auto_fail_en"), "source": "score", "decided_by": "reviewer_score"})  # fail
            else:  # context unknown: the reviewer must decide explicitly
                recs[cid]["flags"] = list(recs[cid]["flags"]) + ["auto_fail_context_unknown"]  # visible
    scores = {c: Fraction(r["score"]) for c, r in recs.items()}  # exact marks
    res = score_from_criteria(rubric, scores, fails, out.get("facility_flags", []), margin, facility_condition_criteria)  # existing rubric arithmetic
    out.update(domain_scores=res["domain_scores"], total=res["total"], weight_scored_4_pct=res["weight_scored_4_pct"], automatic_fails=fails, verdict_proposed=res["verdict"], conditions=res["conditions"])  # recomputed after review
    out["system_proposal"] = out.get("system_proposal", before)  # the first system proposal survives repeated reviews
    assigned = {a["criterion"]: a for a in record.get("review", {}).get("condition_assignments", [])}  # earlier assignments survive
    for cid, owner, due in conditions:  # new assignments
        if not any(c.get("criterion") == cid for c in out["conditions"]) and not (cid.startswith("#") and cid[1:].isdigit() and 1 <= int(cid[1:]) <= len(out["conditions"])):  # an existing condition, by criterion or by position (#1 = first; facility-flag conditions have no criterion)
            raise ReviewError(f"no condition for criterion {cid} in the recomputed record")  # refuse
        assigned[cid] = {"criterion": cid, "owner": owner.strip(), "due": due, "reviewer": reviewer, "at": at}  # assignment
        log.append({"criterion": cid, "reason": f"condition owner {owner.strip()}, due {due}", "kind": "condition_assigned", "reviewer": reviewer, "at": at})  # logged
    for k, c in enumerate(out["conditions"], 1):  # apply assignments to the recomputed conditions
        a = assigned.get(c.get("criterion")) or assigned.get(f"#{k}")  # assignment for this condition (by criterion or position)
        if a:  # completed by the reviewer
            c["owner"], c["due"] = a["owner"], a["due"]  # schema fields
    out["review"] = {"reviewer": reviewer.strip(), "verdict_final": verdict_final, "overrides": log, "condition_assignments": list(assigned.values())}  # set by the person only
    if signoff:  # explicit named sign-off by the person
        out["review"]["signoff"] = {"reviewer": reviewer.strip(), "at": at, "verdict_final": verdict_final, "statement": "The named reviewer confirms the final verdict and the review actions listed.", "record_sha256_before_signoff": record_sha(out)}  # traceable
    out["review_status"] = "signed_off" if signoff else ("final_verdict_set" if verdict_final else "reviewed_awaiting_final_verdict")  # explicit state
    return out  # reviewed copy


UI_LABELS = {  # fixed interface labels and verdict names (English, Arabic); the Arabic has NOT been reviewed by an Arabic-speaking reviewer (REPORT_TRANSLATION_STATUS)
    "title": ("Plan desk assessment report", "تقرير التقييم المكتبي للخطة"),
    "experimental": ("Draft assessment - not an official scorecard", "تقييم تجريبي آلي - ليس بطاقة تقييم رسمية"),
    "executive": ("Executive assessment", "الخلاصة التنفيذية"),
    "proposed": ("Proposed verdict", "الحكم المقترح"),
    "final": ("Final verdict (reviewer)", "الحكم النهائي (المراجع)"),
    "awaiting": ("Awaiting reviewer", "بانتظار المراجع"),
    "total": ("Total", "المجموع"),
    "domains": ("Domain findings", "نتائج المجالات"),
    "decisive": ("Decisive evidence", "الأدلة الحاسمة"),
    "fails": ("Automatic fails", "حالات الرسوب التلقائي"),
    "flags": ("Facility contradictions", "تعارضات بيانات المنشآت"),
    "inventory": ("Inventory discrepancies", "تعارضات المخزون"),
    "conditions": ("Conditions", "الشروط"),
    "assumptions": ("Untested assumptions (quoted in the plan's language)", "افتراضات غير مختبرة (مقتبسة بلغة الخطة)"),
    "criteria": ("Criteria and verified evidence", "المعايير والأدلة الموثقة"),
    "method": ("Method and provenance", "المنهجية والمصدر"),
    "limitations": ("Limitations", "القيود"),
    "review_flags": ("Items for the reviewer", "بنود للمراجعة"),
    "overrides": ("Reviewer actions and sign-off", "إجراءات المراجع والاعتماد"),
    "none": ("None", "لا يوجد"),
    "to_assign": ("to be assigned by the reviewer", "يحددها المراجع"),
    "Pass": ("Pass", "مقبول"),
    "Conditional": ("Conditional", "مقبول بشروط"),
    "Refused": ("Refused", "مرفوض"),
}
REPORT_TRANSLATION_STATUS = "Arabic interface labels and explanatory templates have not yet been reviewed by an Arabic-speaking reviewer; domain names, criteria, conditions and verdict rules use the official rubric Arabic."


def _bi(key: str) -> str:
    """'English / Arabic' label HTML."""
    en, ar = UI_LABELS[key]  # pair
    return f'{html.escape(en)}<span class="ar" lang="ar" dir="rtl">{html.escape(ar)}</span>'  # both languages


def report_facts(record: dict, rubric) -> dict:
    """Structured facts the report is rendered from (shared by both languages,
    so English and Arabic cannot disagree on a number)."""
    dom = record["domain_scores"]  # domain scores
    fails = [a if isinstance(a, dict) else {"criterion": a} for a in record.get("automatic_fails", [])]  # normalised fails
    caps = record.get("caps_applied", {})  # CPU caps (code arithmetic / heuristics)
    return {  # facts
        "verdict": record["verdict_proposed"], "total": record["total"], "w4": record.get("weight_scored_4_pct"),  # headline
        "n_fails": len(fails), "fails": fails, "n_flags": len(record.get("facility_flags", [])),  # fails and flags
        "below60": [d for d, v in dom.items() if v < 60], "below40": [d for d, v in dom.items() if v < 40],  # thresholds (rubric verdict rules)
        "n_review": len(record.get("review_flags", [])), "n_conditions": len(record.get("conditions", [])),  # attention
        "inventory": {c: v for c, v in caps.items() if c in ("5.1", "5.2", "5.3")},  # inventory-related ceilings
        "final": record.get("review", {}).get("verdict_final"), "reviewer": record.get("review", {}).get("reviewer"),  # human decision
    }


def _exec_en(f: dict) -> str:
    """English executive sentence (template over the facts)."""
    s = f"Proposed verdict: {f['verdict']}. Total {f['total']} of 100; criteria scored 4 cover {f['w4']}% of the weight. Automatic fails: {f['n_fails']}. Facility contradictions: {f['n_flags']}."  # headline
    s += f" Domains below 60: {', '.join(f['below60']) or 'none'}; below 40: {', '.join(f['below40']) or 'none'}."  # thresholds
    s += f" Conditions: {f['n_conditions']}. Items for the reviewer: {f['n_review']}."  # attention
    return s  # sentence


def _exec_ar(f: dict) -> str:
    """Arabic executive sentence (fixed template; same numbers as English)."""
    s = f"الحكم المقترح: {UI_LABELS[f['verdict']][1]}. المجموع {f['total']} من 100؛ وتغطي المعايير الحاصلة على الدرجة 4 نسبة {f['w4']}% من الوزن. حالات الرسوب التلقائي: {f['n_fails']}. تعارضات بيانات المنشآت: {f['n_flags']}."  # headline
    s += f" المجالات دون 60: {'، '.join(f['below60']) or 'لا يوجد'}؛ ودون 40: {'، '.join(f['below40']) or 'لا يوجد'}."  # thresholds
    s += f" الشروط: {f['n_conditions']}. بنود للمراجعة: {f['n_review']}."  # attention
    return s  # sentence


LIMITATIONS = [  # fixed limitation statements (EN, AR)
    ("This is an automated draft assessment, not an official scorecard; it proposes, a person decides.", "هذا تقييم تجريبي آلي وليس بطاقة تقييم رسمية؛ النظام يقترح والقرار للمراجع البشري."),
    ("The English text was assessed; the Arabic version was used only to compare numbers (criterion 10.4).", "قُيِّم النص الإنجليزي للخطة، واستُخدمت النسخة العربية لمقارنة الأرقام فقط (المعيار 10.4)."),
    ("Quotations are copied verbatim from the plan in its original language.", "الاقتباسات منقولة حرفياً من الخطة بلغتها الأصلية."),
    ("Agreement, timing and scenario checks are lexical; flagged items need a reviewer.", "فحوص الاتفاقيات والتوقيت والسيناريو لفظية، والبنود المشار إليها تحتاج إلى مراجع."),
    ("Measured accuracy rests on 7 practice plans and 6 held-back plans; no fresh independent test exists.", "تستند الدقة المقيسة إلى 7 خطط تطوير و6 خطط مكشوفة؛ ولا يوجد اختبار مستقل جديد."),
]


def render_report(record: dict, rubric) -> str:
    """Render the shared, self-contained bilingual assessment layout."""
    from .report_layout import render_assessment

    return render_assessment(record, rubric)
