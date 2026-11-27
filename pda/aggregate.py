"""Per-criterion aggregation (pure): judgments + code facts -> criterion record.

Rules (technical brief + DECISIONS.md):
  * score = median of VALID judge scores (exact; 2 and 3 give 2.5, never rounded);
  * a code cap from checks lowers the median when an anchor makes higher
    levels impossible (e.g. a cited inventory ID that does not exist rules
    out 5.1 = 4); the flag `capped_by_check` records it;
  * flag `judge_disagreement` when valid scores differ by >= 2;
  * a MODEL-proposed automatic fail needs every panel judge to be valid and
    EITHER to score <= auto_fail_max_score OR to report the failure as found
    in the text (rubric: "or when that failure is found anywhere in the plan
    whatever the score"); where the rubric restricts the fail to a context,
    every judge must also report that context as true; an invalid or missing
    judge is not agreement;
  * code-found fails (checks.found_fails) are deterministic and need no vote;
  * no valid judgment -> score None, status 'incomplete' (never a zero).
Record fields follow the scorecard schema (id, score, judge_scores, quote,
section_ref, flags) plus added fields: score_exact, score_status, reason,
judgments, evidence, automatic_fail.
"""

from fractions import Fraction  # exact medians
from statistics import median_low, median_high  # the two middle values of an even list


def exact_median(values: list) -> Fraction:
    """Median as an exact Fraction: mean of the two middle values when even."""
    v = sorted(values)  # order the marks
    return (Fraction(median_low(v)) + Fraction(median_high(v))) / 2  # equals the middle value when odd


def _representative(valid: list, final: Fraction):
    """Valid judgment whose score is closest to the final score (panel order breaks ties)."""
    return min(valid, key=lambda j: abs(Fraction(j["score"]) - final)) if valid else None  # stable min keeps panel order


def aggregate_criterion(criterion: dict, judgments: list, deterministic=None, cap=None, found_fails=(), absent=None) -> dict:
    """Build the criterion record.

    judgments:     list from judging.judge_criterion, in panel order ([] if none ran)
    deterministic: {"score", "reason", "evidence"} when code decided the score
    cap:           (max_score, reason) from checks, or None
    found_fails:   code-found automatic fails for this criterion
    absent:        mapping provenance when the criterion was declared absent
    """
    cid = criterion["id"]  # criterion ID
    max_af = criterion.get("auto_fail_max_score")  # None when the criterion has no automatic fail
    when = criterion.get("auto_fail_applies_when")  # context restriction, if any
    rec = {"id": cid, "score": None, "judge_scores": [j["score"] if j["valid"] else None for j in judgments], "quote": None, "section_ref": None, "flags": [], "score_exact": None, "score_status": None, "reason": None, "judgments": judgments}  # schema fields + added fields
    af = None  # automatic-fail record for this criterion
    if deterministic is not None or absent is not None:  # code decided: no model call was made
        det = deterministic or {"score": 0, "reason": "No relevant text found after a broad search of every section, annex and heading.", "evidence": absent}  # absence -> 0 (TB step 2)
        final = Fraction(det["score"])  # exact score
        rec.update(score_status="absent" if deterministic is None else "deterministic", reason=det["reason"], evidence=det["evidence"])  # provenance
        rec["flags"].append("deterministic")  # visible to the reviewer
        if max_af is not None and final <= max_af and when is None:  # rubric score rule, decided by code
            af = {"criterion": cid, "reason": criterion.get("auto_fail_en") or det["reason"], "source": "score", "decided_by": "code"}  # deterministic fail
        elif max_af is not None and final <= max_af:  # context-dependent fail but no judge reported the context
            rec["flags"].append("auto_fail_context_unknown")  # reviewer must decide
    else:  # judged by the panel
        valid = [j for j in judgments if j["valid"]]  # verified judgments only
        if not valid:  # nobody produced a verified judgment
            rec.update(score_status="incomplete", reason="No valid judgment after bounded retries: " + "; ".join(f"{j['judge']}: {j['rejection']}" for j in judgments))  # never a zero
            rec["flags"].append("incomplete")  # reviewer and run status see it
            for f in found_fails:  # code-found fails still stand
                af = {"criterion": cid, "reason": f["reason"], "source": "found", "decided_by": "code"}  # deterministic
            rec["automatic_fail"] = af  # may be None
            return rec  # cannot score
        final = exact_median([j["score"] for j in valid])  # exact median of valid marks
        scores = [j["score"] for j in valid]  # valid marks
        if max(scores) - min(scores) >= 2:  # TB: judges differ by 2 or more
            rec["flags"].append("judge_disagreement")  # highlight
        if len(valid) < len(judgments):  # some judge failed
            rec["flags"].append("judge_invalid:" + ",".join(j["judge"] for j in judgments if not j["valid"]))  # which ones
        rep = _representative(valid, final)  # verified quote to show
        rec.update(quote=rep["quote"], section_ref=rep["section_ref"], reason=rep["reason"], score_status="scored")  # representative evidence
        if max_af is not None:  # criterion has a score-based automatic fail
            all_valid = len(valid) == len(judgments)  # every panel judge produced a verified mark
            all_low = all_valid and all(s <= max_af for s in scores)  # unanimous low mark
            ctx_ok = when is None or (all_valid and all(j["context_flag"] for j in valid))  # unanimous context, if required
            all_found = all_valid and all(j.get("auto_fail_found") for j in valid)  # every judge found the failure in the text
            if (all_low or all_found) and ctx_ok:  # model-proposed fail confirmed by every judge
                af = {"criterion": cid, "reason": criterion.get("auto_fail_en"), "source": "score" if all_low else "found", "decided_by": "panel_unanimous"}  # fail
            elif final <= max_af or any(s <= max_af for s in scores) or any(j.get("auto_fail_found") for j in valid):  # some support for a fail, not unanimous
                rec["flags"].append("auto_fail_not_unanimous")  # reviewer must look
    if cap is not None and final > cap[0]:  # anchor-implied ceiling from a code fact
        final = Fraction(cap[0])  # lower to the cap
        rec["flags"].append(f"capped_by_check:{cap[1]}")  # say why
    for f in found_fails:  # code-found fails (whatever the score)
        af = {"criterion": cid, "reason": f["reason"], "source": "found", "decided_by": "code"}  # deterministic fail wins
    rec["score_exact"] = float(final)  # exact median as a number (x.0 or x.5)
    if final.denominator == 1:  # integer score: schema field holds it
        rec["score"] = int(final)  # e.g. 3
    else:  # x.5 cannot go in an integer field (C1)
        rec["score_status"] = "fractional_median"  # reviewer resolves
        rec["flags"].append("fractional_median")  # visible
    rec["automatic_fail"] = af  # None or the fail record
    return rec  # criterion record
