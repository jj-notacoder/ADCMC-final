"""Pure scoring and verdict functions (no I/O, no models).

Formulas (technical brief, also stored in the rubric's `scoring` block):
    domain score   = 100 * mean(criterion scores in the domain) / 4
    total          = sum(domain weight * domain score / 100)
    criterion wt   = domain weight / number of criteria in the domain
    weight at 4 %  = 100 * sum(criterion weights scored exactly 4) / total weight

All arithmetic uses `fractions.Fraction`, so 71.15 is exactly 1423/20 and a
threshold test such as "total >= 80" is never disturbed by float error.
Rounding happens only in `present()` for display.

Failure behaviour: functions raise `IncompleteScores` when a criterion has no
score, because a domain mean over missing values would be fabricated.
"""

from decimal import ROUND_HALF_UP, Decimal  # presentation rounding: 2 decimal places, half up
from fractions import Fraction  # exact rational arithmetic

VERDICT_RANK = {"Refused": 0, "Conditional": 1, "Pass": 2}  # ordinal order used for false-pass counting


class IncompleteScores(ValueError):
    """Raised when scores are missing, so totals cannot be computed honestly."""


def as_fraction(x) -> Fraction:
    """Convert int / Fraction / float / numeric string to an exact Fraction.

    Floats go through str() so 2.5 becomes 5/2 exactly, not a binary approximation.
    """
    if isinstance(x, Fraction):  # already exact
        return x  # nothing to do
    return Fraction(str(x))  # str() of a float is its shortest decimal form


def domain_scores(rubric, scores: dict) -> dict:
    """Return {domain_id: Fraction score 0-100} from criterion scores.

    `scores` maps every criterion ID to a number (median values like 2.5 are
    allowed).  Raises IncompleteScores if any criterion is missing or None.
    """
    missing = [c for c in rubric.criterion_ids if scores.get(c) is None]  # criteria without a value
    if missing:  # never average over invented values
        raise IncompleteScores(f"no score for criteria {missing}")  # tell the caller exactly which
    out = {}  # domain ID -> score
    for d in rubric.domains:  # every domain in rubric order
        ids = rubric.criteria_in(d["id"])  # its criteria
        mean = sum(as_fraction(scores[c]) for c in ids) / len(ids)  # exact mean on the 0-4 scale
        out[d["id"]] = 100 * mean / 4  # scale to 0-100
    return out  # exact domain scores


def total_score(rubric, dscores: dict) -> Fraction:
    """Weighted total = sum(domain weight * domain score / 100)."""
    return sum((rubric.domain_weight(d) * dscores[d] / 100 for d in dscores), Fraction(0))  # exact sum


def weight_scored_4_pct(rubric, scores: dict) -> Fraction:
    """Percentage of total weight carried by criteria whose FINAL score is exactly 4.

    A fractional median such as 3.5 is not 4 and does not count.
    """
    w4 = sum((rubric.criterion_weight(c) for c in rubric.criterion_ids if scores.get(c) is not None and as_fraction(scores[c]) == 4), Fraction(0))  # weights of 4s
    return 100 * w4 / rubric.total_weight  # as a percentage of all weight


def propose_verdict(total, min_domain, automatic_fail: bool, weight4_pct, facility_flag: bool, rules: dict) -> str:
    """Return 'Pass', 'Conditional' or 'Refused' from the rubric's verdict rules.

    Pass:        total >= Pass.min_total, no automatic fail, every domain >=
                 Pass.min_domain_score, weight-at-4 >= Pass.min_weight_scored_4_pct,
                 and no unresolved facility flag.
    Conditional: total >= Conditional.min_total, no automatic fail, every domain
                 >= Conditional.min_domain_score (so ONE low domain already fails).
    Refused:     everything else.
    A facility flag can only lower Pass to Conditional; it never raises Refused.
    """
    total, min_domain, weight4_pct = as_fraction(total), as_fraction(min_domain), as_fraction(weight4_pct)  # exact comparisons
    p, c = rules["Pass"], rules["Conditional"]  # threshold blocks from the rubric file
    can_conditional = (not automatic_fail) and total >= as_fraction(c["min_total"]) and min_domain >= as_fraction(c["min_domain_score"])  # every Conditional rule
    if not can_conditional:  # short of Conditional -> Refused (includes any automatic fail)
        return "Refused"  # facility flag is irrelevant here: it never upgrades
    pass_rules = (  # every Pass rule, read from data
        total >= as_fraction(p["min_total"])  # total threshold
        and min_domain >= as_fraction(p["min_domain_score"])  # no domain below the Pass floor
        and weight4_pct >= as_fraction(p["min_weight_scored_4_pct"])  # enough weight scored 4
        and not (facility_flag and p.get("no_unresolved_facility_flag", True))  # unresolved flag caps at Conditional
    )
    return "Pass" if pass_rules else "Conditional"  # misses any Pass rule -> Conditional


def near_threshold_flags(rubric, total, dscores: dict, margin=3) -> list:
    """Plan-level review flags: total within `margin` of the total thresholds,
    or a domain within `margin` of the domain thresholds (inclusive: |x-t| <= margin).

    Thresholds come from the rubric (65/80 and 40/60 in v1.0).
    """
    r = rubric.verdict_rules  # threshold source
    m = as_fraction(margin)  # exact margin
    flags = []  # collected flags, deterministic order
    for t in sorted({as_fraction(r["Conditional"]["min_total"]), as_fraction(r["Pass"]["min_total"])}):  # e.g. 65, 80
        if abs(as_fraction(total) - t) <= m:  # inclusive boundary convention
            flags.append(f"total_near_{present(t)}")  # e.g. total_near_65.0
    for d, s in dscores.items():  # every domain
        for t in sorted({as_fraction(r["Conditional"]["min_domain_score"]), as_fraction(r["Pass"]["min_domain_score"])}):  # e.g. 40, 60
            if abs(as_fraction(s) - t) <= m:  # inclusive
                flags.append(f"domain_{d}_near_{present(t)}")  # e.g. domain_3_near_60.0
    return flags  # list of strings


def present(x, places: int = 2) -> float:
    """Round an exact value for display only (half up), returned as float.

    Never feed the result back into threshold decisions.
    """
    q = Decimal(1).scaleb(-places)  # 0.01 for two places
    f = as_fraction(x)  # exact input
    return float((Decimal(f.numerator) / Decimal(f.denominator)).quantize(q, rounding=ROUND_HALF_UP))  # decimal rounding avoids 0.125 -> 0.12 surprises


def build_conditions(rubric, final_scores: dict, facility_flags: list, verdict: str, facility_condition_criteria=("8.4",)) -> list:
    """Conditions for a Pass/Conditional plan, in the reference order.

    Order: one condition per facility flag; then criteria listed in
    `facility_condition_criteria` scoring below 3; then every other criterion
    below 3 in rubric order.  Owner and due date stay null for the reviewer.
    Refused plans get no conditions (TB step 7 applies to Pass/Conditional).
    """
    if verdict not in ("Pass", "Conditional"):  # TB: conditions belong to Pass/Conditional plans
        return []  # refusal reasons are reported separately
    out = []  # ordered conditions
    for f in facility_flags:  # facility flags always come first
        out.append({  # schema fields + one added field linking the flag
            "criterion": None,  # not tied to a single criterion
            "text": f"Correct the claim in Section {f['section_ref']}: the plan states {f['claim']['field']} = {f['claim']['value']}, but the facility record for {f['asset_id']} says {f['record_value']}",  # reference wording
            "owner": None,  # set by the reviewer
            "due": None,  # set by the reviewer
            "facility_flag": {"section_ref": f["section_ref"], "asset_id": f["asset_id"]},  # added field: which flag
        })
    below = [c for c in rubric.criterion_ids if final_scores.get(c) is not None and as_fraction(final_scores[c]) < 3]  # every criterion below 3, rubric order
    first = [c for c in facility_condition_criteria if c in below]  # facility-reliance criteria follow the flags
    for cid in first + [c for c in below if c not in first]:  # then the rest in rubric order
        out.append({"criterion": cid, "text": rubric.criterion(cid).get("condition_en", rubric.criterion(cid)["text_en"]), "owner": None, "due": None})  # rubric condition text
    return out  # ordered list
