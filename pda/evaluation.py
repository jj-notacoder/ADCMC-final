"""Calibration metrics and guarded access to expert labels.

GoldStore
    Loads gold_scores.json but returns labels of LOCKED-half plans only when
    constructed with allow_locked=True (used solely by `pda final-eval`).
Metrics (human = reference rows, system = columns)
    * per-criterion quadratic weighted kappa on a half-step ordinal scale
      0, 0.5, ..., 4 (9 categories, distances preserved; system medians such as
      2.5 are NOT rounded).  Undefined kappa (no variance) is reported as None
      with its sample count, never as perfect agreement.
    * exact agreement, within-one agreement, MAE (pooled, per domain, per criterion)
    * verdict confusion matrix; false-pass rate = plans whose system verdict
      ranks above the human verdict / plans evaluated (Refused < Conditional <
      Pass), with an exact Clopper-Pearson 95% interval
    * over-strict rate, automatic-fail and facility-flag precision / recall
"""

import json  # label file
import math  # binomial terms
from pathlib import Path  # paths

from .scoring import VERDICT_RANK  # Refused < Conditional < Pass


class GoldStore:
    """Expert labels behind a split guard."""

    def __init__(self, gold_path: str, split_path: str, allow_locked: bool = False):
        """Load labels and the frozen split manifest."""
        self._gold = {p["plan_id"]: p for p in json.loads(Path(gold_path).read_text(encoding="utf-8"))["plans"]}  # plan_id -> label record
        self.split = json.loads(Path(split_path).read_text(encoding="utf-8"))  # frozen manifest
        self.allow_locked = allow_locked  # guard flag

    def ids(self, half: str) -> list:
        """Plan IDs of one half ('development' or 'locked')."""
        if half == "locked" and not self.allow_locked:  # protect the holdout
            raise PermissionError("locked-half IDs/labels requested without allow_locked=True")  # loud failure
        return list(self.split[half])  # copy

    def label(self, plan_id: str) -> dict:
        """Label record for one plan, refusing locked plans unless allowed."""
        if plan_id in self.split["locked"] and not self.allow_locked:  # holdout guard
            raise PermissionError(f"{plan_id} is in the locked half")  # loud failure
        return self._gold[plan_id]  # label


def qwk(human: list, system: list, categories=None) -> tuple:
    """Quadratic weighted kappa on a half-step scale. Returns (kappa or None, n).

    Values are doubled (0..8) so x.5 marks are their own category.
    """
    cats = categories or list(range(9))  # 0, 0.5, ..., 4 doubled
    h = [int(round(2 * x)) for x in human]  # doubled human labels (integers stay even)
    s = [int(round(2 * x)) for x in system]  # doubled system marks
    n = len(h)  # sample size
    if n == 0:  # nothing to compare
        return None, 0  # undefined
    k = len(cats)  # number of categories
    obs = [[0] * k for _ in range(k)]  # observed joint counts
    for a, b in zip(h, s):  # fill
        obs[a][b] += 1  # count pair
    ha = [sum(r) for r in obs]  # human marginals
    sb = [sum(obs[i][j] for i in range(k)) for j in range(k)]  # system marginals
    num = den = 0.0  # weighted disagreement observed / expected
    for i in range(k):  # rows
        for j in range(k):  # columns
            w = (i - j) ** 2 / (k - 1) ** 2  # quadratic weight
            num += w * obs[i][j]  # observed
            den += w * ha[i] * sb[j] / n  # expected under independence
    return (None if den == 0 else 1 - num / den), n  # undefined when no expected disagreement


def clopper_pearson(x: int, n: int, alpha: float = 0.05) -> tuple:
    """Exact binomial confidence interval for x successes in n trials (bisection)."""
    if n == 0:  # no trials
        return (None, None)  # undefined

    def cdf(k, p):
        """P(X <= k) for X ~ Binomial(n, p)."""
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))  # direct sum (n is small)

    def solve(f, target):
        """Find p in [0,1] with f(p) = target for a monotone decreasing f."""
        lo, hi = 0.0, 1.0  # search interval
        for _ in range(60):  # 60 halvings -> ~1e-18 precision
            mid = (lo + hi) / 2  # midpoint
            if f(mid) > target:  # still above: move right
                lo = mid  # shrink from the left
            else:  # below: move left
                hi = mid  # shrink from the right
        return (lo + hi) / 2  # root

    lower = 0.0 if x == 0 else solve(lambda p: cdf(x - 1, p), 1 - alpha / 2)  # P(X >= x) = alpha/2  <=>  P(X <= x-1) = 1 - alpha/2 (decreasing in p)
    upper = 1.0 if x == n else solve(lambda p: cdf(x, p), alpha / 2)  # P(X <= x) = alpha/2
    return (lower, upper)  # interval


def evaluate(results: list, rubric) -> dict:
    """Aggregate metrics.

    results: [{"plan_id", "human_scores": {cid: int}, "system_scores": {cid: float|None},
               "human_verdict", "system_verdict", "human_auto_fails": [cids],
               "system_auto_fails": [cids], "human_facility_flags": int, "system_facility_flags": int}]
    Criteria with system score None (incomplete) count against coverage and are
    excluded from agreement metrics.
    """
    out = {"n_plans": len(results), "per_criterion": {}, "per_domain": {}}  # result container
    pooled_h, pooled_s = [], []  # all criterion pairs
    missing = 0  # incomplete criterion scores
    for cid in rubric.criterion_ids:  # per criterion
        pairs = [(r["human_scores"][cid], r["system_scores"][cid]) for r in results if r["system_scores"].get(cid) is not None]  # scored pairs
        missing += sum(1 for r in results if r["system_scores"].get(cid) is None)  # coverage loss
        h, s = [p[0] for p in pairs], [p[1] for p in pairs]  # split
        kappa, n = qwk(h, s)  # QWK (None when undefined)
        out["per_criterion"][cid] = {"n": n, "qwk": kappa, "exact": _mean([a == b for a, b in pairs]), "within_one": _mean([abs(a - b) <= 1 for a, b in pairs]), "mae": _mean([abs(a - b) for a, b in pairs]), "mean_signed_error": _mean([b - a for a, b in pairs])}  # metrics
        pooled_h += h  # pool
        pooled_s += s  # pool
    for d in rubric.domains:  # per domain pooled metrics
        ids = rubric.criteria_in(d["id"])  # criteria of the domain
        pairs = [(r["human_scores"][c], r["system_scores"][c]) for r in results for c in ids if r["system_scores"].get(c) is not None]  # pairs
        kappa, n = qwk([p[0] for p in pairs], [p[1] for p in pairs])  # pooled QWK
        out["per_domain"][d["id"]] = {"n": n, "qwk": kappa, "exact": _mean([a == b for a, b in pairs]), "mae": _mean([abs(a - b) for a, b in pairs])}  # metrics
    kappa, n = qwk(pooled_h, pooled_s)  # pooled across criteria (diagnostic: criteria are not independent)
    out["pooled"] = {"n_pairs": n, "qwk": kappa, "exact": _mean([a == b for a, b in zip(pooled_h, pooled_s)]), "within_one": _mean([abs(a - b) <= 1 for a, b in zip(pooled_h, pooled_s)]), "mae": _mean([abs(a - b) for a, b in zip(pooled_h, pooled_s)]), "mean_signed_error": _mean([b - a for a, b in zip(pooled_h, pooled_s)])}  # pooled
    out["coverage"] = {"criterion_scores_missing": missing, "of": len(results) * len(rubric.criterion_ids)}  # coverage
    labels = ["Refused", "Conditional", "Pass"]  # verdict order
    out["confusion"] = {h: {s: sum(1 for r in results if r["human_verdict"] == h and r["system_verdict"] == s) for s in labels + ["incomplete"]} for h in labels}  # rows human, columns system
    done = [r for r in results if r["system_verdict"] in VERDICT_RANK]  # plans with a verdict
    fp = sum(1 for r in done if VERDICT_RANK[r["system_verdict"]] > VERDICT_RANK[r["human_verdict"]])  # false passes
    strict = sum(1 for r in done if VERDICT_RANK[r["system_verdict"]] < VERDICT_RANK[r["human_verdict"]])  # too strict
    out["false_pass"] = {"count": fp, "n": len(done), "rate": fp / len(done) if done else None, "ci95": clopper_pearson(fp, len(done)), "denominator": "plans with a system verdict"}  # with exact CI
    out["over_strict"] = {"count": strict, "n": len(done), "rate": strict / len(done) if done else None}  # downgrades
    out["verdict_exact"] = {"count": sum(1 for r in done if r["system_verdict"] == r["human_verdict"]), "n": len(done)}  # verdict accuracy
    out["total_mae"] = _mean([abs(r["system_total"] - r["human_total"]) for r in done if r.get("system_total") is not None])  # total error
    tp = sum(len(set(r["human_auto_fails"]) & set(r["system_auto_fails"])) for r in results)  # correctly detected fails
    out["auto_fail"] = {"tp": tp, "system": sum(len(set(r["system_auto_fails"])) for r in results), "human": sum(len(set(r["human_auto_fails"])) for r in results)}  # counts
    out["auto_fail"]["precision"] = tp / out["auto_fail"]["system"] if out["auto_fail"]["system"] else None  # undefined when none proposed
    out["auto_fail"]["recall"] = tp / out["auto_fail"]["human"] if out["auto_fail"]["human"] else None  # undefined when none exist
    return out  # metrics dict


def always_refused_baseline(results: list) -> dict:
    """Diagnostic baseline: verdict Refused for every plan (zero false passes, useless)."""
    fake = [{**r, "system_verdict": "Refused"} for r in results]  # every plan refused
    done = len(fake)  # plans
    return {"false_pass": 0, "verdict_exact": sum(1 for r in fake if r["human_verdict"] == "Refused"), "n": done, "over_strict": sum(1 for r in fake if r["human_verdict"] != "Refused")}  # summary


def _mean(xs: list):
    """Mean of a list (None when empty)."""
    xs = list(xs)  # materialise
    return sum(xs) / len(xs) if xs else None  # avoid division by zero
