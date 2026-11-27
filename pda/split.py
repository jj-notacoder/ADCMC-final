"""Grouped, stratified half split of the expert-scored gold set.

Purpose
    Freeze a development half (for tuning) and a locked half (for one final
    report) BEFORE any optimisation, as the technical brief requires
    ("split it in half: tune on one half, report on the other").

Inputs
    gold_scores_path: the starter-pack gold_scores.json (labels are read ONLY
        to stratify; they are never printed or returned).
    seed: integer seed so the split is reproducible.

Output
    A manifest dict with plan IDs per half, file hashes, the seed and the
    constraints that were satisfied.  Labels are not included.

Assumptions
    * Every gold plan is its own lineage group (audit: max cross-plan 5-gram
      Jaccard is 0.063, so there are no near-duplicates).  Language versions of
      one plan share a plan_id and therefore always stay in the same half.
    * Stratification targets: verdict, bilingual availability, drafted-by-model
      provenance, and "Refused only because of an automatic fail".

Failure behaviour
    Raises ValueError if no split satisfies the constraints, rather than
    silently relaxing them.
"""

import hashlib  # sha256 hashes freeze the exact files the split was made from
import itertools  # combinations() enumerates every possible half split
import json  # gold_scores.json and the manifest are JSON
import random  # seeded choice among the valid balanced splits
from pathlib import Path  # path handling that works on Windows and POSIX


def _sha256(path: Path) -> str:
    """Return 'sha256:<hex>' for the bytes of one file (used to freeze inputs)."""
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()  # hash raw bytes so encoding cannot change it


def _strata(plan: dict) -> dict:
    """Derive the stratification attributes of one gold plan.

    Returns verdict, whether an Arabic version exists, and whether the plan was
    refused only by an automatic fail (total >= 65 but verdict Refused).
    """
    return {  # one small dict per plan; used only inside this module
        "verdict": plan["verdict"],  # human verdict: Pass / Conditional / Refused
        "bilingual": len(plan["files"]) > 1,  # True when both .en and .ar files are supplied
        "af_only": plan["verdict"] == "Refused" and plan["total"] >= 65,  # refused purely by an automatic fail
    }


def make_split(gold_scores_path: str, plans_dir: str, seed: int = 20261115) -> dict:
    """Enumerate all 6/6 splits, keep the balanced ones, pick one with the seed.

    Balance constraints (each half):
      * Pass, Conditional and Refused counts differ by at most 1 between halves;
      * bilingual plans differ by at most 1;
      * "Refused only by automatic fail" plans differ by at most 1;
      * drafted_by_model plans differ by at most 1 (keeps exclusion logic testable
        on both halves).
    """
    gold_path = Path(gold_scores_path)  # location of the label file
    gold = json.loads(gold_path.read_text(encoding="utf-8"))  # read labels (stratification only)
    plans = gold["plans"]  # list of 12 scored plans
    ids = [p["plan_id"] for p in plans]  # stable order as given in the file
    strata = {p["plan_id"]: _strata(p) for p in plans}  # attributes per plan
    drafted = {}  # plan_id -> True when the English plan names a drafting model family
    for p in plans:  # read the plan file itself (not a label) for drafting provenance
        plan_file = Path(plans_dir) / Path(p["files"][0]).name  # the first listed file is the English version
        drafted[p["plan_id"]] = json.loads(plan_file.read_text(encoding="utf-8"))["drafted_by_model"] is not None  # provenance flag

    def balanced(dev: tuple) -> bool:
        """True when the candidate development half satisfies every constraint."""
        hold = [i for i in ids if i not in dev]  # the complement is the locked half
        checks = []  # collect one absolute difference per constraint
        for v in ("Pass", "Conditional", "Refused"):  # verdict balance
            checks.append(abs(sum(strata[i]["verdict"] == v for i in dev) - sum(strata[i]["verdict"] == v for i in hold)))  # count difference
        checks.append(abs(sum(strata[i]["bilingual"] for i in dev) - sum(strata[i]["bilingual"] for i in hold)))  # language balance
        checks.append(abs(sum(strata[i]["af_only"] for i in dev) - sum(strata[i]["af_only"] for i in hold)))  # auto-fail-only refusals
        checks.append(abs(sum(drafted[i] for i in dev) - sum(drafted[i] for i in hold)))  # drafting provenance balance
        return max(checks) <= 1  # every constraint within one plan

    half = len(ids) // 2  # 12 plans -> 6 per half
    candidates = [c for c in itertools.combinations(sorted(ids), half) if balanced(c)]  # all valid dev halves, sorted for determinism
    if not candidates:  # never silently relax constraints
        raise ValueError("no split satisfies the stratification constraints")  # caller must decide what to relax
    dev = sorted(random.Random(seed).choice(candidates))  # seeded, reproducible choice
    hold = sorted(i for i in ids if i not in dev)  # complement
    files = {p["plan_id"]: p["files"] for p in plans}  # plan file names per plan (both languages)
    return {  # manifest: IDs, hashes and settings only, no labels
        "seed": seed,  # reproduce with the same seed
        "method": "enumerate all 6/6 splits; keep balanced; seeded choice",  # human-readable method
        "n_valid_candidates": len(candidates),  # how constrained the choice was
        "constraints": ["verdict counts", "bilingual", "refused-by-auto-fail-only", "drafted_by_model"],  # what was balanced
        "groups": "one group per plan_id (language versions stay together); audit max 5-gram Jaccard 0.063",  # lineage rule
        "development": dev,  # tuning half
        "locked": hold,  # final-report half, never used for tuning
        "gold_scores_sha256": _sha256(gold_path),  # freeze the label file version
        "plan_file_sha256": {f: _sha256(Path(plans_dir) / Path(f).name) for pid in ids for f in files[pid]},  # freeze every plan file
        "always_development": ["PLN-WTR-001 (reference worked example)", "PLN-HEAT-002 and its 10 planted-defect copies"],  # non-gold dev material
    }


def counts_by_half(manifest: dict, gold_scores_path: str) -> dict:
    """Aggregate stratum counts per half (no per-plan labels) for the audit log."""
    gold = json.loads(Path(gold_scores_path).read_text(encoding="utf-8"))  # labels, aggregated only
    st = {p["plan_id"]: _strata(p) for p in gold["plans"]}  # per-plan strata
    out = {}  # half name -> counts
    for half in ("development", "locked"):  # both halves
        ids = manifest[half]  # IDs in this half
        out[half] = {  # aggregate counts only
            "Pass": sum(st[i]["verdict"] == "Pass" for i in ids),  # number of Pass plans
            "Conditional": sum(st[i]["verdict"] == "Conditional" for i in ids),  # number of Conditional plans
            "Refused": sum(st[i]["verdict"] == "Refused" for i in ids),  # number of Refused plans
            "bilingual": sum(st[i]["bilingual"] for i in ids),  # plans with an Arabic version
            "refused_by_auto_fail_only": sum(st[i]["af_only"] for i in ids),  # AF-only refusals
        }
    return out  # safe to print
