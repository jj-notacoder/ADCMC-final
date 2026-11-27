"""Rubric loading: the rubric is data, never code.

Input
    A rubric JSON file (for example rubric_v1.0.json) and its JSON Schema.
Output
    A `Rubric` object exposing domains, criteria, exact criterion weights,
    verdict rules and scoring notes, plus the file's sha256 for provenance.
Assumptions
    Only the structure is checked here (schema + internal consistency).  The
    v1.0 expectations (10 domains, 44 criteria, weights 8..5) are asserted in
    the tests, NOT in code, so a revised rubric file changes scoring without
    any code edit.
Failure behaviour
    Raises `RubricError` with a precise message on any schema or consistency
    problem; nothing is silently repaired.
"""

import hashlib  # file hash recorded in every scorecard for traceability
import json  # the rubric is a JSON file
from dataclasses import dataclass, field  # light, typed container for the rubric
from fractions import Fraction  # exact weights: 12/5 must stay exactly 2.4
from pathlib import Path  # portable file paths

from jsonschema import Draft202012Validator  # the pack schemas are draft 2020-12


class RubricError(ValueError):
    """Raised when a rubric file is invalid or internally inconsistent."""


@dataclass
class Rubric:
    """In-memory rubric. All fields come from the file; nothing is hard-coded."""

    version: str  # rubric version string, e.g. "1.0"
    domains: list  # list of domain dicts as in the file (id, weight, names)
    criteria: list  # list of criterion dicts as in the file (anchors, auto-fail fields)
    verdict_rules: dict  # thresholds used by the verdict function
    scoring_notes: list  # criterion-specific conventions (5.1, 7.1, 10.4 in v1.0)
    sha256: str  # hash of the exact file loaded
    raw: dict = field(repr=False)  # untouched parsed file, kept for provenance

    def __post_init__(self):
        """Build ID lookup tables once, right after construction."""
        self._by_id = {c["id"]: c for c in self.criteria}  # criterion ID -> criterion dict
        self._domain_by_id = {d["id"]: d for d in self.domains}  # domain ID -> domain dict

    @property
    def criterion_ids(self) -> list:
        """Criterion IDs in file order (the order used everywhere for output)."""
        return [c["id"] for c in self.criteria]  # preserve the rubric's own order

    def criterion(self, cid: str) -> dict:
        """Return one criterion dict by ID; KeyError if the ID is unknown."""
        return self._by_id[cid]  # dictionary built once in load_rubric

    def domain_of(self, cid: str) -> str:
        """Return the domain ID a criterion belongs to."""
        return self._by_id[cid]["domain"]  # stored on the criterion in the file

    def domain_weight(self, did: str) -> Fraction:
        """Exact domain weight as a Fraction (str() avoids binary float error)."""
        return Fraction(str(self._domain_by_id[did]["weight"]))  # e.g. "12" -> 12, "7.5" -> 15/2

    def criteria_in(self, did: str) -> list:
        """Criterion IDs of one domain, in rubric order."""
        return [c["id"] for c in self.criteria if c["domain"] == did]  # filter by domain field

    def criterion_weight(self, cid: str) -> Fraction:
        """Criterion weight = domain weight / number of criteria in that domain (TB)."""
        did = self.domain_of(cid)  # which domain the criterion is in
        return self.domain_weight(did) / len(self.criteria_in(did))  # exact division

    @property
    def total_weight(self) -> Fraction:
        """Sum of domain weights (100 in v1.0); used for the weight-at-4 percentage."""
        return sum((self.domain_weight(d["id"]) for d in self.domains), Fraction(0))  # exact sum

    def note_for(self, cid: str) -> list:
        """Scoring notes that apply to one criterion (may be empty)."""
        return [n for n in self.scoring_notes if n.get("criterion") == cid]  # notes are keyed by criterion ID


def _sha256(path: Path) -> str:
    """'sha256:<hex>' of a file's bytes."""
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()  # hash the raw bytes


def load_rubric(path: str, schema_path: str) -> Rubric:
    """Load, schema-validate and consistency-check a rubric file.

    Consistency rules (beyond the schema): unique domain and criterion IDs;
    every criterion's domain exists; every domain has at least one criterion;
    positive total weight; verdict rules contain the thresholds the verdict
    function needs.
    """
    p = Path(path)  # rubric file
    data = json.loads(p.read_text(encoding="utf-8"))  # parse JSON (UTF-8 per the pack README)
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))  # rubric.schema.json
    errors = sorted(Draft202012Validator(schema).iter_errors(data), key=lambda e: list(e.path))  # all schema errors, stable order
    if errors:  # refuse an invalid rubric instead of guessing
        raise RubricError("rubric schema errors: " + "; ".join(f"{list(e.path)}: {e.message}" for e in errors[:5]))  # first five errors
    dom_ids = [d["id"] for d in data["domains"]]  # domain IDs in file order
    crit_ids = [c["id"] for c in data["criteria"]]  # criterion IDs in file order
    if len(set(dom_ids)) != len(dom_ids):  # duplicate domain IDs would double count weights
        raise RubricError("duplicate domain id")  # precise failure
    if len(set(crit_ids)) != len(crit_ids):  # duplicate criterion IDs would be ambiguous
        raise RubricError("duplicate criterion id")  # precise failure
    unknown = [c["id"] for c in data["criteria"] if c["domain"] not in dom_ids]  # criteria pointing at missing domains
    if unknown:  # cannot compute a domain score for these
        raise RubricError(f"criteria with unknown domain: {unknown}")  # list the offenders
    empty = [d for d in dom_ids if d not in {c["domain"] for c in data["criteria"]}]  # domains with no criteria
    if empty:  # mean over zero criteria is undefined
        raise RubricError(f"domains without criteria: {empty}")  # list the offenders
    rules = data.get("verdict_rules", {})  # verdict thresholds live in the file
    needed = [("Pass", "min_total"), ("Pass", "min_domain_score"), ("Pass", "min_weight_scored_4_pct"), ("Conditional", "min_total"), ("Conditional", "min_domain_score")]  # keys the verdict function reads
    missing = [f"{a}.{b}" for a, b in needed if b not in rules.get(a, {})]  # keys absent from the file
    if missing:  # without them the verdict cannot be data-driven
        raise RubricError(f"verdict_rules missing: {missing}")  # precise failure
    rub = Rubric(  # build the container
        version=data["version"],  # e.g. "1.0"
        domains=data["domains"],  # as in file
        criteria=data["criteria"],  # as in file
        verdict_rules=rules,  # thresholds
        scoring_notes=data.get("scoring_notes", []),  # optional conventions
        sha256=_sha256(p),  # provenance
        raw=data,  # full original
    )
    if rub.total_weight <= 0:  # a zero total weight makes percentages undefined
        raise RubricError("total domain weight must be positive")  # precise failure
    return rub  # ready for scoring


def rubric_from_dict(data: dict, schema_path: str, tmp_dir: str) -> Rubric:
    """Load a rubric from an in-memory dict (used by tests that change a weight).

    The dict is written to `tmp_dir` so the same validated file path is used.
    """
    path = Path(tmp_dir) / "rubric_modified.json"  # temporary file location
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")  # keep Arabic text readable
    return load_rubric(str(path), schema_path)  # same validation as a real file
