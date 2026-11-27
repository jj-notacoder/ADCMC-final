"""Record validation for CPU assessments (cpu-1.1): three separate questions.

1. Experimental-record validity: does a one-judge record satisfy the versioned
   experimental schema `schemas/experimental/cpu_single_judge_scorecard.v1.schema.json`?
2. Official-schema validity: does it satisfy the UNCHANGED official schema
   (`Challenge_02_Starter_Pack/schemas/scorecard.schema.json`)?  A genuine
   one-judge record cannot: the official schema needs at least two judges.
3. Competition eligibility: the brief requires at least two independent model
   families; this release intentionally uses one classical CPU model family,
   so it is not eligible unless the organisers grant an explicit exception.
Also: `verify_record_quotes` re-checks every quote of a record against the
plan text it cites (no unverified quote may reach a record).
"""

import json  # records and schemas
from pathlib import Path  # paths

ROOT = Path(__file__).resolve().parent.parent  # project root
EXPERIMENTAL_SCHEMA = ROOT / "schemas" / "experimental" / "cpu_single_judge_scorecard.v1.schema.json"  # versioned experimental schema
EXPERIMENTAL_ID = "cpu_single_judge_scorecard/1.0"  # value of the record's 'experimental_schema' field
ONE_FAMILY_STATEMENT = "Draft for a human reviewer. The marks come from one trained scoring model; the brief asks for two independent model families, so this entry counts only if the organisers accept a single model."  # stated plainly in every record and report


def experimental_validator():
    """Draft 2020-12 validator of the experimental single-judge schema."""
    from jsonschema import Draft202012Validator  # MIT

    return Draft202012Validator(json.loads(EXPERIMENTAL_SCHEMA.read_text(encoding="utf-8")))  # validator


def schema_errors(validator, record: dict) -> list:
    """Sorted unique error messages (empty = valid)."""
    return sorted({e.message for e in validator.iter_errors(record)})  # messages


def competition_status(record: dict) -> dict:
    """Competition eligibility of a record, from what it actually contains."""
    fams = {j.get("family") for j in record.get("judges", [])}  # declared families
    blockers = []  # unmet requirements
    if len(fams) < 2:  # brief: at least two independent model families
        blockers.append("fewer than two independent model families (one scoring model; no organiser exception recorded)")  # G07
    if record.get("assessment_type") == "cpu_experimental" or record.get("official_scorecard") is False:  # experimental record
        blockers.append("draft assessment record, not an official scorecard")  # stated
    return {"eligible": not blockers, "blockers": blockers}  # status


def validate_record(record: dict, official_validator) -> dict:
    """The three statuses for one record (never merged into one 'valid')."""
    exp = schema_errors(experimental_validator(), record) if record.get("experimental_schema") == EXPERIMENTAL_ID else ["record does not declare the experimental single-judge schema"]  # 1
    off = schema_errors(official_validator, {k: v for k, v in record.items()})  # 2 (unchanged official schema)
    return {"experimental_schema": {"id": EXPERIMENTAL_ID, "valid": not exp, "errors": exp}, "official_schema": {"valid": not off, "errors": off}, "competition": competition_status(record)}  # 3 kept apart


def verify_record_quotes(record: dict, units: list) -> list:
    """Re-verify every quote in a record against the unit it cites.

    Returns one entry per rejected quote (criterion, where, reason); the empty
    list means every quote is the exact text of its cited section.  Checks the
    criterion quote and, when present, the judge's own quote."""
    from .text import verify_quote  # the shared validator

    bad = []  # rejections
    for c in record.get("criteria", []):  # every criterion
        for where, q, ref in (("criterion", c.get("quote"), c.get("section_ref")), ("judge_assessment", (c.get("judge_assessment") or {}).get("quote"), (c.get("judge_assessment") or {}).get("section_ref"))):  # both places a quote can sit
            if q is None:  # no quote claimed
                continue  # nothing to verify
            chk = verify_quote(q, ref, units, min_words=3)  # exact text in the cited unit
            if not chk["valid"]:  # fabricated or misattributed
                bad.append({"criterion": c["id"], "where": where, "quote": q, "section_ref": ref, "reason": chk["reason"]})  # logged
    return bad  # rejections
