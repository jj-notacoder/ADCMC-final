"""cpu-0.9 final-sprint contracts (FINAL_MODEL_ACCEPTANCE.md F04-F08, F14).

Layers: ELIGIBILITY (10.5 qualification), FAIL (band policy, provenance,
Refused), BOUNDARY (duplicate IDs), PROFILE (strict prior), GUARD (competition
refusal).  Developer-authored wording; bounds only where the rubric gives a bound."""

import copy
import re
import json
import subprocess
import sys
from pathlib import Path

import pytest

from pda.adapter import _index
from pda.cpu_experiments import BY_NAME, PROFILES
from pda.cpu_model import finalize, plan_rows
from pda.features import AnchorSpace

ROOT = Path(__file__).resolve().parent.parent
PID, VER = "PLN-FLD-011", "2.0"


@pytest.fixture(scope="module")
def ctx(ds, cfg_base):
    cfg, base = cfg_base
    return ds, cfg, base, ds.plans[(PID, VER)]["en"]["plan"], ds.links_for(PID, VER), AnchorSpace(ds.rubric)


def rows_of(ctx, plan):
    ds, cfg, base, _, links, anchors = ctx
    return plan_rows(ds, cfg, base, PID, VER, "heading_elig", anchors, record=(plan, None, links))


def training(plan, body):
    p = copy.deepcopy(plan)
    for u in p["sections"] + p["annexes"]:
        if re.search(r"training|exercise", u["heading"], re.I):
            u["text"] = body
        else:
            u["text"] = " ".join(x for x in re.split(r"(?<=[.])\s+", u["text"]) if not re.search(r"train|exercis|drill|tabletop|rehears|simulat", x, re.I))
    return p


def e105(ctx, body):
    return next(r for r in rows_of(ctx, training(ctx[3], body))["rows"] if r["cid"] == "10.5")["eligibility"]


# ------------------------------------------------------------- ELIGIBILITY: 10.5 qualification

@pytest.mark.parametrize("body,capped", [
    ("Duty managers rehearse the evacuation procedure every March in a tabletop session.", False),  # paraphrase: activity + cadence + participants
    ("A drill is held with the Police Traffic Operations Commander and the crossing crews.", False),  # activity + participants, no keyword 'exercise'
    ("The duty officer dispatches two tankers and logs each delivery.", True),  # logistics under a training heading
    ("Training, exercises and drills.", True),  # topic-word list
    ("The car park beside the main building is resurfaced every spring.", True),  # unrelated body
    ("", True),  # empty heading
])
def test_training_heading_needs_a_qualifying_provision(ctx, body, capped):
    assert e105(ctx, body)["mention_only"] is capped


def test_held_exercise_elsewhere_prevents_the_cap(ctx):
    p = training(ctx[3], "")
    u = next(u for u in p["sections"] if re.search(r"ownership", u["heading"], re.I))
    u["text"] += " The plan was tested in exercise SAND STORM on 12 March 2026."
    e = next(r for r in rows_of(ctx, p)["rows"] if r["cid"] == "10.5")["eligibility"]
    assert not e["mention_only"] and e["qualified_elsewhere"]


# ------------------------------------------------------------- FAIL: band policy, provenance, Refused

def _fin(ctx, marks, band, found=None):
    ds, cfg = ctx[0], ctx[1]
    prec = rows_of(ctx, ctx[3])
    if found:
        prec["facts"]["found_fails"] = prec["facts"]["found_fails"] + [found]
    c = {**cfg, "cpu": {**cfg["cpu"], "auto_fail_band": band}}
    return finalize(prec, marks, ds.rubric, c, "apply", ("key", "coverage", "count", "sequence", "eligibility"))


def test_fail_band_policy_changes_only_score_triggered_fails(ctx):
    marks = {r["cid"]: 3 for r in rows_of(ctx, ctx[3])["rows"]}
    marks["1.5"] = 1
    found = {"criterion": "9.2", "reason": "test: text-found reliance without agreement"}
    a, b = _fin(ctx, marks, "rubric_max", found), _fin(ctx, marks, "zero_only", found)
    fa, fb = {x["criterion"] for x in a["automatic_fails"]}, {x["criterion"] for x in b["automatic_fails"]}
    assert "1.5" in fa and "1.5" not in fb  # score 1: a fail only under the rubric_max reading
    assert "9.2" in fa and "9.2" in fb  # text-found fail fixed under both readings
    assert a["result"]["verdict"] == "Refused" and b["result"]["verdict"] == "Refused"  # any active fail -> Refused


def test_failure_event_records_rule_authority_and_agreement(ctx):
    marks = {r["cid"]: 3 for r in rows_of(ctx, ctx[3])["rows"]}
    marks["1.5"] = 1
    ev = _fin(ctx, marks, "rubric_max")["criteria"]["1.5"]["failure_event"]
    assert ev["status"] == "active" and ev["raw_mark"] == 1 and ev["final_mark"] == 1.0 and ev["rule"]["effective_max"] == 1
    assert ev["judges_required"] == 1 and ev["judges_in_band"] == 1 and ev["agreement"] is True and ev["authority"] == "cpu_estimate"


def test_unknown_band_policy_is_refused(ctx):
    with pytest.raises(ValueError):
        _fin(ctx, {r["cid"]: 3 for r in rows_of(ctx, ctx[3])["rows"]}, "lenient")


# ------------------------------------------------------------- BOUNDARY / PROFILE / GUARD

def test_duplicate_record_ids_are_quarantined_not_overwritten():
    q = []
    out = _index([{"resource_id": "RES-1", "quantity": 5}, {"resource_id": "RES-2"}, {"resource_id": "RES-1", "quantity": 9}], "resource_id", "inventory.json", q)
    assert set(out) == {"RES-2"} and q and "RES-1" in q[0]["errors"][0]


def test_strict_profiles_use_the_group_cross_fitted_prior():
    assert BY_NAME["v9-strict"]["prior_mode"] == "crossfit"  # cpu-0.9 strict single (round-1 baseline A of cpu-1.1)
    sel = BY_NAME[PROFILES["STRICT_RELEASE_SINGLE"]]  # cpu-1.1: the one selected single estimator
    assert sel["model"] == "ordinal" and sel["prior_mode"] == "crossfit" and "members" not in sel
    panel = BY_NAME[PROFILES["HISTORICAL_STRICT_PANEL"]]  # historical comparator only
    assert all(m.get("prior_mode") == "crossfit" for m in panel["members"] if m["model"] != "rule")
    assert len({m["model"] for m in panel["members"]}) == len(panel["members"]) == 3  # distinct method lineages, no copies
    assert BY_NAME[PROFILES["LEGACY_CONTROL"]].get("prior_mode", "insample") == "insample"  # the historical control is labelled as such


def test_competition_invocation_refuses_while_eligibility_is_unconfirmed():
    r = subprocess.run([sys.executable, "-m", "pda", "cpu-score", "PLN-WTR-001", "--competition"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "competition run refused" in (r.stderr + r.stdout) and "one_family_exception" in (r.stderr + r.stdout)


