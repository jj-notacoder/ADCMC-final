"""cpu-1.0 release contracts (FINAL_MODEL_ACCEPTANCE.md G04, G06-G08).

Paired cases: every rejection rule has a control proving genuine evidence is
kept.  Wording is developer-authored and independent of any known plan."""

import copy
import json
import re
from pathlib import Path

import pytest

from pda.cpu_cli import eligible_judges
from pda.cpu_experiments import Env, assessment
from pda.cpu_model import fit_full, plan_rows
from pda.evidence import extract
from pda.features import _denied, eligible_view, generic_elements

ROOT = Path(__file__).resolve().parent.parent
SPEC = json.loads((ROOT / "config" / "criterion_facets.json").read_text(encoding="utf-8"))
GEN = generic_elements(SPEC)


def v24(text):
    pe = extract({"plan_id": "PLN-TST-980", "version": "t", "language": "en", "annexes": [], "sections": [{"section_ref": "1", "heading": "Scope", "text": text}]})
    return eligible_view(pe, SPEC["2.4"], GEN).sentences[0]


# ------------------------------------------------------------------ negation scope (G04)

@pytest.mark.parametrize("text,counts", [
    ("Knock-on hazards are drawn from the dependency analysis of 2025.", True),  # affirmed (control)
    ("No dependency analysis has been carried out for the knock-on hazards.", False),  # denied
    ("No exercise or dependency analysis was completed for these hazards.", False),  # coordinated negation
    ("Neither an exercise nor a dependency analysis supports the knock-on list.", False),  # neither ... nor
    ("No exercise occurred, but the knock-on hazards are drawn from the dependency analysis of 2025.", True),  # contrast ends the scope
])
def test_denied_claims_supply_nothing_affirmed_claims_are_kept(text, counts):
    s = v24(text)
    assert ("dependency_source" in s.facets) is counts
    assert ("dependency analysis" in s.match) is counts  # a denied claim is also blanked for anchor similarity (original text untouched)
    assert "dependency analysis" in s.text.lower()  # quotes still come from the original span


def test_scope_rule_directly():
    assert _denied("no ") and _denied("not been ") and _denied("no exercise or ") and not _denied("no exercise occurred, but a ") and not _denied("regulation ")


def test_operational_prohibitions_and_number_abbreviations_stay_evidence():
    pe = extract({"plan_id": "PLN-TST-981", "version": "t", "language": "en", "annexes": [], "sections": [{"section_ref": "1", "heading": "Recovery", "text": "Do not stand down until river levels fall below 2 m for 24 hours, as decided by the Flood Incident Commander. The Municipality leads under Regulation No. 4 of 2022."}]})
    a = eligible_view(pe, SPEC["8.2"], GEN).sentences[0]
    b = eligible_view(pe, SPEC["4.1"], GEN).sentences[1]
    assert {"standdown", "trigger_quant", "position"} <= a.facets and a.match == pe.sentences[0].match  # nothing blanked
    assert b.negated is False and b.match == pe.sentences[1].match


# ------------------------------------------------------------------ 10.5 lower anchor (G04)

@pytest.fixture(scope="module")
def env(ds, cfg_base, tmp_path_factory):
    from pda.evaluation import GoldStore
    cfg, base = cfg_base
    cfg = copy.deepcopy(cfg)
    cfg["cpu"]["feature_cache_dir"] = str(tmp_path_factory.mktemp("fc_v10"))
    gold = GoldStore(str(base / cfg["dataset"]["root"] / "gold" / "gold_scores.json"), str(ROOT / "splits" / "gold_split.json"))
    return Env(ds, cfg, base, gold, tmp_path_factory.mktemp("runs_v10"))


def training_body(plan, body):
    p = copy.deepcopy(plan)
    for u in p["sections"] + p["annexes"]:
        if re.search(r"training|exercise", u["heading"], re.I):
            u["text"] = body
        else:
            u["text"] = " ".join(x for x in re.split(r"(?<=[.])\s+", u["text"]) if not re.search(r"train|exercis|drill|tabletop|rehears|simulat", x, re.I))
    return p


@pytest.mark.parametrize("body,capped", [
    ("Tabletop exercises are run to practise the evacuation procedure.", False),  # anchor 2: described, no date or participants
    ("Staff training covers the use of the backup radio network.", False),  # anchor 2: content described
    ("Training is provided.", True),  # anchor 1: mention only
    ("The duty officer dispatches two tankers and logs each delivery.", True),  # unrelated body
])
def test_described_training_reaches_anchor_2_without_a_schedule(env, body, capped):
    plan = env.ds.plans[("PLN-FLD-011", "2.0")]["en"]["plan"]
    rows = plan_rows(env.ds, env.cfg, env.base, "PLN-FLD-011", "2.0", "heading_elig", env.anchors, record=(training_body(plan, body), None, env.ds.links_for("PLN-FLD-011", "2.0")))
    assert next(r for r in rows["rows"] if r["cid"] == "10.5")["eligibility"]["mention_only"] is capped


# ------------------------------------------------------------------ drafting-family exclusion (G07)

def test_unresolved_drafting_family_never_means_safe():
    r = eligible_judges("family-A", ["dev-x/lineage-1", "dev-y/lineage-2"], {"family-A": None})
    assert r["enough"] is False and r["unresolved"] == "family-A"
    r = eligible_judges("family-A", ["dev-x/lineage-1", "dev-y/lineage-2", "dev-z/lineage-3"], {"family-A": "dev-x/lineage-1"})
    assert r["excluded"] == ["dev-x/lineage-1"] and r["enough"] is True  # exclusion happens BEFORE counting
    assert eligible_judges("family-A", ["dev-x/lineage-1", "dev-y/lineage-2"], {"family-A": "dev-x/lineage-1"})["enough"] is False


def test_repository_alias_registry_is_honestly_unresolved():
    d = json.loads((ROOT / "config" / "competition_eligibility.json").read_text(encoding="utf-8"))
    assert d["family_aliases"]["family-A"] is None and d["family_aliases"]["family-B"] is None


# ------------------------------------------------------------------ hidden-format input, complete schema output (G08)

def test_unfamiliar_compliant_plan_runs_end_to_end_with_schema_valid_complete_output(env):
    src = env.ds.plans[("PLN-FLD-011", "2.0")]["en"]["plan"]
    p = copy.deepcopy(src)
    p["plan_id"], p["version"] = "PLN-ZZQ-901", "7.3-hidden"  # unseen identity
    p["sections"] = p["sections"][::-1]  # rearranged sections
    p["annexes"] = [{**a, "annex_ref": "Q" if i == 0 else a["annex_ref"]} for i, a in enumerate(p["annexes"])]  # annex beyond A-D
    p["sections"][0]["text"] += " Évacuation — مرحلة الاستعداد ✓."  # Unicode content
    p["drafted_by_model"] = None  # optional/null field
    assert not list(env.ds.schemas["plan"].iter_errors(p))  # schema-compliant input
    prec = plan_rows(env.ds, env.cfg, env.base, p["plan_id"], p["version"], "heading_elig", env.anchors, record=(p, None, []))
    conf = {"name": "test-panel", "model": "panel", "mode": "heading_elig", "members": [{"name": "lin", "model": "ordinal", "C": 0.1, "prior_mode": "crossfit"}, {"name": "rule", "model": "rule"}, {"name": "prior", "model": "prior"}], "caps": ["key", "coverage", "count", "sequence", "eligibility"]}
    model = fit_full(env.dev_rows("heading_elig"), env.labels, conf)
    card = assessment(env, prec, model, conf, {"artifact_sha256": "test"})
    assert card["scorecard_schema_check"]["valid"] and all(c["score"] is not None for c in card["criteria"])
    assert all(j["sampling_temperature"].startswith("not_applicable") for j in card["judges"])
    assert card["review"] == {"reviewer": None, "verdict_final": None, "overrides": []}  # no fabricated reviewer


def test_plain_inference_never_opens_the_gold_file(cfg_base, monkeypatch):
    import pda.evaluation as ev
    from pda.cpu_cli import _env
    cfg, base = cfg_base
    def refuse(*a, **k):
        raise AssertionError("gold store opened on the inference path")
    monkeypatch.setattr(ev, "GoldStore", refuse)
    e = _env(cfg, base, labels=False)
    assert e.labels == {} and e.gold_refs == {}


