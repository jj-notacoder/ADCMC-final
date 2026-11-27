"""cpu-1.1 release contracts: one CPU model family, one selected estimator.

Paired cases: every new rule has a control proving genuine evidence is kept.
Wording is developer-authored and independent of any known plan."""

import argparse
import copy
import json
from pathlib import Path

import pytest

from pda import cpu_cli
from pda.cpu_experiments import BY_NAME, PROFILES, Env, assessment
from pda.cpu_model import fit_full, group_kfold_predict, plan_rows
from pda.evidence import extract
from pda.features import AnchorSpace, _qualifies, check_features, eligible_view, generic_elements
from pda.records import EXPERIMENTAL_ID, ONE_FAMILY_STATEMENT, validate_record, verify_record_quotes

ROOT = Path(__file__).resolve().parent.parent
SPEC = json.loads((ROOT / "config" / "criterion_facets.json").read_text(encoding="utf-8"))
GEN = generic_elements(SPEC)


def plan_with(text, heading="Resources and logistics", ref="6.1", pid="PLN-TST-990"):
    return {"plan_id": pid, "version": "t", "title_en": "Test", "title_ar": "اختبار", "language": "en", "risk_id": "RSK-TST-001", "approval_status": "draft", "owner": "Test Owner", "expiry": "2027-12-31", "drafted_by_model": None, "annexes": [], "sections": [{"section_ref": ref, "heading": heading, "text": text}]}


def a2_row(ds, cfg_base, cid, text, heading):
    cfg, base = cfg_base
    p = plan_with(text, heading)
    pr = plan_rows(ds, cfg, base, p["plan_id"], p["version"], "heading_a2", AnchorSpace(ds.rubric), record=(p, None, []))
    return next(r for r in pr["rows"] if r["cid"] == cid)


# ------------------------------------------------------------------ one canonical selected model

def test_selected_release_is_one_strict_single_estimator(cfg_base):
    cfg, _ = cfg_base
    sel = cfg["cpu"]["selected"]
    assert sel == PROFILES["STRICT_RELEASE_SINGLE"] and sel != "v3-ord-C0.1"
    conf = BY_NAME[sel]
    assert conf["model"] == "ordinal" and conf.get("prior_mode") == "crossfit" and "members" not in conf  # one estimator, no training-inclusive prior


def test_demo_loads_the_prepared_water_excluded_artifact_of_the_selected_model(cfg_base, monkeypatch, tmp_path):
    cfg, base = cfg_base
    seen = []
    def fake_load(c, b, name):
        seen.append(name)
        raise SystemExit("stop after resolution")
    monkeypatch.setattr(cpu_cli, "load_artifact", fake_load)
    with pytest.raises(SystemExit):
        cpu_cli.cmd_demo(argparse.Namespace(out=str(tmp_path)), cfg, base)
    assert seen == [cpu_cli.demo_artifact_name(cfg["cpu"]["selected"])]
    assert "v3" not in seen[0] and seen[0].endswith("__excl-PLN-WTR-001")


def test_demo_refuses_the_legacy_control_and_panels(cfg_base, tmp_path):
    cfg, base = cfg_base
    for name in ("v3-ord-C0.1", "v10-strict-panel"):
        c = copy.deepcopy(cfg)
        c["cpu"]["selected"] = name
        with pytest.raises(SystemExit):
            cpu_cli.cmd_demo(argparse.Namespace(out=str(tmp_path)), c, base)


def test_demo_refuses_an_artifact_trained_on_the_water_plan(cfg_base, monkeypatch, tmp_path):
    cfg, base = cfg_base
    sel = cfg["cpu"]["selected"]
    monkeypatch.setattr(cpu_cli, "load_artifact", lambda c, b, n: (None, {"config": BY_NAME[sel], "training_groups": ["PLN-WTR-001", "PLN-AIR-014"], "artifact_sha256": "sha256:" + "0" * 64}))
    with pytest.raises(SystemExit):
        cpu_cli.cmd_demo(argparse.Namespace(out=str(tmp_path)), cfg, base)


# ------------------------------------------------------------------ anchor-1 wording and anchor-2 qualifier (paired)

@pytest.mark.parametrize("cid,heading,text,capped", [
    ("5.4", "Resources and logistics", "Any shortfall will be addressed.", True),  # anchor 1 verbatim
    ("5.4", "Resources and logistics", "A shortfall of 3 pumps is closed by hiring from the regional depot.", False),  # control
    ("5.3", "Resources and logistics", "Pumps may run short and a shortfall is possible in a long event.", True),  # no figure
    ("5.3", "Resources and logistics", "Pumps: need 10, available 6, a shortfall of 4.", False),  # a figure without a unit still counts
    ("8.3", "Facilities relied on", "The hospital has its own emergency plan.", True),  # anchor 1 verbatim
    ("8.3", "Facilities relied on", "Each facility keeps its own continuity plan, which this plan relies on for on-site actions.", False),  # reliance described
    ("8.3", "Facilities relied on", "The hospital surge plan PLN-HLT-004 is relied on for patient transfers.", False),  # identified plan
    ("1.3", "Legal basis and delegation", "Powers may be delegated during a response.", True),  # anchor 1 verbatim
    ("1.3", "Legal basis and delegation", "At Level 2 the power to close roads is delegated to the Duty Traffic Officer.", False),  # power, recipient and level
])
def test_anchor2_ceiling_pairs(ds, cfg_base, cid, heading, text, capped):
    r = a2_row(ds, cfg_base, cid, text, heading)
    assert bool(r["features"]["fac_a2_missing"]) is capped
    if capped:
        assert r["rule_level"] <= 1 and r["anchor2"]["why"].startswith("anchor 1")


def test_anchor2_ceiling_needs_a_mention_of_the_topic(ds, cfg_base):
    r = a2_row(ds, cfg_base, "1.3", "On activation, the Operations Director may use the emergency powers of the airport.", "Legal basis and delegation")
    assert r["features"]["fac_a2_missing"] == 0.0  # no delegation wording at all: absence is not 'mentioned only'


def test_anchor2_specs_never_sit_on_fail_criteria(ds):
    fail = {c["id"] for c in ds.rubric.criteria if c.get("auto_fail_max_score") is not None}
    assert not (fail & {k for k, v in SPEC.items() if isinstance(v, dict) and v.get("a2")})


def test_earlier_modes_are_untouched_by_the_cpu11_keys(ds, cfg_base):
    cfg, base = cfg_base
    p = plan_with("The hospital has its own emergency plan.", "Facilities relied on")
    pr = plan_rows(ds, cfg, base, p["plan_id"], p["version"], "heading_elig", AnchorSpace(ds.rubric), record=(p, None, []))
    r = next(x for x in pr["rows"] if x["cid"] == "8.3")
    assert "fac_a2_missing" not in r["features"] and r["features"]["fac_core_region"] == 1.0  # legacy behaviour kept for the baseline


# ------------------------------------------------------------------ one phrase, one fact (10.5)

@pytest.mark.parametrize("text,distinct,ok", [
    ("Staff will be trained.", True, False),  # 'staff' inside the activity phrase cannot also be its participants
    ("Staff will be trained.", False, True),  # legacy behaviour (heading_elig) kept
    ("All duty officers attend a tabletop exercise.", True, True),  # participants outside the activity phrase
    ("Staff are trained in passenger welfare procedures.", True, True),  # content described (anchor 2)
])
def test_training_qualification_does_not_double_count(text, distinct, ok):
    pe = extract(plan_with(text, "Training and exercises"))
    s = eligible_view(pe, SPEC["10.5"], GEN).sentences[0]
    assert _qualifies(s, SPEC["10.5"]["qualify"], distinct) is ok


# ------------------------------------------------------------------ 2.1 scenario majority

@pytest.mark.parametrize("share,mode,value", [(0.75, "heading_a2", 1.0), (0.75, "heading_elig", 0.75), (0.0, "heading_a2", 0.0), (0.25, "heading_a2", 1.0), (None, "heading_a2", 1.0)])  # 0.25: a multi-hazard plan that also covers its registered hazard
def test_scenario_share_indicator_matches_the_code_cap_definition(share, mode, value):
    facts = {"caps": {}, "found_fails": [], "inventory_sentences": [], "bilingual": {"status": "single_language"}, "cpu": {"scenario": {"share_registered": share}, "unagreed_mutual_aid": [], "availability": []}}
    assert check_features("2.1", facts, mode)["chk_scenario_share"] == value


# ------------------------------------------------------------------ honest one-judge record

@pytest.fixture(scope="module")
def env11(ds, cfg_base, tmp_path_factory):
    from pda.evaluation import GoldStore
    cfg, base = cfg_base
    cfg = copy.deepcopy(cfg)
    cfg["cpu"]["feature_cache_dir"] = str(tmp_path_factory.mktemp("fc_v11"))
    gold = GoldStore(str(base / cfg["dataset"]["root"] / "gold" / "gold_scores.json"), str(ROOT / "splits" / "gold_split.json"))
    return Env(ds, cfg, base, gold, tmp_path_factory.mktemp("runs_v11"))


@pytest.fixture(scope="module")
def card11(env11, cfg_base):
    cfg, _ = cfg_base
    conf = BY_NAME[cfg["cpu"]["selected"]]
    labels = {p: l for p, l in env11.labels.items() if p != "PLN-WTR-001"}
    rows = {p: r for p, r in env11.dev_rows(conf["mode"]).items() if p in labels}
    model = fit_full(rows, labels, conf)
    prec = env11.rows("PLN-WTR-001", "0.9-review", conf["mode"])
    meta = {"method": "test", "configuration": conf["name"], "engine": "cpu-1.1", "feature_version": "feat-11", "evidence_version": "ev-9", "artifact_sha256": "sha256:" + "a" * 64, "training_groups": sorted(labels)}
    return assessment(env11, prec, model, conf, meta), prec


def test_single_judge_record_is_honest_about_every_status(card11, ds):
    card, _ = card11
    assert len(card["judges"]) == 1 and card["judges"][0]["family"].startswith("cpu:linear-ordinal")
    assert card["experimental_schema"] == EXPERIMENTAL_ID and card["assessment_profile"] == "STRICT_RELEASE_SINGLE"
    st = validate_record(card, ds.schemas["scorecard"])
    assert st["experimental_schema"]["valid"], st["experimental_schema"]["errors"]
    assert not st["official_schema"]["valid"] and any("too short" in e for e in st["official_schema"]["errors"])  # one judge cannot satisfy minItems 2
    assert not st["competition"]["eligible"] and card["provenance"]["competition_eligibility"] == ONE_FAMILY_STATEMENT
    assert card["review"] == {"reviewer": None, "verdict_final": None, "overrides": []}
    for c in card["criteria"]:
        ja = c["judge_assessment"]
        assert ja["reason"] and len(c["judge_scores"]) <= 1
        assert (ja["score"] is None) == (c["score_status"] == "deterministic")


def test_fabricated_quote_in_the_judge_answer_is_rejected(card11):
    card, prec = card11
    assert verify_record_quotes(card, prec["units"]) == []  # genuine quotes all verify
    t = copy.deepcopy(card)
    next(c for c in t["criteria"] if c["id"] == "3.2")["judge_assessment"]["quote"] = "the plant has two intakes"
    bad = verify_record_quotes(t, prec["units"])
    assert [(b["criterion"], b["where"]) for b in bad] == [("3.2", "judge_assessment")]


# ------------------------------------------------------------------ leakage isolation for the selected configuration

def test_selected_config_held_out_predictions_ignore_their_own_labels(env11, cfg_base):
    cfg, _ = cfg_base
    conf = BY_NAME[cfg["cpu"]["selected"]]
    rows = env11.dev_rows(conf["mode"])
    lab = {p: l for p, l in env11.labels.items()}
    a = group_kfold_predict(rows, lab, conf)
    held = "PLN-FOG-019"
    flipped = {**lab, held: {**lab[held], "scores": {c: 4 - v for c, v in lab[held]["scores"].items()}}}  # every held-out label changed
    b = group_kfold_predict(rows, flipped, conf)
    assert a[held] == b[held]  # the held-out group's own labels never reach its fold


def test_cold_warm_and_uncached_rows_agree_in_the_release_mode(ds, cfg_base, tmp_path):
    cfg, base = cfg_base
    anchors = AnchorSpace(ds.rubric)
    cold = plan_rows(ds, cfg, base, "PLN-WTR-001", "0.9-review", "heading_a2", anchors, tmp_path)
    warm = plan_rows(ds, cfg, base, "PLN-WTR-001", "0.9-review", "heading_a2", anchors, tmp_path)
    none = plan_rows(ds, cfg, base, "PLN-WTR-001", "0.9-review", "heading_a2", anchors, None)
    assert cold == warm == none and len(list(tmp_path.glob("*.json"))) == 1


def test_official_schema_is_unchanged():
    import hashlib
    assert hashlib.sha256((ROOT / "Challenge_02_Starter_Pack" / "schemas" / "scorecard.schema.json").read_bytes()).hexdigest() == "c90f931451010ada27d03ebc938861f97c073ddbf6256c386dd0f9ada556c65c"


# ------------------------------------------------------------------ freeze, snapshot and bundle

