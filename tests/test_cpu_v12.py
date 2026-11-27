"""cpu-1.2 contracts: scenario negation/metadata repair, evaluation-pipeline
isolation (nested selection, folds, encodings, caches) and protection of
historical evidence.  Wording is developer-authored; no known plan is special-cased."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

import pda.cpu_model as M
from pda.cpu_experiments import BY_NAME, PROFILES, Env, nested_outer
from pda.cpu_model import finalize, group_kfold_predict, plan_rows
from pda.evaluation import GoldStore
from pda.evidence import extract, scenario_consistency
from pda.features import AnchorSpace

ROOT = Path(__file__).resolve().parent.parent


def plan(title, purpose, scope, risk_id="RSK-DST-001", pid="PLN-TST-960"):
    return {"plan_id": pid, "version": "t", "title_en": title, "title_ar": "خطة", "language": "en", "risk_id": risk_id, "approval_status": "draft", "owner": "Owner", "expiry": "2027-12-31", "drafted_by_model": None, "annexes": [],
            "sections": [{"section_ref": "1.1", "heading": "Purpose", "text": purpose}, {"section_ref": "1.2", "heading": "Scope and scenario", "text": scope}]}


# ------------------------------------------------------------------ 2.1 scenario comparison (rubric anchors 0-1: a different scenario)

CASES = [  # (case, plan, scoped share, legacy share or None to skip, scoped indicator)
    ("correct scenario, different wording", plan("Dust Storm Plan", "This plan answers risk register entry RSK-DST-001, a severe sandstorm.", "Hazard: a sandstorm with visibility below 200 m. Airborne sand closes roads. Dust reaches the hospitals."), 1.0, 1.0),
    ("correct scenario, no risk ID in the prose", plan("Dust Storm Plan", "This plan covers a severe dust storm.", "Hazard: a dust storm with visibility below 200 m. Dust closes roads. Sand storms last up to 12 hours."), 1.0, 1.0),
    ("a genuinely different primary scenario", plan("Dust Storm Plan", "This plan answers risk register entry RSK-DST-001.", "Hazard: flash flooding. Rain above 50 mm floods underpasses. Wadi flooding closes roads."), 0.0, 0.0),
    ("a secondary hazard within the correct scenario", plan("Dust Storm Plan", "This plan answers risk register entry RSK-DST-001, a severe dust storm.", "Hazard: a dust storm. Dust closes roads. A power outage may follow if dust trips the lines."), 0.6, 0.6),
    ("missing scenario metadata", plan("Emergency Plan", "This plan sets out the response.", "Hazard: flash flooding. Rain floods underpasses. Wadi flooding closes roads.", risk_id=None), None, None),
    ("a negated registered hazard with other content", plan("Dust Storm Plan", "This plan answers risk register entry RSK-DST-001.", "This plan does not address dust storms. Hazard: flash flooding. Rain floods underpasses. Wadi flooding closes roads."), 0.0, 1 / 7),
    ("a negated other hazard within the correct scenario", plan("Dust Storm Plan", "This plan answers risk register entry RSK-DST-001, a severe dust storm.", "Flooding is not covered by this plan. Hazard: a dust storm. Dust closes roads. Sand storms last 12 hours."), 1.0, 0.75),  # cpu-1.2.1: an exclusion stated AFTER the hazard word now counts (cpu-1.2 gave 0.75; preserved in archive/cpu-v12)
]


@pytest.mark.parametrize("case,p,scoped,legacy", CASES, ids=[c[0] for c in CASES])
def test_scenario_share_follows_the_anchor_semantics(case, p, scoped, legacy):
    pe = extract(p)
    s, l = scenario_consistency(p, pe, scoped=True), scenario_consistency(p, pe)
    assert (s["share_registered"] is None) == (scoped is None) and (scoped is None or abs(s["share_registered"] - scoped) < 1e-9)
    assert (l["share_registered"] is None) == (legacy is None) and (legacy is None or abs(l["share_registered"] - legacy) < 1e-9)  # earlier modes unchanged


def test_conflicting_metadata_becomes_a_review_flag_never_a_score(ds, cfg_base):
    cfg, base = cfg_base
    p = plan("Dust Storm Plan", "This plan answers risk register entry RSK-DST-001, a flash flood.", "Hazard: flash flooding. Rain floods underpasses. Wadi flooding closes roads.")
    a3 = plan_rows(ds, cfg, base, p["plan_id"], p["version"], "heading_a3", AnchorSpace(ds.rubric), record=(p, None, []))
    a2 = plan_rows(ds, cfg, base, p["plan_id"], p["version"], "heading_a2", AnchorSpace(ds.rubric), record=(p, None, []))
    assert a3["facts"]["cpu"]["scenario"]["metadata_conflict"] is True and any(f.startswith("scenario_metadata_conflict") for f in a3["facts"]["review_flags"])
    assert not any(f.startswith("scenario_metadata_conflict") for f in a2["facts"]["review_flags"])
    assert [r["features"] for r in a3["rows"]] == [r["features"] for r in a2["rows"]]  # the flag changes no feature
    preds = {r["cid"]: 2 for r in a3["rows"]}
    assert finalize(a3, preds, ds.rubric, cfg)["result"]["total"] == finalize(a2, preds, ds.rubric, cfg)["result"]["total"]


def test_registered_sentence_prefers_the_plans_own_risk_id():
    p = plan("Emergency Plan", "A registered risk of earthquakes is listed for the region. This plan answers RSK-DST-001, a severe dust storm.", "Hazard: a dust storm. Dust closes roads. Sand storms last 12 hours.")
    assert scenario_consistency(p, extract(p), scoped=True)["registered"] == ["dust"]
    assert scenario_consistency(p, extract(p))["registered"] == ["seismic"]  # the earlier rule took the first 'registered ... risk' sentence


def test_lower_21_anchor_does_not_need_the_level4_risk_id(ds, cfg_base):
    cfg, base = cfg_base
    p = plan("Dust Storm Plan", "This plan covers a severe dust storm.", "Hazard: a dust storm with visibility below 200 m lasting up to 12 hours. Dust closes 3 roads. Sand storms affect 40,000 residents.")
    r = next(x for x in plan_rows(ds, cfg, base, p["plan_id"], p["version"], "heading_a3", AnchorSpace(ds.rubric), record=(p, None, []))["rows"] if x["cid"] == "2.1")
    assert r["features"]["fac_core_region"] == 1.0 and r["rule_level"] >= 3  # risk_ref is the anchor-4 addition only


# ------------------------------------------------------------------ evaluation pipeline isolation

@pytest.fixture(scope="module")
def env12(ds, cfg_base, tmp_path_factory):
    cfg, base = cfg_base
    cfg = copy.deepcopy(cfg)
    cfg["cpu"]["feature_cache_dir"] = str(tmp_path_factory.mktemp("fc_v12"))
    gold = GoldStore(str(base / cfg["dataset"]["root"] / "gold" / "gold_scores.json"), str(ROOT / "splits" / "gold_split.json"))
    return Env(ds, cfg, base, gold, tmp_path_factory.mktemp("runs_v12"))


def _logo_totals(env, conf):
    rows = env.dev_rows(conf["mode"])
    oof = group_kfold_predict(rows, env.labels, conf)
    return {p: finalize(rows[p], oof[p], env.ds.rubric, env.cfg, conf.get("policy", env.cfg["cpu"]["auto_fail_policy"]), tuple(conf["caps"]))["result"]["total"] for p in env.labels}


def test_nested_selection_uses_each_candidates_own_feature_mode(env12, monkeypatch):
    conf = BY_NAME[PROFILES["STRICT_RELEASE_SINGLE"]]
    assert conf["mode"] != env12.cfg["cpu"]["region_mode"]  # a non-default mode: the old bug would have used the default
    nest = nested_outer(env12, [conf], control=conf["name"], rule="qwk")
    assert {p["plan_id"]: p["system_total"] for p in nest["per_plan"]} == _logo_totals(env12, conf)  # one candidate: nested outer == its own LOGO predictions
    seen = []
    orig = env12.train_rows
    monkeypatch.setattr(env12, "train_rows", lambda mode, c: (seen.append(mode), orig(mode, c))[1])
    nested_outer(env12, [BY_NAME["v9-strict"], conf], control="v9-strict", rule="qwk")
    assert set(seen) == {"heading_elig", conf["mode"]}  # each candidate's declared feature implementation


def test_held_out_labels_cannot_change_outer_choice_or_prediction(env12):
    confs, held = [BY_NAME["v11b-strict"], BY_NAME[PROFILES["STRICT_RELEASE_SINGLE"]]], "PLN-OIL-020"
    a = nested_outer(env12, confs, control="v11b-strict", rule="qwk")
    saved = env12.labels
    try:
        env12.labels = {**saved, held: {**saved[held], "scores": {c: 4 - v for c, v in saved[held]["scores"].items()}}}  # every held-out label changed
        b = nested_outer(env12, confs, control="v11b-strict", rule="qwk")
    finally:
        env12.labels = saved
    pa, pb = ({p["plan_id"]: p["system_total"] for p in n["per_plan"]} for n in (a, b))
    assert a["chosen_per_outer_fold"][held] == b["chosen_per_outer_fold"][held] and pa[held] == pb[held]


def test_training_folds_exclude_the_whole_parent_group_and_variants(env12, monkeypatch):
    conf = BY_NAME[PROFILES["STRICT_RELEASE_SINGLE"]]
    seen = []
    orig = M._fit
    monkeypatch.setattr(M, "_fit", lambda c, train, aux: (seen.append({r["plan_id"] for r, _ in train}), orig(c, train, aux))[1])
    rows = env12.dev_rows(conf["mode"])
    group_kfold_predict(rows, env12.labels, conf)
    for held, groups in zip(sorted(env12.labels), seen):
        assert held not in groups and groups == set(env12.labels) - {held}  # the whole parent group is out of its own fold
        assert not any(g.startswith("PLN-HEAT-002") for g in groups)  # planted-defect variants never train
    assert all(len([r for r in rows[p]["rows"]]) == 44 for p in rows)  # one row set per parent group (translations are not extra rows)


def test_target_encoding_of_training_rows_excludes_their_own_group():
    m = M.LearnedModel(kind="ordinal", groups=("prior",), prior_mode="crossfit")
    rows = [{"plan_id": g, "cid": "9.3", "features": {}} for g in "ABC"]
    enc = m._crossfit_priors(rows, [0, 2, 4])
    assert [e["mean"]["9.3"] for e in enc] == [3.0, 2.0, 1.0]  # A sees B, C only; B sees A, C; C sees A, B


def test_feature_cache_never_crosses_modes_or_code_identities(ds, cfg_base, tmp_path, monkeypatch):
    cfg, base = cfg_base
    anchors = AnchorSpace(ds.rubric)
    plan_rows(ds, cfg, base, "PLN-FOG-019", "1.2", "heading_a2", anchors, tmp_path)
    plan_rows(ds, cfg, base, "PLN-FOG-019", "1.2", "heading_a3", anchors, tmp_path)
    assert len(list(tmp_path.glob("*.json"))) == 2  # one entry per mode
    monkeypatch.setattr(M, "_feature_code_sha", lambda: "changed-code")
    plan_rows(ds, cfg, base, "PLN-FOG-019", "1.2", "heading_a3", anchors, tmp_path)
    assert len(list(tmp_path.glob("*.json"))) == 3  # a code change never reuses an old entry


# ------------------------------------------------------------------ historical evidence is never modified by tests


@pytest.mark.parametrize("pid,ver", [("PLN-WTR-001", "0.9-review"), ("PLN-HLT-004", "2.0"), ("PLN-HEAT-002", "1.2-D05")])
def test_cold_warm_and_uncached_rows_agree_in_the_cpu12_release_mode(ds, cfg_base, tmp_path, pid, ver):
    cfg, base = cfg_base
    mode = BY_NAME[PROFILES["STRICT_RELEASE_SINGLE"]]["mode"]
    anchors = AnchorSpace(ds.rubric)
    cold = plan_rows(ds, cfg, base, pid, ver, mode, anchors, tmp_path)
    warm = plan_rows(ds, cfg, base, pid, ver, mode, anchors, tmp_path)
    none = plan_rows(ds, cfg, base, pid, ver, mode, anchors, None)
    assert cold == warm == none and len(list(tmp_path.glob("*.json"))) == 1
