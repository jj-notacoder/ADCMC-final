"""CPU engine v2 contracts: frozen-v1 preservation, the v2 mechanisms
(agreement context, unsupported-fail floor, qualitative triggers, governance
count rule, sequence check, verdict sensitivity, cache key) and the human
review / reviewer-view workflow.  Behaviour only; measured quality is in
EXPERIMENTS.md (E20+)."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from pda.cpu_experiments import Env
from pda.cpu_model import finalize, plan_rows
from pda.evaluation import GoldStore
from pda.evidence import extract, unagreed_mutual_aid
from pda.mutations import (m_agreement_moved, m_aid_request, m_governance_removed,
                           m_phase_order_reversed, m_qualitative_triggers)
from pda.review import ReviewError, apply_review, render_report

ROOT = Path(__file__).resolve().parent.parent
V2_CAPS = ("key", "coverage", "count", "sequence", "af_floor")


@pytest.fixture(scope="module")
def env(ds, cfg_base, tmp_path_factory):
    cfg, base = cfg_base
    cfg = copy.deepcopy(cfg)
    cfg["cpu"]["feature_cache_dir"] = str(tmp_path_factory.mktemp("fc_v2"))
    gold = GoldStore(str(base / cfg["dataset"]["root"] / "gold" / "gold_scores.json"), str(ROOT / "splits" / "gold_split.json"))
    return Env(ds, cfg, base, gold, tmp_path_factory.mktemp("root_v2"))


def _variant_rows(env, pid, ver, plan):
    return plan_rows(env.ds, env.cfg, env.base, pid, ver, "heading", env.anchors, record=(plan, None, env.ds.links_for(pid, ver)))


def _all(env, v):
    return {c: v for c in env.ds.rubric.criterion_ids}



def test_agreement_context_rule(ds):
    heat = ds.plans[("PLN-HEAT-002", "1.2")]["en"]["plan"]
    assert unagreed_mutual_aid(extract(ds.plans[("PLN-HEAT-002", "1.2-D07")]["en"]["plan"]))  # D07 still fails
    assert not unagreed_mutual_aid(extract(heat))
    assert not unagreed_mutual_aid(extract(m_agreement_moved(heat)))  # reference moved to its own sentence
    assert not unagreed_mutual_aid(extract(m_aid_request(heat)))  # request covered by the existing mutual-aid agreement
    fld = ds.plans[("PLN-FLD-011", "2.0")]["en"]["plan"]
    assert unagreed_mutual_aid(extract(m_aid_request(fld)))  # no mutual-aid agreement: the request is unaddressed


def test_qualitative_triggers_score_two_and_never_fail(env, cfg_base):
    cfg, _ = cfg_base
    plan = m_qualitative_triggers(env.ds.plans[("PLN-HEAT-002", "1.2")]["en"]["plan"])
    fin = finalize(_variant_rows(env, "PLN-HEAT-002", "1.2", plan), _all(env, 4), env.ds.rubric, cfg, "apply", V2_CAPS)
    assert fin["criteria"]["3.2"]["score"] == 2
    assert "3.2" not in [a["criterion"] for a in fin["automatic_fails"]]


# cpu-0.3: test_estimate_alone_cannot_fail_against_evidence (cpu-0.2 af_floor) was
# replaced by tests/test_cpu_v3.py::test_estimate_alone_keeps_its_fail_without_a_floor:
# "lowest non-failing mark" is not a rubric anchor (EXECUTION_PLAN.md item 4,
# DECISIONS C35).  The archived cpu-0.2 code still contains the floor.


def test_floor_never_overrides_a_supporting_check(env, cfg_base):
    cfg, _ = cfg_base
    prec = env.rows("PLN-HEAT-002", "1.2-D05", "heading")
    fin = finalize(prec, {**_all(env, 3), "2.1": 1}, env.ds.rubric, cfg, "apply", V2_CAPS)
    af = {a["criterion"]: a for a in fin["automatic_fails"]}
    assert fin["criteria"]["2.1"]["score"] == 1 and af["2.1"]["decided_by"] == "cpu_heuristic"


def test_governance_count_rule(env, cfg_base):
    cfg, _ = cfg_base
    plan = m_governance_removed(env.ds.plans[("PLN-HEAT-002", "1.2")]["en"]["plan"])
    fin = finalize(_variant_rows(env, "PLN-HEAT-002", "1.2", plan), _all(env, 4), env.ds.rubric, cfg, "apply", V2_CAPS)
    assert fin["criteria"]["10.3"]["score"] == 0
    base = finalize(env.rows("PLN-HEAT-002", "1.2", "heading"), _all(env, 4), env.ds.rubric, cfg, "apply", V2_CAPS)
    assert base["criteria"]["10.3"]["score"] == 4


def test_reversed_phases_are_harmless_but_timing_contradictions_cap(env, cfg_base):
    """cpu-0.3 correction (DECISIONS C37): reordered sentences with unchanged
    explicit timestamps keep their sequence (rubric 7.4); an action that starts
    after its own deadline is a contradiction."""
    from pda.mutations import m_timing_contradiction
    cfg, _ = cfg_base
    heat = env.ds.plans[("PLN-HEAT-002", "1.2")]["en"]["plan"]
    rev = finalize(_variant_rows(env, "PLN-HEAT-002", "1.2", m_phase_order_reversed(heat)), _all(env, 4), env.ds.rubric, cfg, "apply", V2_CAPS)
    assert rev["criteria"]["7.4"]["score"] == 4
    bad = finalize(_variant_rows(env, "PLN-HEAT-002", "1.2", m_timing_contradiction(heat)), _all(env, 4), env.ds.rubric, cfg, "apply", V2_CAPS)
    assert bad["criteria"]["7.4"]["score"] <= 2


def test_verdict_sensitivity_is_reported_not_applied(env, cfg_base):
    cfg, _ = cfg_base
    prec = env.rows("PLN-HEAT-002", "1.2", "heading")
    fin = finalize(prec, _all(env, 3), env.ds.rubric, cfg, "apply", ())
    assert fin["result"]["verdict"] == "Conditional"  # all 3s: weight at 4 is 0 %
    assert fin["verdict_sensitivity"] == []  # no single point reaches 20 % weight at 4
    fin4 = finalize(prec, _all(env, 4), env.ds.rubric, cfg, "apply", ())
    assert fin4["result"]["verdict"] == "Pass" and fin4["verdict_sensitivity"] == []


def test_feature_cache_key_follows_source_code(env, monkeypatch):
    import pda.cpu_model as M
    a = env.rows("PLN-FOG-019", "1.2", "heading")
    calls = []
    monkeypatch.setattr(M, "_feature_code_sha", lambda: "changed")
    monkeypatch.setattr(M, "plan_facts", lambda *x, **k: calls.append(1) or (_ for _ in ()).throw(RuntimeError("recomputed")))
    with pytest.raises(RuntimeError, match="recomputed"):
        M.plan_rows(env.ds, env.cfg, env.base, "PLN-FOG-019", "1.2", "heading", env.anchors, env.base / env.cfg["cpu"]["feature_cache_dir"])
    assert calls and a["rows"]


@pytest.fixture()
def record(env, cfg_base):
    from pda.cpu_experiments import assessment
    from pda.cpu_model import fit_full
    conf = {"name": "v3-A-rule", "model": "rule", "caps": list(V2_CAPS)}
    m = fit_full(env.dev_rows("heading"), env.labels, conf)
    return assessment(env, env.rows("PLN-HEAT-002", "1.2-D07", "heading"), m, conf, {"artifact_sha256": "sha256:" + "0" * 64})


def test_review_requires_person_and_reasons(env, record):
    with pytest.raises(ReviewError):
        apply_review(record, env.ds.rubric, "  ")
    with pytest.raises(ReviewError):
        apply_review(record, env.ds.rubric, "A. Reviewer", overrides=[("3.2", 2, "")])
    with pytest.raises(ReviewError):
        apply_review(record, env.ds.rubric, "A. Reviewer", overrides=[("3.2", 5, "x")])
    with pytest.raises(ReviewError):
        apply_review(record, env.ds.rubric, "A. Reviewer", dismissals=[("9.2", " ")])
    with pytest.raises(ReviewError):
        apply_review(record, env.ds.rubric, "A. Reviewer", verdict_final="Approved")


def test_review_recomputes_logs_and_never_sets_verdict_itself(env, record):
    assert record["verdict_proposed"] == "Refused" and "9.2" in [a["criterion"] for a in record["automatic_fails"]]
    out = apply_review(record, env.ds.rubric, "A. Reviewer", overrides=[("4.4", 2, "deputies listed for some positions only")], dismissals=[("9.2", "agreement MAA-x found in annex E (not supplied)")])
    assert out["review"]["verdict_final"] is None and out["review_status"] == "reviewed_awaiting_final_verdict"
    assert [o["kind"] for o in out["review"]["overrides"]] == ["score_override", "dismiss_automatic_fail"]
    assert out["review"]["overrides"][0]["from"] == record["criteria"][[c["id"] for c in record["criteria"]].index("4.4")]["score"]
    assert "9.2" not in [a["criterion"] for a in out["automatic_fails"]] and out["verdict_proposed"] != "Refused"
    assert out["system_proposal"]["verdict_proposed"] == "Refused" and record["review"]["reviewer"] is None  # input untouched
    low = apply_review(out, env.ds.rubric, "A. Reviewer", overrides=[("3.3", 0, "no position declares any level")], verdict_final="Refused")
    assert "3.3" in [a["criterion"] for a in low["automatic_fails"]] and low["review"]["verdict_final"] == "Refused"
    assert len(low["review"]["overrides"]) == 3 and low["system_proposal"]["verdict_proposed"] == "Refused"
    errs = sorted({e.message for e in env.ds.schemas["scorecard"].iter_errors(low)})
    assert errs and all(e.endswith("is too short") for e in errs)  # review block valid; only the official two-judge minimum fails (cpu-1.1: one real judge is recorded)


def test_report_is_bilingual_escaped_and_labelled(env, record):
    rec = copy.deepcopy(record)
    rec["criteria"][0]["quote"] = "<script>alert(1)</script>"
    rec["criteria"][0]["section_ref"] = "1.3"
    page = render_report(rec, env.ds.rubric)
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert env.ds.rubric.domains[0]["name_ar"] in page and "not an official scorecard" in page
    assert "بانتظار المراجع" in page  # final verdict awaits a person


def test_review_cli_writes_record_and_audit_log(env, record, cfg_base, tmp_path, monkeypatch):
    import argparse
    from pda import cpu_cli
    cfg, base = cfg_base
    src = tmp_path / "a.cpu_assessment.json"
    src.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(cpu_cli, "ROOT", tmp_path)
    ns = argparse.Namespace(record=str(src), reviewer="A. Reviewer", override=["4.4=2::deputies for some positions"], dismiss_fail=None, final_verdict=None, out=None)
    assert cpu_cli.cmd_review(ns, cfg, base) == 0
    out = json.loads((tmp_path / "a.cpu_assessment.reviewed.json").read_text(encoding="utf-8"))
    assert out["review"]["reviewer"] == "A. Reviewer" and out["review"]["verdict_final"] is None
    log = (tmp_path / "runs" / "review" / "review_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log) == 1 and json.loads(log[0])["actions"][0]["criterion"] == "4.4"
    with pytest.raises(SystemExit):
        cpu_cli.cmd_review(argparse.Namespace(record=str(src), reviewer="A. Reviewer", override=["4.4=2"], dismiss_fail=None, final_verdict=None, out=None), cfg, base)
    assert cpu_cli.cmd_report(argparse.Namespace(record=str(src), out=str(tmp_path / "r.html")), cfg, base) == 0


def test_posthoc_eval_is_separate_labelled_and_once(cfg_base, tmp_path, monkeypatch):
    """Fake split (two development plans play 'locked'); the real holdout is untouched."""
    import argparse
    from pda import cpu_cli
    cfg, base = cfg_base
    cfg = copy.deepcopy(cfg)
    cfg["cpu"]["artifact_dir"] = str(tmp_path / "artifacts")
    cfg["cpu"]["feature_cache_dir"] = str(tmp_path / "fc")
    split = json.loads((ROOT / "splits" / "gold_split.json").read_text(encoding="utf-8"))
    fake = {**split, "development": split["development"][2:], "locked": split["development"][:2]}
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "gold_split.json").write_text(json.dumps(fake), encoding="utf-8")
    (tmp_path / "runs" / "cpu_final").mkdir(parents=True)
    (tmp_path / "runs" / "cpu_final" / "final_evaluation.json").write_text("{}", encoding="utf-8")  # the original evaluation exists
    monkeypatch.setattr(cpu_cli, "ROOT", tmp_path)
    ns = argparse.Namespace
    assert cpu_cli.cmd_cpu_train(ns(model="v3-A-rule"), cfg, base) == 0
    man = tmp_path / "frozen_v2.json"
    assert cpu_cli.cmd_cpu_freeze(ns(out=str(man), model="v3-A-rule", selected_from="test"), cfg, base) == 0
    with pytest.raises(SystemExit):  # the original one-shot evaluation cannot be re-run
        cpu_cli.cmd_cpu_final_eval(ns(frozen_manifest=str(man)), cfg, base)
    assert cpu_cli.cmd_cpu_posthoc_eval(ns(frozen_manifest=str(man)), cfg, base) == 0
    rep = json.loads(next((tmp_path / "runs" / "cpu_posthoc").glob("*/posthoc_evaluation.json")).read_text(encoding="utf-8"))
    assert rep["status"].startswith("POST-HOC") and rep["n_plans"] == 2
    assert (tmp_path / "runs" / "cpu_final" / "final_evaluation.json").read_text(encoding="utf-8") == "{}"
    with pytest.raises(SystemExit):
        cpu_cli.cmd_cpu_posthoc_eval(ns(frozen_manifest=str(man)), cfg, base)
